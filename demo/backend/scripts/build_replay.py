"""Export the Replay tab's sentences to demo/demo_data/ in the /replay format (one file per pair).

Run from project/. Needs demo/backend/assets/test_rows.jsonl (build_assets.py) and the trained XLM-R checkpoint:
p_switch comes from XLM-R, the same model /predict serves. Rerun it whenever the model is retrained (the server's
/health reports `replay.stale` when the files were made with another checkpoint).

1. List en-ko candidates (test split, single-turn rows with at least one switch), with their XLM-R predictions:
       uv run --extra demo python demo/backend/scripts/build_replay.py --list [--n 30]
2. Put the chosen test rows in demo/demo_data/replay_selection.json, e.g. {"en-ko": [812, 77, 5]}
3. Export:
       uv run --extra demo python demo/backend/scripts/build_replay.py
   Pairs without a selection are skipped; `--auto 3` picks 3 rows for each of them instead (spread over cs_types,
   chosen without looking at the predictions).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cs_demo.pipeline import CS_TYPES, DEMO_DIR, PAIR_NAMES  # noqa: E402
from cs_demo.predictor import ASSETS_DIR, TRAIN_MAX_LEN, Predictor  # noqa: E402

OUT_DIR = DEMO_DIR / "demo_data"
SELECTION = OUT_DIR / "replay_selection.json"
CS_TYPE_CODE = {"Intersentential": "inter", "Intrasentential": "intra", "Extra-sentential / Tag switching": "extra"}
assert set(CS_TYPE_CODE) == set(CS_TYPES)
MIN_WORDS, MAX_WORDS = 6, 40


def sentence(pred, row):
    """One test row in the /replay format."""
    groups = pred.run(row["turns"], row["pair"], ["xlmr"], max_len=TRAIN_MAX_LEN)
    if any(g["preds"]["xlmr"] is None for g in groups):
        raise ValueError(f"row {row['row']} is longer than {TRAIN_MAX_LEN} sub-words")
    return {"words": [g["w"] for g in groups], "langs": [g["lang"] for g in groups],
            "gold_switch": [max(g["gold_switch"], 0) for g in groups],     # last word: -100 -> 0 (no next word)
            "p_switch": [g["preds"]["xlmr"]["p_switch"] for g in groups],
            "threshold": pred.threshold("xlmr"),
            "cs_type": CS_TYPE_CODE[row["cs_type"]], "row": row["row"]}


def eligible(s):
    return MIN_WORDS <= len(s["words"]) <= MAX_WORDS and any(s["gold_switch"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", metavar="PAIR", nargs="?", const="en-ko", choices=PAIR_NAMES,
                    help="print candidate rows for one pair (default en-ko)")
    ap.add_argument("--n", type=int, default=30, help="candidates to list")
    ap.add_argument("--auto", type=int, default=0, metavar="K", help="pick K rows for pairs without a selection")
    ap.add_argument("--allow-untrained", action="store_true",
                    help="development only: random XLM-R heads; requires --out (never written to demo_data)")
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    args = ap.parse_args()
    if args.allow_untrained and not args.list and args.out.resolve() == OUT_DIR.resolve():
        sys.exit("--allow-untrained needs --out <scratch dir>: untrained predictions must not go into demo_data")

    pred = Predictor.load(["xlmr"], allow_untrained=args.allow_untrained)
    if "xlmr" not in pred.models:
        sys.exit("XLM-R checkpoint not found (checkpoints/en_ko/xlmr_best.pt): replay p_switch must come from it")
    served = pred.pairs
    if args.list and args.list not in served:
        sys.exit(f"{args.list}: the XLM-R checkpoint was trained on {served} only")
    rows = [json.loads(l) for l in open(ASSETS_DIR / "test_rows.jsonl")]
    by_pair = defaultdict(list)
    for r in rows:
        if r["conversation_type"] == "single_turn":
            by_pair[r["pair"]].append(r)

    if args.list:
        cand = by_pair[args.list][:]
        random.Random(0).shuffle(cand)
        shown = 0
        for r in cand:
            s = sentence(pred, r)
            if not eligible(s):
                continue
            hits = sum(g == 1 and p > s["threshold"] for g, p in zip(s["gold_switch"], s["p_switch"]))
            print(f"row {r['row']:5}  {s['cs_type']:5}  switches {sum(s['gold_switch'])}, caught {hits}  "
                  f"{' '.join(s['words'])}")
            shown += 1
            if shown >= args.n:
                break
        return

    selection = json.loads(SELECTION.read_text()) if SELECTION.exists() else {}
    unknown = set(selection) - set(served)
    if unknown:
        sys.exit(f"{SELECTION}: {sorted(unknown)} not served by the XLM-R checkpoint (trained on {served})")
    test_rows = {r["row"]: r for r in rows}
    args.out.mkdir(parents=True, exist_ok=True)
    written = {}
    for pair in served:
        if pair in selection:
            out = []
            for i in selection[pair]:
                r = test_rows.get(i)
                if r is None or r["pair"] != pair or r["conversation_type"] != "single_turn":
                    sys.exit(f"{SELECTION}: row {i} is not a single-turn {pair} test row")
                out.append(sentence(pred, r))
        elif args.auto:
            by_type = defaultdict(list)
            cand = by_pair[pair][:]
            random.Random(0).shuffle(cand)
            for r in cand:
                by_type[r["cs_type"]].append(r)
            out = []
            while len(out) < args.auto and any(by_type.values()):
                for t in CS_TYPES:
                    while by_type[t] and len(out) < args.auto:
                        s = sentence(pred, by_type[t].pop())
                        if eligible(s):
                            out.append(s)
                            break
        else:
            continue
        (args.out / f"replay_{pair}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
        written[pair] = [s["row"] for s in out]
        print(f"{pair}: {len(out)} sentences -> {args.out / f'replay_{pair}.json'}")
    if not written:
        sys.exit(f"nothing exported: add rows to {SELECTION} or pass --auto K")
    for pair in PAIR_NAMES:   # files from an earlier export would not match this run's checkpoint
        old = args.out / f"replay_{pair}.json"
        if pair not in written and old.exists():
            old.unlink()
            print(f"{pair}: removed {old} (not in this export)")
    info = pred.models["xlmr"].info
    meta = {"model": "xlmr", "fingerprint": info.fingerprint, "checkpoint": Path(info.file).name if info.file else None, "step": info.step,
            "threshold": info.threshold,
            "untrained": pred.is_untrained("xlmr"), "generated": dt.date.today().isoformat(), "rows": written}
    (args.out / "replay_meta.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
