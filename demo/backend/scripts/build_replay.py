"""Choose the Replay tab's sentences. Run from project/ (stop the server first on a 16 GB Mac: this loads XLM-R too).

The repository stores only test-row numbers (demo/demo_data/replay_selection.json); the server builds the sentences on
request from the local test_rows.jsonl and scores them with the XLM-R it serves (cs_demo/replay.py). Nothing is
exported, so no dataset text ends up in the repository and nothing has to be regenerated after retraining.

1. List candidates (single-turn en-ko test rows with at least one switch) with the served XLM-R's hits and misses:
       uv run --extra demo python demo/backend/scripts/build_replay.py --list [--n 30]
2. Put the chosen rows in demo/demo_data/replay_selection.json, e.g. {"en-ko": [4734, 6144, 6081]}
3. Check the selection (each row's text, switches caught / missed, false alarms):
       uv run --extra demo python demo/backend/scripts/build_replay.py --show
"""
from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cs_demo.pipeline import PAIR_NAMES  # noqa: E402
from cs_demo.predictor import Predictor  # noqa: E402
from cs_demo.replay import SELECTION_FILE, ReplayError, check_row, load_selection, sentence, test_rows  # noqa: E402

MIN_WORDS, MAX_WORDS = 6, 40


def stats(s):
    thr, out = s["threshold"], {"caught": 0, "missed": 0, "false alarms": 0}
    for g, p in zip(s["gold_switch"][:-1], s["p_switch"][:-1]):   # the last word has no next word to check
        if g and p > thr: out["caught"] += 1
        elif g: out["missed"] += 1
        elif p > thr: out["false alarms"] += 1
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", metavar="PAIR", nargs="?", const="en-ko", choices=PAIR_NAMES,
                    help="print candidate rows for a pair (default en-ko)")
    ap.add_argument("--n", type=int, default=30, help="candidates to list")
    ap.add_argument("--show", action="store_true", help="check the rows in replay_selection.json")
    args = ap.parse_args()
    if not args.list and not args.show:
        ap.error("pass --list or --show")

    pred = Predictor.load(["xlmr"])
    if "xlmr" not in pred.models:
        sys.exit("XLM-R checkpoint not found (checkpoints/en_ko/ or data/xlmr_best.pt)")
    try:
        rows = test_rows()
    except ReplayError as e:
        sys.exit(str(e))

    if args.list:
        if args.list not in pred.pairs:
            sys.exit(f"{args.list}: the XLM-R checkpoint was trained on {pred.pairs} only")
        cand = [r for r in rows.values() if r["pair"] == args.list and r["conversation_type"] == "single_turn"]
        random.Random(0).shuffle(cand)
        shown = 0
        for r in cand:
            s = sentence(pred, r)
            if not (MIN_WORDS <= len(s["words"]) <= MAX_WORDS and any(s["gold_switch"])):
                continue
            st = stats(s)
            print(f"row {r['row']:5}  {s['cs_type']:5}  caught {st['caught']}, missed {st['missed']}, "
                  f"false alarms {st['false alarms']}  {' '.join(s['words'])}")
            shown += 1
            if shown >= args.n:
                break

    if args.show:
        sel = load_selection()
        if not sel:
            sys.exit(f"{SELECTION_FILE} is missing or empty")
        for pair, ids in sel.items():
            for i in ids:
                try:
                    s = sentence(pred, check_row(i, pair, rows))
                except ReplayError as e:
                    print(f"{pair} row {i}: ERROR {e}")
                    continue
                st = stats(s)
                print(f"{pair} row {i} ({s['cs_type']}): caught {st['caught']}, missed {st['missed']}, "
                      f"false alarms {st['false alarms']}\n   {' '.join(s['words'])}")


if __name__ == "__main__":
    main()
