"""Build the demo assets from the (gated) SwitchLingua dataset. Run once, from the project folder:

    uv run --extra demo python demo/backend/scripts/build_assets.py [--pairs en-ko | --pairs all] [--mbert-tokenizer]

1. Reproduces the notebook's train / val / test split and checks the per-pair sizes against the notebook.
2. Fits the token-lookup baseline (XLM-R tokenizer, punctuation kept) on the train rows of --pairs, tunes its threshold
   on their val rows and checks its test F1 against the notebook: en-ko (default) = Section 9.2, `KO_BASE["xlmr"]`;
   all = Section 8. This also verifies that the demo's preprocessing matches the notebook's (same positions, labels).
3. Writes assets/test_rows.jsonl (all test rows, for build_replay.py / check_parity.py) and
   assets/baseline_xlmr_<pairs>.json.
4. --mbert-tokenizer: rebuilds the extended mBERT tokenizer (MBERT_ADDED) into checkpoints/en_ko/mbert_tokenizer if it
   is missing (the one saved with the checkpoints is identical: the added characters are sorted).

demo/backend/assets/ holds dataset text: keep it out of public repositories (it is git-ignored).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from cs_demo.baseline import TokenLookup, f1  # noqa: E402
from cs_demo.models import CKPT_DIR, MBERT_TOK_DIR  # noqa: E402
from cs_demo.pipeline import (CS_TYPES, PAIR_NAMES, TEXT_COL, get_turns, hinglish_key, pair_of,  # noqa: E402
                              pre_tokenize, prefetch_hinglish, process_turns)
from cs_demo.predictor import ASSETS_DIR  # noqa: E402
from cs_demo.splits import load_splits  # noqa: E402

# Notebook outputs (Section 4 split sizes; Section 8 baseline: xlmr / keep, test split)
NB_SPLIT = {"train": 70684, "val": 8841, "test": 8875}
NB_PRIOR, NB_THRESHOLD = {"all": 0.104, "en-ko": 0.115}, {"all": 0.30, "en-ko": 0.56}
NB_TEST_KO = {"en-ko": (28883, 0.759)}   # Section 9.2: token-lookup, en-ko only (xlmr): positions, test F1
NB_TEST = {  # pair: (positions, F1 token-lookup)
    "en-ar": (28809, 0.665), "en-hi": (37505, 0.538), "en-yue": (59407, 0.397), "en-zh": (47234, 0.442),
    "en-ja": (50352, 0.571), "en-ko": (28883, 0.739), "en-ru": (29951, 0.582), "en-es": (36113, 0.634),
    "en-fr": (34079, 0.699), "en-de": (31226, 0.648), "en-vi": (45564, 0.617), "en-ms": (34292, 0.546),
    "en-fil": (35101, 0.447)}


def labeled_positions(rows, tok):
    """(pair index, tok, y_sw, y_dur) at every labeled position, as the notebook's `positions()`."""
    out = []
    for i, ex in enumerate(rows):
        pair = pair_of(ex["first_language"], ex["second_language"])
        proc = process_turns(get_turns(ex), pair, tok)
        pid = PAIR_NAMES.index("-".join(pair))
        out += [(pid, proc.ids[w.pos], w.gold_switch, w.gold_dur)
                for w in proc.words if w.pos is not None and w.gold_switch != -100]
        if (i + 1) % 10000 == 0:
            print(f"  {i + 1} rows", flush=True)
    return np.array(out, dtype=np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="en-ko", help='"en-ko" (the demo, notebook Section 9) or "all" (13 pairs)')
    ap.add_argument("--mbert-tokenizer", action="store_true")
    args = ap.parse_args()
    if args.pairs not in ("all", *PAIR_NAMES):
        sys.exit(f"--pairs must be 'all' or one of {PAIR_NAMES}")
    fit_pairs = PAIR_NAMES if args.pairs == "all" else [args.pairs]
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    ds, order = load_splits()
    sizes = {k: len(v) for k, v in order.items()}
    print("split sizes:", sizes, "OK" if sizes == NB_SPLIT else f"MISMATCH (notebook {NB_SPLIT})")
    splits = {k: ds.select(v) for k, v in order.items()}

    def in_fit(ex):
        return "-".join(pair_of(ex["first_language"], ex["second_language"])) in fit_pairs
    fit_rows = {k: split.select([i for i, ex in enumerate(split) if in_fit(ex)]) for k, split in splits.items()}

    if "en-hi" in fit_pairs:   # en-hi turns go through the Hinglish LID: label them in batches first (shared disk cache)
        hi_keys = [hinglish_key(pre_tokenize(turn))[1] for split in fit_rows.values() for ex in split
                   if pair_of(ex["first_language"], ex["second_language"]) == ("en", "hi") for turn in get_turns(ex)]
        t = time.time()
        print(f"Hinglish LID: {prefetch_hinglish(hi_keys)} new turns labeled ({time.time() - t:.0f}s)")

    tok = AutoTokenizer.from_pretrained("xlm-roberta-base")
    pos = {}
    for k in ("train", "val", "test"):
        t = time.time()
        pos[k] = labeled_positions(fit_rows[k], tok)
        print(f"{k}: {len(fit_rows[k])} rows, {len(pos[k])} positions ({time.time() - t:.0f}s)")

    key = "all" if args.pairs == "all" else args.pairs
    base = TokenLookup.fit("xlmr", pos["train"][:, 1:], pos["val"][:, 1:],
                           pairs=None if args.pairs == "all" else fit_pairs)
    out_file = ASSETS_DIR / f"baseline_xlmr_{key}.json"
    base.save(out_file)
    ref = NB_TEST if args.pairs == "all" else NB_TEST_KO if args.pairs == "en-ko" else {}
    nb_prior, nb_thr = NB_PRIOR.get(key), NB_THRESHOLD.get(key)
    print(f"baseline: prior {base.prior:.3f} (notebook {nb_prior}), threshold {base.threshold:.2f} "
          f"(notebook {nb_thr}) -> {out_file}")

    te = pos["test"]
    _, yhat, _ = base.predict(te[:, 1])
    ok = nb_thr is None or abs(base.threshold - nb_thr) < 1e-6
    print(f"\n{'pair':7} {'positions':>9} {'notebook':>9} {'F1':>6} {'notebook':>8}")
    f1s = []
    for p in fit_pairs:
        m = te[:, 0] == PAIR_NAMES.index(p)
        score = f1(te[m, 2], yhat[m])
        f1s.append(score)
        n_nb, f1_nb = ref.get(p, (None, None))
        same = n_nb is None or (int(m.sum()) == n_nb and abs(score - f1_nb) < 0.0015)
        ok &= same
        print(f"{p:7} {int(m.sum()):9} {n_nb or '-':>9} {score:6.3f} {f1_nb or float('nan'):8.3f}"
              f"{'' if same else '  <-- differs'}")
    if len(f1s) > 1:
        print(f"mean F1 {np.mean(f1s):.3f} (notebook 0.579), sigma {np.std(f1s, ddof=1):.3f} (notebook 0.104)")
    print("PARITY OK: preprocessing matches the notebook" if ok else "PARITY FAILED: see the rows marked above")

    with open(ASSETS_DIR / "test_rows.jsonl", "w") as f:
        for row, ex in enumerate(splits["test"]):
            f.write(json.dumps({"row": row, "pair": "-".join(pair_of(ex["first_language"], ex["second_language"])),
                                "conversation_type": ex["conversation_type"], "cs_type": ex["cs_type"],
                                "cs_type_id": CS_TYPES.index(ex["cs_type"]), "turns": get_turns(ex)},
                               ensure_ascii=False) + "\n")
    print(f"wrote {ASSETS_DIR / 'test_rows.jsonl'}")

    tok_dir = CKPT_DIR / MBERT_TOK_DIR
    if args.mbert_tokenizer and not tok_dir.exists():
        mb = AutoTokenizer.from_pretrained("bert-base-multilingual-cased")
        han = re.compile(r"[一-鿿㐀-䶿]")
        train_han = {ch for t in splits["train"][TEXT_COL] for ch in han.findall(str(t))}
        added = sorted(ch for ch in train_han if mb.convert_tokens_to_ids(ch) == mb.unk_token_id)
        mb.add_tokens(added)
        mb.save_pretrained(tok_dir)
        print(f"mBERT tokenizer: added {len(added)} Han characters (notebook 241), vocabulary {len(mb)} "
              f"(notebook 119788) -> {tok_dir}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
