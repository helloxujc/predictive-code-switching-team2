"""Check that the served checkpoints reproduce the notebook's en-ko test scores (Section 9.7). Run from project/:

    uv run --extra demo python demo/backend/scripts/check_parity.py [--models xlmr mbert] [--rows N]

Scores the full en-ko test split (683 rows) through the same code path the API uses, at the notebook's evaluation
positions (y_sw != -100), with each checkpoint's val-tuned threshold, and prints switch F1 / precision / recall and
duration accuracy next to the notebook. Small differences (<0.005) come from fp16 on the T4 vs. fp32 here; a large gap
means a preprocessing or loading mismatch. --rows N scores a sample of N rows (quicker, less exact).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from cs_demo.baseline import f1  # noqa: E402
from cs_demo.predictor import ASSETS_DIR, TRAIN_MAX_LEN, Predictor  # noqa: E402

# Notebook 9.7 (en-ko test split): (step, threshold) -> F1, precision, recall, dur acc
NOTEBOOK = {("xlmr", 17000): (0.872, 0.915, 0.832, 0.719), ("xlmr", 6000): (0.863, 0.876, 0.851, 0.709),
            ("mbert", 4000): (0.864, 0.889, 0.841, 0.710), ("mbert", 6000): (0.860, 0.881, 0.839, 0.707),
            ("baseline", None): (0.759, 0.784, 0.736, 0.638)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["xlmr", "mbert", "baseline"])
    ap.add_argument("--rows", type=int, default=0, help="score a random sample of N rows instead of all")
    args = ap.parse_args()
    pred = Predictor.load([m for m in args.models if m != "baseline"])
    pairs = pred.pairs
    rows = [r for r in map(json.loads, open(ASSETS_DIR / "test_rows.jsonl")) if r["pair"] in pairs]
    if args.rows:
        rows = random.Random(0).sample(rows, min(args.rows, len(rows)))
    print(f"pairs {pairs}: {len(rows)} test rows")
    print(f"{'model':9} {'step':>6} {'thr':>5} {'n':>6} | {'F1':>6} {'P':>6} {'R':>6} {'dur':>6} | notebook F1/P/R/dur")
    for m in [m for m in args.models if m in pred.available]:
        t = time.time()
        y, yh, d, dh = [], [], [], []
        for r in rows:
            for g in pred.run(r["turns"], r["pair"], [m], max_len=TRAIN_MAX_LEN):
                w = g["preds"][m]
                if g["gold_switch"] == -100 or w is None:      # the notebook's evaluation positions
                    continue
                y.append(g["gold_switch"]); yh.append(int(w["switch"]))
                if g["gold_switch"] == 1:
                    d.append(g["gold_dur"]); dh.append(w["dur_bin"])
        y, yh = np.array(y), np.array(yh)
        tp = int(((y == 1) & (yh == 1)).sum())
        res = (f1(y, yh), tp / max(int(yh.sum()), 1), tp / max(int(y.sum()), 1), float(np.mean(np.array(d) == np.array(dh))))
        step = pred.models[m].info.step if m in pred.models else None
        ref = NOTEBOOK.get((m, step))
        ref_s = " ".join(f"{x:.3f}" for x in ref) if ref else "(no reference for this checkpoint)"
        flag = "" if not ref or abs(res[0] - ref[0]) < 0.01 else "   <-- check"
        print(f"{m:9} {step or '-':>6} {pred.threshold(m):5.2f} {len(y):6} | " + " ".join(f"{x:6.3f}" for x in res)
              + f" | {ref_s}{flag}   ({time.time() - t:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
