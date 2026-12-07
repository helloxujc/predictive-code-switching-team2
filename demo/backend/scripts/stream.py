"""Streaming simulation (R-DELIV-2): feed text word by word and print the next-word switch probability and the
anticipated duration after each word. Run from project/:

    uv run --extra demo python demo/backend/scripts/stream.py --pair en-es "I was going to the store pero no tenía dinero"
    echo "..." | uv run --extra demo python demo/backend/scripts/stream.py --pair en-es --model mbert
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cs_demo.pipeline import LANG_NAME, PAIR_BY_NAME, PAIR_NAMES  # noqa: E402
from cs_demo.predictor import DUR_LABELS, Predictor, other_lang  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="?", help="text to stream (default: stdin)")
    ap.add_argument("--pair", required=True, choices=PAIR_NAMES)
    ap.add_argument("--model", default="xlmr", choices=["xlmr", "mbert", "baseline"])
    ap.add_argument("--allow-untrained", action="store_true")
    args = ap.parse_args()
    text = (args.text if args.text is not None else sys.stdin.read()).strip()
    pred = Predictor.load([args.model] if args.model != "baseline" else [], allow_untrained=args.allow_untrained)
    if args.model not in pred.available:
        sys.exit(f"{args.model} is not available (checkpoint or baseline asset missing)")
    if pred.is_untrained(args.model):
        print("WARNING: untrained heads, the numbers are meaningless\n")
    pair = PAIR_BY_NAME[args.pair]

    words = pred.run([text], args.pair, [args.model])
    print(f"{'prefix ends with':24} {'lang':5} {'P(switch)':>9}  prediction")
    for i, w in enumerate(words):
        # Re-run on the growing prefix, exactly as a live client does: the model only ever sees the prefix.
        p = pred.run([text[:w["end"]]], args.pair, [args.model])[-1]["preds"][args.model]
        if p["switch"]:
            msg = f"SWITCH -> {LANG_NAME[other_lang(pair, w['lang'])]}, next run {DUR_LABELS[p['dur_bin']]} words"
        else:
            msg = f"stays in {LANG_NAME[w['lang']]}"
        actual = "   [actual: switch]" if i + 1 < len(words) and words[i + 1]["lang"] != w["lang"] else ""
        print(f"{w['w']:24} {w['lang']:5} {p['p_switch']:9.3f}  {msg}{actual}")


if __name__ == "__main__":
    main()
