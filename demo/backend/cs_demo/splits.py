"""Reproduces the notebook's Section 4 train / val / test split (same filters, seed and sampling order).

Only the offline build scripts use this; the server never loads the (gated) dataset.
"""
from __future__ import annotations

import re

import numpy as np

from .pipeline import CONV_TYPES, PAIR_NAMES, TEXT_COL, pair_of

ROWS_PER_PAIR_TYPE = 3400
SPLIT_FRAC = (0.8, 0.1, 0.1)
SEED = 0
DATASET = "Shelton1013/SwitchLingua_text"

SCRIPT_RE = {"ar": re.compile(r"[؀-ۿ]"), "hi": re.compile(r"[ऀ-ॿ]"),
             "yue": re.compile(r"[一-鿿㐀-䶿]"), "zh": re.compile(r"[一-鿿㐀-䶿]"),
             "ko": re.compile(r"[가-힯ᄀ-ᇿ]"), "ru": re.compile(r"[Ѐ-ӿ]"),
             "ja": re.compile(r"[぀-ヿ]")}


def has_x_script(text, pair):
    rx = SCRIPT_RE.get(pair[1])
    return True if rx is None else bool(rx.search(text))


def load_splits():
    """Returns (ds, order): the HF dataset and, per split, the dataset row indices in split order.

    The position in `order[split]` is the notebook's `row` (index within the split).
    """
    from datasets import load_dataset
    ds = load_dataset(DATASET)["train"]
    meta = ds.select_columns(["first_language", "second_language", "conversation_type", "cs_type", TEXT_COL]).to_pandas()
    pairs = [pair_of(a, b) for a, b in zip(meta.first_language, meta.second_language)]
    meta["pair"] = ["-".join(p) if p else None for p in pairs]
    meta["script_ok"] = [p is None or has_x_script(t, p) for p, t in zip(pairs, meta[TEXT_COL])]
    sel = meta[meta.pair.isin(PAIR_NAMES) & meta.conversation_type.isin(CONV_TYPES)]
    sel = sel[sel.script_ok | (sel.pair == "en-hi")]

    rng = np.random.default_rng(SEED)
    split_idx = {"train": [], "val": [], "test": []}
    for _, g in sel.groupby(["pair", "conversation_type"]):
        g = g.sample(n=min(ROWS_PER_PAIR_TYPE, len(g)), random_state=SEED)
        for _, gc in g.groupby("cs_type"):
            a, b = int(len(gc) * SPLIT_FRAC[0]), int(len(gc) * (SPLIT_FRAC[0] + SPLIT_FRAC[1]))
            split_idx["train"] += gc.index[:a].tolist()
            split_idx["val"] += gc.index[a:b].tolist()
            split_idx["test"] += gc.index[b:].tolist()
    order = {k: rng.permutation(v).tolist() for k, v in split_idx.items()}
    return ds, order
