"""Token-lookup baseline (notebook Section 8 `token_lookup`), fitted offline and served from a JSON file."""
from __future__ import annotations

import json
from collections import Counter, defaultdict

import numpy as np


def f1(y, yhat):
    y, yhat = np.asarray(y), np.asarray(yhat)
    tp = int(((y == 1) & (yhat == 1)).sum()); fp = int(((y == 0) & (yhat == 1)).sum()); fn = int(((y == 1) & (yhat == 0)).sum())
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


class TokenLookup:
    """P(switch | x_t) per sub-word id (add-one smoothed toward the global rate) and its most frequent duration bin."""

    def __init__(self, tokenizer_name, prior, threshold, p_switch, dur_tok, dur_major, pairs=None):
        self.tokenizer_name, self.prior, self.threshold = tokenizer_name, prior, threshold
        self.p_switch, self.dur_tok, self.dur_major = p_switch, dur_tok, dur_major
        self.pairs = pairs   # pairs it was fitted on (None: all 13)

    @classmethod
    def fit(cls, tokenizer_name, train, val, pairs=None):
        """train / val: arrays of (tok, y_sw, y_dur) at the labeled positions (y_sw != -100)."""
        tr = np.asarray(train)
        tok, y, dur = tr[:, 0], tr[:, 1], tr[:, 2]
        prior = float(y.mean())
        sums, counts = Counter(tok[y == 1].tolist()), Counter(tok.tolist())
        p_switch = {int(t): (sums[t] + prior) / (c + 1) for t, c in counts.items()}
        va = np.asarray(val)
        p_val = np.array([p_switch.get(int(t), prior) for t in va[:, 0]])
        grid = np.linspace(0.05, 0.95, 91)
        threshold = float(max(grid, key=lambda th: f1(va[:, 1], (p_val > th).astype(int))))
        sw_tok, sw_dur = tok[y == 1], dur[y == 1]
        bins = Counter(sw_dur.tolist())
        dur_major = int(min(b for b, n in bins.items() if n == max(bins.values())))   # pandas mode(): smallest of ties
        by_tok = defaultdict(Counter)
        for t, d in zip(sw_tok.tolist(), sw_dur.tolist()):
            by_tok[t][d] += 1
        # pandas idxmax over columns 0, 1, 2: the smallest bin among ties
        dur_tok = {int(t): min(b for b in c if c[b] == max(c.values())) for t, c in by_tok.items()}
        return cls(tokenizer_name, prior, threshold, p_switch, dur_tok, dur_major, pairs)

    def predict(self, toks):
        """Returns P(switch), switch decision and duration bin for each sub-word id."""
        p = np.array([self.p_switch.get(int(t), self.prior) for t in toks])
        dur = np.array([self.dur_tok.get(int(t), self.dur_major) for t in toks], dtype=int)
        return p, p > self.threshold, dur

    def save(self, path):
        path.write_text(json.dumps({"tokenizer": self.tokenizer_name, "pairs": self.pairs,
                                    "prior": self.prior, "threshold": self.threshold,
                                    "dur_major": self.dur_major, "p_switch": self.p_switch, "dur_tok": self.dur_tok}))

    @classmethod
    def load(cls, path):
        d = json.loads(path.read_text())
        return cls(d["tokenizer"], d["prior"], d["threshold"], {int(k): v for k, v in d["p_switch"].items()},
                   {int(k): v for k, v in d["dur_tok"].items()}, d["dur_major"], d.get("pairs"))
