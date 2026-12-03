"""Word-level predictions for raw text: what the API and the scripts serve.

Unit of output ("word"): a `TOKEN_RE` word (one per Han / kana character), except that words sharing one sub-word are
merged. XLM-R encodes 今日 as one sub-word, so the model has a prediction point only after 日 (as in training, where
the label sits on the last merged word); the demo returns 今日 as one word with that prediction. When several models
are run together (/compare), a word ends only where every model has a prediction point, so all models share the same
word list. Every word therefore has a prediction from every requested model, and its `w` is the exact substring of the
input text (not the normalized text the models see).
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from .baseline import TokenLookup
from .models import CheckpointMissing, SwitchModel, load_model
from .pipeline import DEMO_DIR, MODELS, PAIR_BY_NAME, PAIR_NAMES, process_turns, window

log = logging.getLogger(__name__)

ASSETS_DIR = Path(os.environ.get("CS_DEMO_ASSETS_DIR", DEMO_DIR / "backend" / "assets"))
BASELINE_FILE = os.environ.get("CS_DEMO_BASELINE", "baseline_xlmr_en-ko.json")   # build_assets.py --pairs en-ko
DUR_LABELS = ["1-2", "3-6", "7+"]
TRAIN_MAX_LEN = 512     # notebook truncation of a row (replay / parity); live text is not truncated
LIVE_MAX_LEN = 100_000


def other_lang(pair, lang):
    l1, l2 = pair
    return l2 if lang == l1 else l1


class Predictor:
    def __init__(self, models: dict[str, SwitchModel], baseline: TokenLookup | None, baseline_tokenizer=None):
        self.models, self.baseline = models, baseline
        self.baseline_tokenizer = baseline_tokenizer

    @classmethod
    def load(cls, model_names=("xlmr", "mbert"), ckpt_dir=None, assets_dir=ASSETS_DIR, allow_untrained=False,
             device=None):
        models = {}
        for m in model_names:
            try:
                models[m] = load_model(m, ckpt_dir, allow_untrained, device)
            except CheckpointMissing as e:
                log.warning("%s not served: %s", m, e)
        baseline, btok = None, None
        bpath = Path(assets_dir) / BASELINE_FILE
        if bpath.exists():
            baseline = TokenLookup.load(bpath)
            btok = (models["xlmr"].tokenizer if "xlmr" in models
                    else AutoTokenizer.from_pretrained(MODELS[baseline.tokenizer_name]))
        else:
            log.warning("baseline not served: %s not found (run demo/backend/scripts/build_assets.py)", bpath)
        return cls(models, baseline, btok)

    @property
    def available(self):
        return list(self.models) + (["baseline"] if self.baseline else [])

    def threshold(self, model):
        """Switch decision threshold: the baseline's and each checkpoint's own val-tuned one."""
        return self.baseline.threshold if model == "baseline" else self.models[model].threshold

    @property
    def pairs(self):
        """Pairs every served model was trained on (the en-ko checkpoints: ["en-ko"])."""
        out = list(PAIR_NAMES)
        for m in self.models.values():
            if m.info.pairs:
                out = [p for p in out if p in m.info.pairs]
        if self.baseline is not None and self.baseline.pairs:
            out = [p for p in out if p in self.baseline.pairs]
        return out

    def is_untrained(self, model):
        return model in self.models and self.models[model].untrained

    # ------------------------------------------------------------------ core
    def _score(self, turns, pair, model, max_len):
        """TOKEN_RE words of the turns and {word index: prediction} at the words that end a sub-word."""
        if model == "baseline":
            if self.baseline is None:
                raise KeyError("baseline")
            proc = process_turns(turns, pair, self.baseline_tokenizer, max_len=max_len)
            idx = [i for i, w in enumerate(proc.words) if w.pos is not None]
            p, sw, dur = self.baseline.predict([proc.ids[proc.words[i].pos] for i in idx])
            dur_probs = np.eye(3)[dur]
        else:
            m = self.models[model]
            proc = process_turns(turns, pair, m.tokenizer, max_len=max_len)
            idx = [i for i, w in enumerate(proc.words) if w.pos is not None]
            p, dur_probs = m.score([window(proc.ids, proc.words[i].pos, m.info.window) for i in idx])
            sw = p > m.threshold
        preds = {i: {"p_switch": round(float(p[k]), 4), "switch": bool(sw[k]),
                     "dur_probs": [round(float(x), 4) for x in dur_probs[k]], "dur_bin": int(np.argmax(dur_probs[k]))}
                 for k, i in enumerate(idx)}
        return proc.words, preds

    def run(self, turns, pair_name, models, max_len=LIVE_MAX_LEN):
        """Words of `turns` (merged where needed, see module doc), each with every model's prediction after it.

        Each entry: dict(turn, w, start, end, lang, gold_switch, gold_dur, preds={model: {p_switch, switch, dur_probs,
        dur_bin} or None}). A prediction is None only for words cut off by `max_len` (never with the live default).
        `gold_*` are the LID labels of the merged word's last word (the switch after the word; -100 at a turn's end).
        """
        pair = PAIR_BY_NAME[pair_name]
        scored = {m: self._score(turns, pair, m, max_len) for m in models}
        words = scored[models[0]][0]
        out, start = [], 0
        for i, w in enumerate(words):
            turn_end = i + 1 == len(words) or words[i + 1].turn != w.turn
            if not turn_end and not all(i in scored[m][1] for m in models):
                continue                                  # merged with the next word
            first = words[start]
            out.append({"turn": w.turn, "w": turns[w.turn][first.start:w.end], "start": first.start, "end": w.end,
                        "lang": w.lang or pair[0], "gold_switch": w.gold_switch, "gold_dur": w.gold_dur,
                        "preds": {m: scored[m][1].get(i) for m in models}})
            start = i + 1
        return out

    # ------------------------------------------------------------------ API views
    def predict(self, text, pair_name, model):
        """POST /predict: {words:[{w, start, end, lang, p_switch, switch, dur_probs, dur_bin}], next_lang, next, ...}."""
        pair = PAIR_BY_NAME[pair_name]
        words = []
        for g in self.run([text], pair_name, [model]):
            p = g["preds"][model]
            words.append({"w": g["w"], "start": g["start"], "end": g["end"], "lang": g["lang"], **p})
        nxt = None
        if words:
            last = words[-1]
            lang = other_lang(pair, last["lang"]) if last["switch"] else last["lang"]
            nxt = {"p_switch": last["p_switch"], "switch": last["switch"], "lang": lang, "dur_bin": last["dur_bin"],
                   "dur_label": DUR_LABELS[last["dur_bin"]], "dur_probs": last["dur_probs"]}
        return {"pair": pair_name, "model": model, "threshold": self.threshold(model), "words": words,
                "next_lang": nxt["lang"] if nxt else None, "next": nxt, "untrained": self.is_untrained(model)}

    def compare(self, text, pair_name, models=None):
        """POST /compare: {words:[str], langs:[str], models:{name:[p_switch]}, thresholds, untrained}."""
        models = models or self.available
        groups = self.run([text], pair_name, models)
        return {"pair": pair_name, "words": [g["w"] for g in groups], "langs": [g["lang"] for g in groups],
                "models": {m: [g["preds"][m]["p_switch"] for g in groups] for m in models},
                "thresholds": {m: self.threshold(m) for m in models},
                "untrained": [m for m in models if self.is_untrained(m)]}
