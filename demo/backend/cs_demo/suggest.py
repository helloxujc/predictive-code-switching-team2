"""Next-word suggestions: the switch model picks the language of the next word, a masked LM picks the word.

    P(word) = P(language of the next word) × P(word | that language)

- P(word | language): xlm-roberta-base's pretrained masked-LM head, with a <mask> appended to the typed text. The
  whole vocabulary is indexed by language once (sub-words that start a word, labeled with the word-level LID), and each
  language's best words are taken from the LM's full distribution, renormalized within that language. Taking them
  from a top-N pool does not work: after an English sentence even the LM's top 4,000 tokens contain no Korean word, so
  a predicted switch to Korean could not be suggested.
- P(language): from the trained switch model, mapped through the checkpoint's own threshold so that the decision
  boundary becomes 0.5. With threshold 0.93, p = 0.84 ("no switch") gives P(other language) = 0.45, p = 0.9986 gives
  0.99. The suggestions therefore follow the model's switch decision.

`plain` is the LM alone (its top words in its own order); `aware` is the combination. The LM is not one of the project's
trained models; it is a stand-in that needs no extra download (a causal LM would give better whole words).
"""
from __future__ import annotations

import threading

import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

from .pipeline import LATIN_LID, PAIR_BY_NAME, char_script, word_lid

LM_NAME = "xlm-roberta-base"
PER_LANG = 40        # candidates kept per language


def p_other(p_switch, threshold):
    """P(next word is in the other language), with the model's threshold mapped to 0.5 (piecewise linear)."""
    if p_switch <= threshold:
        return 0.5 * p_switch / threshold
    return 0.5 + 0.5 * (p_switch - threshold) / (1 - threshold)


def combine(cands, cur_lang, q_other, k):
    """Rerank (word, lang, lm_prob) candidates: P(lang) × P(word | lang). Pure function (tested without a model)."""
    totals = {}
    for _, lang, p in cands:
        totals[lang] = totals.get(lang, 0.0) + p
    scored = []
    for w, lang, p in cands:
        p_lang = 1 - q_other if lang == cur_lang else q_other
        scored.append({"w": w, "lang": lang, "score": round(p_lang * p / totals[lang], 5)})
    return sorted(scored, key=lambda c: -c["score"])[:k]


def is_word_start(piece):
    """A sub-word that can be offered as a whole next word."""
    word = piece.lstrip("▁")
    if not word or not any(c.isalpha() for c in word):
        return False
    starts = piece.startswith("▁") or char_script(word[0]) in ("HAN", "JAPANESE")
    if not starts:
        return False
    if len(word) == 1 and char_script(word) == "LATIN" and word not in ("I", "a", "A"):
        return False                     # stray letters ("x", "s")
    return all(c.isalnum() or c in "'-" for c in word)


class Suggester:
    def __init__(self, device="cpu"):
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(LM_NAME)
        dtype = torch.float16 if device in ("cuda", "mps") else torch.float32   # half the memory on a GPU
        self.lm = AutoModelForMaskedLM.from_pretrained(LM_NAME, dtype=dtype).eval().to(device)
        self._lock = threading.Lock()
        self._vocab = self.tok.convert_ids_to_tokens(list(range(len(self.tok))))
        self._lang_ids: dict[tuple, dict[str, torch.Tensor]] = {}

    def lang_ids(self, pair):
        """Token ids that start a word, per language of the pair (computed once per pair, a few seconds)."""
        if pair not in self._lang_ids:
            ids = {lang: [] for lang in pair}
            for i, piece in enumerate(self._vocab):
                if is_word_start(piece):
                    lang = word_lid(piece.lstrip("▁"), pair, LATIN_LID)
                    if lang in ids:
                        ids[lang].append(i)
            self._lang_ids[pair] = {lang: torch.tensor(v, device=self.device) for lang, v in ids.items()}
        return self._lang_ids[pair]

    @torch.inference_mode()
    def candidates(self, text, pair):
        """[(word, lang, lm_prob)]: up to PER_LANG words per language of the pair, best first."""
        text = text.rstrip()
        cjk_end = bool(text) and char_script(text[-1]) in ("HAN", "JAPANESE")
        masked = text + ("" if cjk_end or not text else " ") + self.tok.mask_token
        enc = self.tok(masked, return_tensors="pt", truncation=True, max_length=256).to(self.device)
        with self._lock:
            logits = self.lm(**enc).logits[0]
        at = (enc["input_ids"][0] == self.tok.mask_token_id).nonzero()[-1].item()
        probs = logits[at].float().softmax(-1)
        out = []
        for lang, ids in self.lang_ids(pair).items():
            if not len(ids):
                continue
            p_lang = probs[ids]
            top = p_lang.topk(min(len(ids), PER_LANG * 3))
            seen = set()
            for p, j in zip(top.values.tolist(), top.indices.tolist()):
                word = self._vocab[ids[j].item()].lstrip("▁")
                if word.lower() in seen:
                    continue
                seen.add(word.lower())
                out.append((word, lang, p))
                if len(seen) >= PER_LANG:
                    break
        return sorted(out, key=lambda c: -c[2])

    def suggest(self, text, pair_name, p_switch, threshold, cur_lang, k=5):
        pair = PAIR_BY_NAME[pair_name]
        cands = self.candidates(text, pair)
        plain = [{"w": w, "lang": lang, "score": round(p, 5)} for w, lang, p in cands][:k]
        if p_switch is None or cur_lang is None:
            return plain, plain
        return plain, combine(cands, cur_lang, p_other(p_switch, threshold), k)
