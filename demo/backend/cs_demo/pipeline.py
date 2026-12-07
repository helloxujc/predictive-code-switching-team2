"""Text preprocessing, word-level LID, labels and sub-word alignment.

Copied from `streaming_dataloader.ipynb` (Sections 2, 3, 5 and 6) so that the demo feeds the trained models exactly the
input they saw in training. Keep it in sync with the notebook: if `TOKEN_RE`, `TEXT_NORMALIZE`, the LID rules or
`align_text` change there, change them here too (`backend/tests/test_pipeline.py` pins the notebook's toy outputs).

Only `punct="keep"` and `context="dialogue"` are supported, because the trained checkpoints use those settings.
"""
from __future__ import annotations

import ast
import os
import pickle
import re
import threading
import unicodedata
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from wordfreq import zipf_frequency

PROJECT_DIR = Path(__file__).resolve().parents[3]   # project/ (this file: project/demo/backend/cs_demo/)
DEMO_DIR = PROJECT_DIR / "demo"

# ---------------------------------------------------------------- config (notebook Section 2)
TEXT_COL = "data_generation_result"
FULLWIDTH = [(0xFF10, 0xFF19), (0xFF21, 0xFF3A), (0xFF41, 0xFF5A)]
TEXT_NORMALIZE = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-",
                                **{chr(c): chr(c - 0xFEE0) for a, b in FULLWIDTH for c in range(a, b + 1)}})
SELECTED_PAIRS = [("en", "ar"), ("en", "hi"), ("en", "yue"), ("en", "zh"),
                  ("en", "ja"), ("en", "ko"), ("en", "ru"), ("en", "es"),
                  ("en", "fr"), ("en", "de"), ("en", "vi"), ("en", "ms"),
                  ("en", "fil")]
PAIR_NAMES = ["-".join(p) for p in SELECTED_PAIRS]
PAIR_BY_NAME = dict(zip(PAIR_NAMES, SELECTED_PAIRS))
CONV_TYPES = ["single_turn", "multi-turn"]
CS_TYPES = ["Intersentential", "Intrasentential", "Extra-sentential / Tag switching"]
WINDOW = 64
MODELS = {"xlmr": "xlm-roberta-base", "mbert": "bert-base-multilingual-cased"}
LANG_CODE = {"English": "en", "Arabic": "ar", "Hindi": "hi", "Cantonese": "yue", "Chinese": "zh",
             "Japanese": "ja", "Korean": "ko", "Russian": "ru", "Spanish": "es", "French": "fr",
             "German": "de", "Italian": "it", "Malay": "ms", "Vietnamese": "vi", "Philippines": "fil"}
LANG_NAME = {"en": "English", "ar": "Arabic", "hi": "Hindi", "yue": "Cantonese", "zh": "Mandarin", "ja": "Japanese",
             "ko": "Korean", "ru": "Russian", "es": "Spanish", "fr": "French", "de": "German", "vi": "Vietnamese",
             "ms": "Malay", "fil": "Filipino"}


def pair_of(first, second):
    a, b = LANG_CODE.get(first), LANG_CODE.get(second)
    return ("en", a) if b == "en" and a not in (None, "en") else None


def get_turns(ex):
    """One normalized string per speaker turn (a single_turn row is joined into one turn)."""
    raw = ex[TEXT_COL]
    if isinstance(raw, str) and raw.strip().startswith("["):
        try:
            raw = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            pass
    parts = [str(p).translate(TEXT_NORMALIZE) for p in (raw if isinstance(raw, list) else [raw])]
    return parts if ex["conversation_type"] == "multi-turn" else [" ".join(parts)]


# ---------------------------------------------------------------- word-level LID (notebook Section 3)
SCRIPT_OF_LANG = {
    "en": "LATIN", "ar": "ARABIC", "hi": "DEVANAGARI", "yue": "HAN", "zh": "HAN",
    "ja": "JAPANESE", "ko": "HANGUL", "ru": "CYRILLIC",
    "es": "LATIN", "fr": "LATIN", "de": "LATIN", "it": "LATIN", "vi": "LATIN", "ms": "LATIN",
    "fil": "LATIN",
}


def char_script(ch):
    try:
        name = unicodedata.name(ch)
    except ValueError:
        return None
    for key in ["LATIN", "ARABIC", "DEVANAGARI", "CYRILLIC", "HANGUL"]:
        if name.startswith(key):
            return key
    if name.startswith("CJK"):
        return "HAN"
    if name.startswith(("HIRAGANA", "KATAKANA")):
        return "JAPANESE"
    return None


CJK = r"一-鿿㐀-䶿぀-ヿ"
TOKEN_RE = re.compile(rf"[{CJK}]|[^\s{CJK}]+")


def pre_tokenize(text):
    return TOKEN_RE.findall(text)


def is_punct_char(ch):
    return unicodedata.category(ch).startswith("P")


def strip_punct(words):
    out = []
    for w in words:
        i, j = 0, len(w)
        while i < j and is_punct_char(w[i]): i += 1
        while j > i and is_punct_char(w[j - 1]): j -= 1
        if i < j:
            out.append(w[i:j])
    return out


def word_lid(word, pair, latin_lid_fn=None):
    scripts = [char_script(c) for c in word if c.isalpha()]
    scripts = [s for s in scripts if s]
    if not scripts:
        return None
    script = Counter(scripts).most_common(1)[0][0]
    l1, l2 = pair
    s1, s2 = SCRIPT_OF_LANG[l1], SCRIPT_OF_LANG[l2]
    if s1 != s2:
        if script == "HAN" and "JAPANESE" in (s1, s2):
            script = "JAPANESE"
        if script == s1: return l1
        if script == s2: return l2
        return None
    if latin_lid_fn is None:
        raise ValueError(f"{pair} share a script; provide latin_lid_fn")
    return latin_lid_fn(word, pair)


def fill_neutral(lids):
    out, prev = [], None
    for l in lids:
        if l is None: l = prev
        out.append(l); prev = l
    first = next((l for l in out if l is not None), None)
    return [l if l is not None else first for l in out]


def dur_bin(n):
    return 0 if n <= 2 else (1 if n <= 6 else 2)


def make_labels(lids):
    T = len(lids)
    run_len = [0] * T
    for i in range(T - 1, -1, -1):
        run_len[i] = 1 + (run_len[i + 1] if i + 1 < T and lids[i + 1] == lids[i] else 0)
    y_sw, y_dur = [], []
    for t in range(T):
        if t == T - 1:
            y_sw.append(-100); y_dur.append(-1); continue
        sw = int(lids[t + 1] != lids[t])
        y_sw.append(sw)
        y_dur.append(dur_bin(run_len[t + 1]) if sw else -1)
    return y_sw, y_dur


WORD_CHARS = re.compile(r"[^\w'-]")


def make_latin_lid(freq_fn, margin=1.0, min_zipf=1.5):
    def latin_lid(word, pair):
        w = WORD_CHARS.sub("", word)
        if not w or w.isdigit():
            return None
        l1, l2 = pair
        f1, f2 = freq_fn(w, l1), freq_fn(w, l2)
        if max(f1, f2) < min_zipf or abs(f1 - f2) < margin:
            return None
        return l1 if f1 > f2 else l2
    return latin_lid


LATIN_LID = make_latin_lid(zipf_frequency, margin=1.0, min_zipf=1.5)

# ---- Hinglish LID (romanized Hindi vs. English for en-hi Latin-script words), loaded on first use.
# The disk cache has the notebook's format and path, so the notebook and the demo share it.
HINGLISH_NAME = "sagorsarker/codeswitch-hineng-lid-lince"
HINGLISH_MAP = {"en": "en", "hin": "hi"}
HINGLISH_CACHE_FILE = PROJECT_DIR / "data" / f"hinglish_lid_{HINGLISH_NAME.replace('/', '__')}.pkl"
HINGLISH_ENABLED = os.environ.get("CS_DEMO_HINGLISH", "1") != "0"

_hinglish = {"model": None, "cache": None}
_hinglish_lock = threading.Lock()


def _hinglish_cache():
    if _hinglish["cache"] is None:
        f = HINGLISH_CACHE_FILE
        _hinglish["cache"] = pickle.loads(f.read_bytes()) if f.exists() else {}
    return _hinglish["cache"]


def _hinglish_model():
    if _hinglish["model"] is None:
        from transformers import AutoModelForTokenClassification, AutoTokenizer
        from transformers.utils import logging as hf_logging
        hf_logging.set_verbosity_error()   # hides the unused-pooler load report, as in the notebook
        _hinglish["model"] = (AutoTokenizer.from_pretrained(HINGLISH_NAME),
                              AutoModelForTokenClassification.from_pretrained(HINGLISH_NAME).eval())
    return _hinglish["model"]


def token_lid_batch(tok, mdl, batch, label_map):
    import torch
    enc = tok([list(w) for w in batch], is_split_into_words=True, truncation=True, max_length=512, padding=True,
              return_tensors="pt")
    with torch.no_grad():
        pred = mdl(**enc).logits.argmax(-1).tolist()
    outs = []
    for b, words in enumerate(batch):
        out, seen = [None] * len(words), set()
        for i, w in enumerate(enc.word_ids(b)):
            if w is not None and w not in seen:
                seen.add(w)
                out[w] = label_map.get(mdl.config.id2label[pred[b][i]])
        outs.append(out)
    return outs


def hinglish_key(words):
    core = [strip_punct([w]) for w in words]
    idx = [i for i, c in enumerate(core) if c]
    return idx, tuple(core[i][0] for i in idx)


def hinglish_lid(key):
    with _hinglish_lock:
        cache = _hinglish_cache()
        if key not in cache:
            cache[key] = token_lid_batch(*_hinglish_model(), [key], HINGLISH_MAP)[0] if key else []
        return cache[key]


def prefetch_hinglish(keys, batch_size=64):
    """Label all uncached en-hi turns in batches and save the cache (used by the offline build scripts)."""
    with _hinglish_lock:
        cache = _hinglish_cache()
        todo = sorted({k for k in keys if k and k not in cache}, key=len)
        for s in range(0, len(todo), batch_size):
            chunk = todo[s:s + batch_size]
            cache.update(zip(chunk, token_lid_batch(*_hinglish_model(), chunk, HINGLISH_MAP)))
        if todo:
            HINGLISH_CACHE_FILE.parent.mkdir(exist_ok=True)
            HINGLISH_CACHE_FILE.write_bytes(pickle.dumps(cache))
        return len(todo)


@lru_cache(maxsize=4096)
def _word_lids(words, pair, latin_lid_fn):
    lids = [word_lid(w, pair, latin_lid_fn) for w in words]
    if pair == ("en", "hi") and HINGLISH_ENABLED:
        idx, key = hinglish_key(words)
        for i, l in zip(idx, hinglish_lid(key)):
            if lids[i] == "en":
                lids[i] = l
    return tuple(lids)


def word_lids(words, pair, latin_lid_fn=LATIN_LID):
    return list(_word_lids(tuple(words), pair, latin_lid_fn))


# ---------------------------------------------------------------- sub-word alignment (notebook Sections 5-6)
def align_text(text, pair, tokenizer, latin_lid_fn=LATIN_LID, max_len=512):
    """Notebook `align_text`, plus the word spans and filled LIDs the demo needs.

    Returns None for text without words, else a dict with the sub-word `ids` and per sub-word `sw` / `dur` / `wid`
    (`wid[k]` = index of the word whose last sub-word is k, else -1), and per word `spans` (char offsets) and `lids`.
    Unlike the training labels, `wid` is also set for the last word of the text, so the demo can predict there.
    """
    spans = [m.span() for m in TOKEN_RE.finditer(text)]
    if not spans:
        return None
    lids = fill_neutral(word_lids([text[a:b] for a, b in spans], pair, latin_lid_fn))
    y_sw, y_dur = make_labels(lids)
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, truncation=True, max_length=max_len)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    word_at = [-1] * len(text)
    for j, (a, b) in enumerate(spans):
        word_at[a:b] = [j] * (b - a)
    cover = [sorted({word_at[c] for c in range(a, b)} - {-1}) for a, b in offs]
    end_sub = {}
    for k, ws in enumerate(cover):
        for j in ws:
            end_sub[j] = k
    sw, dur, wid = [-100] * len(ids), [-1] * len(ids), [-1] * len(ids)
    for j, k in end_sub.items():
        if cover[k][-1] == j and offs[k][1] >= spans[j][1]:
            sw[k], dur[k], wid[k] = y_sw[j], y_dur[j], j
    return {"ids": ids, "sw": sw, "dur": dur, "wid": wid, "spans": spans, "lids": lids}


@dataclass
class Word:
    turn: int           # speaker turn index
    index: int          # word index within its turn
    text: str
    start: int          # char offsets within the (normalized) turn text
    end: int
    lang: str | None    # filled word-level LID
    gold_switch: int    # y_sw from the LID (-100 for the last word of a turn)
    gold_dur: int       # y_dur (-1 when no switch)
    pos: int | None     # sub-word position whose window predicts the next word (None: no sub-word ends here)


@dataclass
class Processed:
    ids: list[int]      # sub-words of all turns joined with the sep token (notebook `process_example`)
    words: list[Word]


def process_turns(turns, pair, tokenizer, latin_lid_fn=LATIN_LID, max_len=512):
    """Notebook `process_example` for raw turns (punct="keep"), keeping word-level information for the demo."""
    ids, words = [], []
    for ti, turn in enumerate(turns):
        turn = turn.translate(TEXT_NORMALIZE)
        a = align_text(turn, pair, tokenizer, latin_lid_fn, max_len)
        if a is None:
            continue
        if ids:
            ids.append(tokenizer.sep_token_id)
        base = len(ids)
        ids += a["ids"]
        pos_of = {w: base + k for k, w in enumerate(a["wid"]) if w >= 0}
        y_sw, y_dur = make_labels(a["lids"])
        for j, (s, e) in enumerate(a["spans"]):
            p = pos_of.get(j)
            words.append(Word(ti, j, turn[s:e], s, e, a["lids"][j], y_sw[j], y_dur[j],
                              p if p is not None and p < max_len else None))
    return Processed(ids[:max_len], words)


def window(ids, pos, n=WINDOW):
    """Prefix window [x_{pos-n+1}, ..., x_pos] (notebook StreamingCSDataset, context="dialogue")."""
    return ids[max(0, pos - n + 1):pos + 1]
