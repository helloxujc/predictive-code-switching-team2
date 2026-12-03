"""Loading the trained multitask checkpoints and scoring prefix windows.

`MultiTaskModel` and the windowing / `collate` logic match the notebook (Sections 6 and 9), so a window is scored exactly
as in `ko_predict` / `evaluate_model`.

The demo serves the en-ko checkpoints of notebook Section 9 (`ko_train`), saved to Google Drive as
`MyDrive/cs6140_en_ko/`. Copy that folder to `project/checkpoints/en_ko/` (the notebook's own non-Colab `KO_OUT`):

    checkpoints/en_ko/xlmr_best.pt   checkpoints/en_ko/mbert_best.pt   checkpoints/en_ko/mbert_tokenizer/

A ko_train checkpoint holds {"model", "state_dict", "threshold", "step", "val", "config"}: the model predicts a switch when
P(switch) > its val-tuned `threshold` (as in the notebook's ko_score), and `config` gives the pairs, punct, window and
context it was trained with. Section 6 checkpoints (no `config`) are read too: argmax (0.5), all 13 pairs, window 64.
"""
from __future__ import annotations

import hashlib
import logging
import os
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

from .pipeline import MODELS, PROJECT_DIR, WINDOW

log = logging.getLogger(__name__)

# Where checkpoints are looked for, in order: CS_DEMO_CKPT_DIR if set, else checkpoints/en_ko/ then data/.
CKPT_DIRS = ([Path(os.environ["CS_DEMO_CKPT_DIR"])] if os.environ.get("CS_DEMO_CKPT_DIR")
             else [PROJECT_DIR / "checkpoints" / "en_ko", PROJECT_DIR / "data"])
CKPT_DIR = CKPT_DIRS[0]
CKPT_NAME = os.environ.get("CS_DEMO_CKPT_NAME", "best")   # "best" or "step6000" (the compute-matched checkpoint)
MBERT_TOK_DIR = "mbert_tokenizer"
ARGMAX_THRESHOLD = 0.5
# Buffers whose presence in a state dict depends on the transformers version (not learned weights).
VERSION_BUFFERS = ("position_ids", "token_type_ids")


class CheckpointMissing(FileNotFoundError):
    pass


def _dirs(ckpt_dir):
    return CKPT_DIRS if ckpt_dir is None else [Path(ckpt_dir)]


def ckpt_path(model, ckpt_dir=None, name=CKPT_NAME):
    """The first `<model>_<name>.pt` found in the checkpoint folders (or where it would go in the first one)."""
    paths = [d / f"{model}_{name}.pt" for d in _dirs(ckpt_dir)]
    return next((p for p in paths if p.exists()), paths[0])


class MultiTaskModel(nn.Module):
    """Shared encoder (XLM-R / mBERT) + parallel switch and duration heads (notebook `MultiTaskModel`)."""

    def __init__(self, encoder, n_dur=3, dropout=0.1):
        super().__init__()
        self.encoder = encoder
        H = encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.switch_head = nn.Linear(H, 2)
        self.duration_head = nn.Linear(H, n_dur)

    def forward(self, batch):
        out = self.encoder(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                           position_ids=batch["position_ids"])
        h = self.dropout(out.last_hidden_state[:, -1, :])
        return self.switch_head(h), self.duration_head(h)


def collate(windows, tokenizer, model):
    """Notebook `collate`: prepend <s> / [CLS], left-pad, positions counted from the first real token."""
    seqs = [[tokenizer.cls_token_id] + w for w in windows]
    L = max(map(len, seqs))
    ids = torch.tensor([[tokenizer.pad_token_id] * (L - len(s)) + s for s in seqs])
    mask = torch.tensor([[0] * (L - len(s)) + [1] * len(s) for s in seqs])
    pos = mask.cumsum(1) * mask + tokenizer.pad_token_id if model == "xlmr" else (mask.cumsum(1) - 1).clamp(min=0)
    return {"input_ids": ids, "attention_mask": mask, "position_ids": pos}


def load_tokenizer(model, ckpt_dir=None, allow_untrained=False):
    if model == "mbert":
        dirs = [d / MBERT_TOK_DIR for d in _dirs(ckpt_dir)]
        tok_dir = next((d for d in dirs if d.exists()), None)
        if tok_dir is not None:
            return AutoTokenizer.from_pretrained(tok_dir)
        if not allow_untrained:
            raise CheckpointMissing(f"{dirs[0]} not found (the extended mBERT tokenizer saved next to the checkpoint)")
        log.warning("mBERT: %s not found, using the base tokenizer (no added Han characters)", dirs[0])
    return AutoTokenizer.from_pretrained(MODELS[model])


@dataclass
class ModelInfo:
    """What the checkpoint says about how to use it."""
    threshold: float = ARGMAX_THRESHOLD   # predict a switch when P(switch) > threshold
    pairs: list[str] | None = None        # pairs it was trained on (None: all 13)
    window: int = WINDOW
    step: int | None = None
    val: dict | None = None               # val scores stored with a ko_train checkpoint
    fingerprint: str | None = None        # identifies the checkpoint file (None when untrained)
    file: str | None = None


class SwitchModel:
    """One loaded backbone: tokenizer + network + checkpoint info + a cache of scored windows.

    The model is prefix-only, so the window of an earlier word does not change while the user keeps typing; caching
    by window makes each keystroke-level request score only the new words.
    """

    def __init__(self, name, tokenizer, net, untrained, device, info=None, batch_size=64, cache_size=8192):
        self.name, self.tokenizer, self.net, self.untrained = name, tokenizer, net, untrained
        self.info = info or ModelInfo()
        self.device, self.batch_size = device, batch_size
        self._cache: OrderedDict[tuple, tuple] = OrderedDict()
        self._cache_size = cache_size
        self._lock = threading.Lock()

    @property
    def threshold(self):
        return self.info.threshold

    @property
    def fingerprint(self):
        return self.info.fingerprint

    @torch.inference_mode()
    def score(self, windows):
        """P(switch) and duration-bin probabilities for each window. Returns (n,), (n, 3) arrays."""
        with self._lock:
            keys = [tuple(w) for w in windows]
            todo = list(dict.fromkeys(k for k in keys if k not in self._cache))
            for s in range(0, len(todo), self.batch_size):
                chunk = todo[s:s + self.batch_size]
                batch = {k: v.to(self.device) for k, v in collate([list(c) for c in chunk], self.tokenizer, self.name).items()}
                sw, dur = self.net(batch)
                p_sw = sw.float().softmax(-1)[:, 1].cpu().numpy()
                p_dur = dur.float().softmax(-1).cpu().numpy()
                for c, a, b in zip(chunk, p_sw, p_dur):
                    self._cache[c] = (float(a), b)
            out = [self._cache[k] for k in keys]
            for k in keys:
                self._cache.move_to_end(k)
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        if not out:
            return np.zeros(0), np.zeros((0, 3))
        return np.array([o[0] for o in out]), np.stack([o[1] for o in out])


def fingerprint(path, chunk=1 << 20):
    """Cheap checkpoint identity: sha256 of the size and the first / last MiB (changes whenever the model is retrained)."""
    h = hashlib.sha256()
    size = path.stat().st_size
    h.update(str(size).encode())
    with open(path, "rb") as f:
        h.update(f.read(chunk))
        f.seek(max(0, size - chunk))
        h.update(f.read(chunk))
    return h.hexdigest()[:16]


def default_device():
    if os.environ.get("CS_DEMO_DEVICE"):
        return os.environ["CS_DEMO_DEVICE"]
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def read_checkpoint(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception as e:   # older numpy scalars in the stored val record; the notebook loads with weights_only=False
        log.warning("%s: safe load failed (%s); loading with weights_only=False", path.name, type(e).__name__)
        return torch.load(path, map_location="cpu", weights_only=False)


def load_model(model, ckpt_dir=None, allow_untrained=False, device=None, name=CKPT_NAME):
    """Load a trained checkpoint saved by the notebook (`ko_train`, or `train_model` / `train_mbert`).

    allow_untrained: if the checkpoint is missing, use the pretrained encoder with randomly initialized heads instead.
    Its predictions are meaningless; it only exists so the API can be exercised before the checkpoints are copied.
    """
    device = device or default_device()
    path = ckpt_path(model, ckpt_dir, name)
    tok = load_tokenizer(model, ckpt_dir, allow_untrained)
    if path.exists():
        ckpt = read_checkpoint(path)
        if ckpt.get("model", model) != model:
            raise ValueError(f"{path} holds a {ckpt['model']} model, expected {model}")
        cfg = ckpt.get("config") or {}
        punct, context = cfg.get("punct", ckpt.get("punct", "keep")), cfg.get("context", "dialogue")
        if punct != "keep" or context != "dialogue" or cfg.get("conv"):
            raise ValueError(f"{path}: trained with punct={punct!r}, context={context!r}, conv={cfg.get('conv')!r}; "
                             f"the demo supports punct='keep', context='dialogue', all conversation types")
        encoder = AutoModel.from_config(AutoConfig.from_pretrained(MODELS[model]))
        sd = ckpt["state_dict"]
        n_vocab = ckpt.get("vocab_size") or sd["encoder.embeddings.word_embeddings.weight"].shape[0]
        if n_vocab != encoder.get_input_embeddings().num_embeddings:
            encoder.resize_token_embeddings(n_vocab, mean_resizing=False)   # the checkpoint overwrites the new rows
        if len(tok) > n_vocab:
            raise ValueError(f"{model}: tokenizer has {len(tok)} entries but the checkpoint only {n_vocab} embeddings; "
                             f"use the tokenizer saved with the checkpoint")
        net = MultiTaskModel(encoder)
        missing, unexpected = net.load_state_dict(sd, strict=False)
        bad = [k for k in missing + unexpected if not k.endswith(VERSION_BUFFERS)]
        if bad:
            raise ValueError(f"{path}: state dict does not match MultiTaskModel: {bad[:10]}")
        info = ModelInfo(threshold=float(ckpt.get("threshold", ARGMAX_THRESHOLD)), pairs=cfg.get("pairs") or ckpt.get("pairs"),
                         window=int(cfg.get("window", WINDOW)), step=ckpt.get("step"),
                         val={k: v for k, v in (ckpt.get("val") or {}).items() if isinstance(v, (int, float, str))} or None,
                         fingerprint=fingerprint(path), file=str(path))
        untrained = False
        log.info("%s: loaded %s (step %s, threshold %.2f, pairs %s, fingerprint %s)", model, path, info.step,
                 info.threshold, info.pairs, info.fingerprint)
    elif allow_untrained:
        torch.manual_seed(0)
        encoder = AutoModel.from_pretrained(MODELS[model])
        if len(tok) != encoder.get_input_embeddings().num_embeddings:
            encoder.resize_token_embeddings(len(tok))
        net = MultiTaskModel(encoder)
        untrained, info = True, ModelInfo()
        log.warning("%s: %s not found, serving UNTRAINED heads (predictions are meaningless)", model, path)
    else:
        raise CheckpointMissing(f"{path} not found")
    net.eval().to(device)
    return SwitchModel(model, tok, net, untrained, device, info)
