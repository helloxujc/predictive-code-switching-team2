"""FastAPI server for the code-switching demo. Run from project/:

    uv run --extra demo uvicorn cs_demo.app:app --app-dir demo/backend --port 8000

Configuration (environment variables):
  CS_DEMO_MODELS            models to load, comma-separated (default "xlmr,mbert")
  CS_DEMO_CKPT_DIR          checkpoint folder (default: project/checkpoints/en_ko/, then project/data/)
  CS_DEMO_CKPT_NAME         which ko_train checkpoint: "best" (default) or "step6000"
  CS_DEMO_BASELINE          baseline asset file (default baseline_xlmr_en-ko.json)
  CS_DEMO_ASSETS_DIR        baseline asset folder (default project/demo/backend/assets)
  CS_DEMO_REPLAY_DIR        replay files (default project/demo/demo_data)
  CS_DEMO_ALLOW_UNTRAINED   "1": serve random heads when a checkpoint is missing (development only)
  CS_DEMO_SUGGEST           "0" disables /suggest; "1" (default) loads its LM (a second XLM-R, fp16 on a GPU) in the
                            background at startup, so the first suggestion does not wait for it
  CS_DEMO_DEVICE            torch device (default cuda if available, else cpu)
  CS_DEMO_CORS_ORIGINS      comma-separated allowed origins (default "*")
  CS_DEMO_HINGLISH          "0": en-hi Latin words are not sent to the Hinglish LID (affects only `lang`)
"""
from __future__ import annotations

import json
import logging
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .pipeline import DEMO_DIR, LANG_NAME, PAIR_BY_NAME, PAIR_NAMES
from .predictor import Predictor

log = logging.getLogger("cs_demo")
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

MAX_TEXT = 2000
REPLAY_DIR = Path(os.environ.get("CS_DEMO_REPLAY_DIR", DEMO_DIR / "demo_data"))
ModelName = Literal["xlmr", "mbert", "baseline"]
PairName = Literal[tuple(PAIR_NAMES)]  # type: ignore[valid-type]


# ---------------------------------------------------------------- schemas
class TextIn(BaseModel):
    pair: PairName = Field(examples=["en-es"])
    text: str = Field(max_length=MAX_TEXT, examples=["I was going to the store pero no tenía dinero, so I went"])


class PredictIn(TextIn):
    model: ModelName = "xlmr"


class CompareIn(TextIn):
    models: list[ModelName] | None = Field(None, description="default: every loaded model and the baseline")


class SuggestIn(TextIn):
    model: Literal["xlmr", "mbert"] = "xlmr"
    k: int = Field(5, ge=1, le=20)


class WordOut(BaseModel):
    w: str = Field(description="exact substring of the input text (words are returned in order)")
    start: int = Field(description="char offset of w in the input text")
    end: int
    lang: str = Field(description='language of this word: "en" or the second half of the pair code')
    p_switch: float = Field(description="P(the next word is in the other language), from the prefix up to this word")
    switch: bool = Field(description="p_switch > threshold")
    dur_probs: list[float] = Field(description="P(next run is 1-2 / 3-6 / 7+ words), meaningful when switch")
    dur_bin: int


class NextOut(BaseModel):
    p_switch: float
    switch: bool
    lang: str
    dur_bin: int
    dur_label: str
    dur_probs: list[float]


class PredictOut(BaseModel):
    pair: str
    model: str
    threshold: float
    words: list[WordOut]
    next_lang: str | None = Field(description="predicted language of the next word (null for empty text)")
    next: NextOut | None
    untrained: bool


class CompareOut(BaseModel):
    pair: str
    words: list[str] = Field(description="exact substrings of the input text, in order")
    langs: list[str]
    models: dict[str, list[float]] = Field(description="P(switch after word i) per model, aligned with words")
    thresholds: dict[str, float]
    untrained: list[str]


class ReplaySentence(BaseModel):
    words: list[str]
    langs: list[str]
    gold_switch: list[int] = Field(description="1: word i+1 is in another language than word i (0 for the last word)")
    p_switch: list[float] = Field(description="XLM-R P(switch) after word i, i.e. before word i+1 is revealed")
    threshold: float = Field(description="the XLM-R checkpoint's switch threshold: predicted switch = p_switch > it")
    cs_type: Literal["intra", "inter", "extra"]
    row: int = Field(description="row index in the notebook's test split")


class Suggestion(BaseModel):
    w: str
    lang: str | None
    score: float


class SuggestOut(BaseModel):
    pair: str
    next: NextOut | None
    p_next_other: float | None = Field(description="P(next word is in the other language) used to rank `aware`: "
                                                    "p_switch mapped through the model's threshold (threshold -> 0.5)")
    plain: list[Suggestion] = Field(description="the masked LM's top next words, in its own order")
    aware: list[Suggestion] = Field(description="P(language from the switch model) × P(word | language from the LM)")


class PairOut(BaseModel):
    pair: str
    lang: str
    name: str
    available: bool = Field(description="served by the loaded models (the en-ko checkpoints serve en-ko only)")


class ModelStatus(BaseModel):
    loaded: bool
    untrained: bool = False
    fingerprint: str | None = None
    threshold: float | None = Field(None, description="switch threshold (val-tuned for ko_train checkpoints)")
    pairs: list[str] | None = Field(None, description="pairs the checkpoint was trained on (null: all 13)")
    step: int | None = None
    val: dict | None = Field(None, description="val scores stored in the checkpoint")


class ReplayStatus(BaseModel):
    pairs: list[str]
    fingerprint: str | None = Field(description="XLM-R checkpoint the replay files were generated with")
    stale: bool = Field(description="true if that is not the XLM-R checkpoint being served: rerun build_replay.py")


class HealthOut(BaseModel):
    status: str
    pairs: list[str] = Field(description="pairs the API serves")
    models: dict[str, ModelStatus]
    replay: ReplayStatus
    suggest: bool


# ---------------------------------------------------------------- state
class State:
    predictor: Predictor
    suggester = None
    suggest_enabled = True
    suggest_lock = threading.Lock()


state = State()


def replay_status():
    meta_file = REPLAY_DIR / "replay_meta.json"
    meta = json.loads(meta_file.read_text()) if meta_file.exists() else {}
    pairs = sorted(p for p in PAIR_NAMES if (REPLAY_DIR / f"replay_{p}.json").exists())
    xlmr = state.predictor.models.get("xlmr")
    served = xlmr.fingerprint if xlmr else None
    fp = meta.get("fingerprint")
    return ReplayStatus(pairs=pairs, fingerprint=fp, stale=bool(pairs) and (fp is None or fp != served))


@asynccontextmanager
async def lifespan(app):
    names = [m.strip() for m in os.environ.get("CS_DEMO_MODELS", "xlmr,mbert").split(",") if m.strip()]
    allow = os.environ.get("CS_DEMO_ALLOW_UNTRAINED", "0") == "1"
    state.predictor = Predictor.load(names, allow_untrained=allow)
    state.suggest_enabled = os.environ.get("CS_DEMO_SUGGEST", "1") != "0"
    if state.suggest_enabled and os.environ.get("CS_DEMO_SUGGEST_PRELOAD", "1") == "1":
        threading.Thread(target=_suggester, name="suggest-preload", daemon=True).start()
    rs = replay_status()
    log.info("serving %s; replay pairs: %s", state.predictor.available, rs.pairs)
    if rs.stale:
        log.warning("replay files were generated with XLM-R checkpoint %s, not the one being served: "
                    "rerun demo/backend/scripts/build_replay.py", rs.fingerprint)
    yield


app = FastAPI(title="Code-Switch Predictor API", version="2.0", lifespan=lifespan,
              description="Prefix-only prediction of the next code-switch and the length of the next language run.")
app.add_middleware(CORSMiddleware, allow_origins=os.environ.get("CS_DEMO_CORS_ORIGINS", "*").split(","),
                   allow_methods=["GET", "POST"], allow_headers=["*"])


def _require_pair(pair):
    if pair not in state.predictor.pairs:
        raise HTTPException(400, f"{pair} is not available in this demo: the loaded models were trained on "
                                 f"{', '.join(state.predictor.pairs) or 'no pair'} only")


def _require(model):
    if model not in state.predictor.available:
        raise HTTPException(404, f"model {model!r} is not loaded (available: {state.predictor.available})")


def _suggester():
    with state.suggest_lock:
        if state.suggester is None:
            from .models import default_device
            from .suggest import Suggester
            state.suggester = Suggester(default_device())
        return state.suggester


# ---------------------------------------------------------------- routes
@app.get("/health", response_model=HealthOut)
def health():
    p = state.predictor
    models = {}
    for m in ("xlmr", "mbert"):
        info = p.models[m].info if m in p.models else None
        models[m] = ModelStatus(loaded=info is not None, untrained=p.is_untrained(m),
                                **({"fingerprint": info.fingerprint, "threshold": info.threshold, "pairs": info.pairs,
                                    "step": info.step, "val": info.val} if info else {}))
    b = p.baseline
    models["baseline"] = ModelStatus(loaded=b is not None, threshold=b.threshold if b else None,
                                     pairs=b.pairs if b else None)
    return HealthOut(status="ok", pairs=p.pairs, models=models, replay=replay_status(), suggest=state.suggest_enabled)


@app.get("/pairs", response_model=list[PairOut])
def pairs():
    served = state.predictor.pairs
    return [PairOut(pair=n, lang=PAIR_BY_NAME[n][1], name=LANG_NAME[PAIR_BY_NAME[n][1]], available=n in served)
            for n in PAIR_NAMES]


@app.post("/predict", response_model=PredictOut)
def predict(req: PredictIn):
    """Per-word predictions for the text. Call it whenever the user finishes a word."""
    _require_pair(req.pair)
    _require(req.model)
    return state.predictor.predict(req.text, req.pair, req.model)


@app.post("/compare", response_model=CompareOut)
def compare(req: CompareIn):
    """The same text scored by several models. Models that are not loaded are left out of `models`."""
    _require_pair(req.pair)
    models = req.models or state.predictor.available
    for m in models:
        _require(m)
    return state.predictor.compare(req.text, req.pair, models)


@app.get("/replay/{pair}", response_model=list[ReplaySentence])
def replay(pair: PairName):
    """Test-set sentences for the Replay tab (demo/demo_data/replay_{pair}.json, written by build_replay.py)."""
    _require_pair(pair)
    f = REPLAY_DIR / f"replay_{pair}.json"
    if not f.exists():
        raise HTTPException(404, f"no replay sentences for {pair} (run demo/backend/scripts/build_replay.py)")
    return json.loads(f.read_text())


@app.post("/suggest", response_model=SuggestOut)
def suggest(req: SuggestIn):
    """Next-word suggestions: `plain` from a masked LM, `aware` reranked by the switch model's prediction."""
    if not state.suggest_enabled:
        raise HTTPException(404, "suggestions are disabled (CS_DEMO_SUGGEST=0)")
    _require_pair(req.pair)
    _require(req.model)
    from .suggest import p_other
    pred = state.predictor.predict(req.text, req.pair, req.model)
    nxt, thr = pred["next"], pred["threshold"]
    cur_lang = pred["words"][-1]["lang"] if pred["words"] else None
    plain, aware = _suggester().suggest(req.text, req.pair, nxt["p_switch"] if nxt else None, thr, cur_lang, req.k)
    return SuggestOut(pair=req.pair, next=nxt, p_next_other=round(p_other(nxt["p_switch"], thr), 4) if nxt else None,
                      plain=plain, aware=aware)
