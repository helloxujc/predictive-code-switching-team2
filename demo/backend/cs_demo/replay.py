"""Replay tab: test-set sentences built on request from row numbers, so the repository holds no dataset text.

- demo/demo_data/replay_selection.json (committed) lists the chosen test rows per pair, e.g. {"en-ko": [4734, 6144]}.
- The sentence text comes from demo/backend/assets/test_rows.jsonl, which build_assets.py writes on each machine from
  that person's own access to the gated dataset (git-ignored: SwitchLingua's terms forbid redistributing it).
- p_switch is computed by the XLM-R the server is serving, so it always matches /predict and never goes stale.
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

from .pipeline import CS_TYPES, DEMO_DIR
from .predictor import ASSETS_DIR, TRAIN_MAX_LEN

SELECTION_FILE = Path(os.environ.get("CS_DEMO_REPLAY_SELECTION", DEMO_DIR / "demo_data" / "replay_selection.json"))
TEST_ROWS_FILE = Path(os.environ.get("CS_DEMO_TEST_ROWS", ASSETS_DIR / "test_rows.jsonl"))
CS_TYPE_CODE = {"Intersentential": "inter", "Intrasentential": "intra", "Extra-sentential / Tag switching": "extra"}
assert set(CS_TYPE_CODE) == set(CS_TYPES)
MODEL = "xlmr"   # the frontend's DEMO_MODEL: Replay shows the same model as Live typing


class ReplayError(Exception):
    """Replay cannot be served; `status` is the HTTP status, the message says what to do."""

    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def load_selection():
    return json.loads(SELECTION_FILE.read_text()) if SELECTION_FILE.exists() else {}


_rows_cache: dict = {}
_rows_lock = threading.Lock()


def test_rows():
    """{row: test row} from test_rows.jsonl (read once)."""
    with _rows_lock:
        if "rows" not in _rows_cache:
            if not TEST_ROWS_FILE.exists():
                raise ReplayError(503, f"{TEST_ROWS_FILE.name} not found: run demo/backend/scripts/build_assets.py "
                                       f"once (it needs your Hugging Face access to SwitchLingua)")
            _rows_cache["rows"] = {r["row"]: r for r in map(json.loads, TEST_ROWS_FILE.open())}
        return _rows_cache["rows"]


def sentence(pred, row, model=MODEL):
    """One test row in the /replay format: words, langs, gold_switch, p_switch, threshold, cs_type, row."""
    groups = pred.run(row["turns"], row["pair"], [model], max_len=TRAIN_MAX_LEN)
    if any(g["preds"][model] is None for g in groups):
        raise ReplayError(500, f"test row {row['row']} is longer than {TRAIN_MAX_LEN} sub-words; pick another row")
    return {"words": [g["w"] for g in groups], "langs": [g["lang"] for g in groups],
            "gold_switch": [max(g["gold_switch"], 0) for g in groups],     # last word: -100 -> 0 (no next word)
            "p_switch": [g["preds"][model]["p_switch"] for g in groups],
            "threshold": pred.threshold(model),
            "cs_type": CS_TYPE_CODE[row["cs_type"]], "row": row["row"]}


def check_row(row_id, pair, rows):
    """The test row, if it is a single-turn row of `pair` (the Replay requirement)."""
    r = rows.get(row_id)
    if r is None:
        raise ReplayError(500, f"{SELECTION_FILE.name}: row {row_id} is not in the test split")
    if r["pair"] != pair or r["conversation_type"] != "single_turn":
        raise ReplayError(500, f"{SELECTION_FILE.name}: row {row_id} is a {r['conversation_type']} {r['pair']} row; "
                               f"Replay uses single-turn {pair} test rows")
    return r


class ReplayBuilder:
    """Builds and caches the sentences of each pair (keyed by the selection and the served checkpoint)."""

    def __init__(self, predictor):
        self.pred = predictor
        self._cache: dict[tuple, list] = {}
        self._lock = threading.Lock()

    def sentences(self, pair):
        ids = load_selection().get(pair)
        if not ids:
            raise ReplayError(404, f"no replay rows for {pair} in {SELECTION_FILE.name} (list candidates with "
                                   f"demo/backend/scripts/build_replay.py --list)")
        if MODEL not in self.pred.models:
            raise ReplayError(503, "XLM-R is not loaded: Replay shows its predictions")
        key = (pair, tuple(ids), self.pred.models[MODEL].fingerprint)
        with self._lock:
            if key not in self._cache:
                rows = test_rows()
                self._cache[key] = [sentence(self.pred, check_row(i, pair, rows)) for i in ids]
            return self._cache[key]
