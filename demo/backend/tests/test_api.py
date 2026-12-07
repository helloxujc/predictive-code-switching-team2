"""API contract tests (the frontend's format). They run with UNTRAINED heads: they check shapes and behaviour, not
scores, so no checkpoint is needed. The baseline asset (build_assets.py --pairs en-ko) restricts the API to en-ko."""
import json
import os
import tempfile

import pytest

TMP = tempfile.mkdtemp()
SELECTION = os.path.join(TMP, "replay_selection.json")
TEST_ROWS = os.path.join(TMP, "test_rows.jsonl")
os.environ.setdefault("CS_DEMO_ALLOW_UNTRAINED", "1")
os.environ.setdefault("CS_DEMO_MODELS", "xlmr")
os.environ["CS_DEMO_CKPT_DIR"] = tempfile.mkdtemp()      # no checkpoint here: untrained heads
os.environ["CS_DEMO_REPLAY_SELECTION"] = SELECTION
os.environ["CS_DEMO_TEST_ROWS"] = TEST_ROWS
os.environ["CS_DEMO_SUGGEST_PRELOAD"] = "0"

from fastapi.testclient import TestClient  # noqa: E402

from cs_demo.app import app, state  # noqa: E402

TEXT = "오늘 회의가 있어서 I need to prepare the slides, 그래서 너무 바빠요"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def post(client, path, **body):
    r = client.post(path, json=body)
    assert r.status_code == 200, r.text
    return r.json()


def aligned(text, words):
    """The frontend's alignWords: every w must be found, in order, as an exact substring."""
    pos = 0
    for w in words:
        idx = text.find(w, pos)
        assert idx != -1, (w, text[pos:])
        pos = idx + len(w)
    return True


def test_health_and_pairs(client):
    h = client.get("/health").json()
    assert h["pairs"] == ["en-ko"]
    assert h["models"]["xlmr"]["loaded"] and h["models"]["xlmr"]["untrained"]
    assert h["models"]["baseline"]["pairs"] == ["en-ko"] and abs(h["models"]["baseline"]["threshold"] - 0.56) < 1e-9
    assert h["replay"] == {"pairs": [], "rows": {}, "test_rows": False}
    pairs = client.get("/pairs").json()
    assert len(pairs) == 13 and [p["pair"] for p in pairs if p["available"]] == ["en-ko"]


def test_other_pairs_are_rejected_with_a_message(client):
    for path, body in (("/predict", {"pair": "en-es", "text": "hola"}), ("/compare", {"pair": "en-es", "text": "hola"})):
        r = client.post(path, json=body)
        assert r.status_code == 400 and "en-ko" in r.json()["detail"]
    assert client.get("/replay/en-es").status_code == 400


def test_predict_format(client):
    r = post(client, "/predict", pair="en-ko", text=TEXT)
    assert [w["w"] for w in r["words"]] == TEXT.split()
    assert [w["lang"] for w in r["words"]] == ["ko", "ko", "ko", "en", "en", "en", "en", "en", "en", "ko", "ko", "ko"]
    for w in r["words"]:
        assert 0 <= w["p_switch"] <= 1 and len(w["dur_probs"]) == 3
        assert w["switch"] == (w["p_switch"] > r["threshold"]) and TEXT[w["start"]:w["end"]] == w["w"]
    last = r["words"][-1]
    assert r["next_lang"] == (("ko" if last["lang"] == "en" else "en") if last["switch"] else last["lang"])


def test_words_are_exact_substrings_of_the_input(client):
    # curly quotes / dashes / full-width letters are normalized for the model, but w must keep the original text
    text = "그녀가 “괜찮아” — ＡＩ는 it’s fine 라고 했어요"
    for path in ("/predict", "/compare"):
        r = post(client, path, pair="en-ko", text=text)
        words = [w["w"] for w in r["words"]] if path == "/predict" else r["words"]
        assert aligned(text, words) and "“괜찮아”" in words and "it’s" in words


def test_merged_cjk_subword_is_one_word():
    # en-ko has no merged words; check the merging logic on Cantonese through the predictor (no pair restriction there)
    r = state.predictor.predict("我今日好 busy, 因為 I have", "en-yue", "xlmr")
    assert [w["w"] for w in r["words"]] == ["我", "今日", "好", "busy,", "因為", "I", "have"]
    assert all(w["p_switch"] is not None for w in r["words"])


def test_predictions_are_prefix_only(client):
    # appending text must not change any earlier word's prediction: the model never sees the future
    full = post(client, "/predict", pair="en-ko", text=TEXT)["words"]
    for cut in (2, 6, 10):
        part = post(client, "/predict", pair="en-ko", text=" ".join(TEXT.split()[:cut]))["words"]
        assert [w["p_switch"] for w in part] == pytest.approx([w["p_switch"] for w in full[:cut]], abs=1e-4)


def test_empty_text(client):
    r = post(client, "/predict", pair="en-ko", text="   ")
    assert r["words"] == [] and r["next_lang"] is None


def test_compare_format(client):
    r = post(client, "/compare", pair="en-ko", text=TEXT)
    assert r["words"] == TEXT.split() and len(r["langs"]) == len(r["words"])
    assert set(r["models"]) == {"xlmr", "baseline"}        # mbert is not loaded in this test
    assert r["thresholds"] == {"xlmr": 0.5, "baseline": pytest.approx(0.56)}
    assert all(len(v) == len(r["words"]) for v in r["models"].values())


def test_validation_errors(client):
    assert client.post("/predict", json={"pair": "en-xx", "text": "hi"}).status_code == 422
    assert client.post("/predict", json={"pair": "en-ko", "text": "x" * 5000}).status_code == 422
    assert client.post("/predict", json={"pair": "en-ko", "text": "hi", "model": "mbert"}).status_code == 404


def test_replay_is_built_from_row_numbers(client):
    with open(SELECTION, "w") as f:
        json.dump({"en-ko": [5]}, f)
    r = client.get("/replay/en-ko")
    assert r.status_code == 503 and "build_assets.py" in r.json()["detail"]      # no local test rows yet
    rows = [{"row": 5, "pair": "en-ko", "conversation_type": "single_turn", "cs_type": "Intrasentential",
             "turns": ["오늘 회의가 있어서 I need to prepare the slides, 그래서 바빠요"]},
            {"row": 9, "pair": "en-ko", "conversation_type": "multi-turn", "cs_type": "Intersentential",
             "turns": ["안녕", "hi"]}]
    with open(TEST_ROWS, "w") as f:
        f.write("\n".join(json.dumps(r, ensure_ascii=False) for r in rows))
    (s,) = client.get("/replay/en-ko").json()
    assert s["row"] == 5 and s["cs_type"] == "intra" and s["words"][:4] == ["오늘", "회의가", "있어서", "I"]
    assert s["langs"][:4] == ["ko", "ko", "ko", "en"] and s["gold_switch"][2] == 1 and s["gold_switch"][-1] == 0
    assert len(s["p_switch"]) == len(s["words"]) and s["threshold"] == 0.5
    live = post(client, "/predict", pair="en-ko", text=rows[0]["turns"][0])["words"]
    assert s["p_switch"] == pytest.approx([w["p_switch"] for w in live], abs=1e-4)   # the same model as /predict
    h = client.get("/health").json()["replay"]
    assert h == {"pairs": ["en-ko"], "rows": {"en-ko": [5]}, "test_rows": True}
    with open(SELECTION, "w") as f:
        json.dump({"en-ko": [9]}, f)                          # a multi-turn row is rejected with a reason
    r = client.get("/replay/en-ko")
    assert r.status_code == 500 and "single-turn" in r.json()["detail"]
    with open(SELECTION, "w") as f:
        json.dump({}, f)
    assert client.get("/replay/en-ko").status_code == 404
