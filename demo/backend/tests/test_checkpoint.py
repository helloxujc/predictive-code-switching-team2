"""Loading a checkpoint in notebook Section 9's ko_train format (writes a ~1.1 GB file to a temp folder)."""
import tempfile
from pathlib import Path

import pytest
import torch

from cs_demo.models import load_model
from cs_demo.predictor import Predictor

TEXT = "오늘 회의가 있어서 I need to prepare the slides, 그래서 너무 바빠요"


@pytest.fixture(scope="module")
def saved():
    src = load_model("xlmr", ckpt_dir=tempfile.mkdtemp(), allow_untrained=True, device="cpu")
    d = Path(tempfile.mkdtemp())
    cfg = dict(model="xlmr", punct="keep", window=64, pairs=["en-ko"], conv=None, context="dialogue", lr=2e-5)
    # exactly what ko_train's save() writes
    torch.save({"model": "xlmr", "state_dict": src.net.state_dict(), "threshold": 0.93, "step": 17000,
                "val": {"step": 17000, "F1": 0.875, "threshold": 0.93}, "config": cfg}, d / "xlmr_best.pt")
    yield src, d
    (d / "xlmr_best.pt").unlink()


def test_ko_train_checkpoint(saved):
    src, d = saved
    m = load_model("xlmr", ckpt_dir=d, device="cpu")
    assert not m.untrained and m.threshold == 0.93 and m.info.pairs == ["en-ko"] and m.info.step == 17000
    assert m.info.window == 64 and m.info.val["F1"] == 0.875 and m.fingerprint
    a = Predictor({"xlmr": src}, None).run([TEXT], "en-ko", ["xlmr"])
    b = Predictor({"xlmr": m}, None).run([TEXT], "en-ko", ["xlmr"])
    assert [g["preds"]["xlmr"]["p_switch"] for g in a] == pytest.approx([g["preds"]["xlmr"]["p_switch"] for g in b],
                                                                        abs=1e-5)
    p = Predictor({"xlmr": m}, None)
    assert p.pairs == ["en-ko"] and p.threshold("xlmr") == 0.93
    words = p.predict(TEXT, "en-ko", "xlmr")["words"]
    assert all(w["switch"] == (w["p_switch"] > 0.93) for w in words)
