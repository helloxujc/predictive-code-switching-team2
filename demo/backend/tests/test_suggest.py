"""Next-word suggestion ranking (no model needed): P(language from the switch model) × P(word | language from the LM)."""
import pytest

from cs_demo.suggest import combine, is_word_start, p_other

CANDS = [("그리고", "ko", 0.20), ("특히", "ko", 0.10), ("and", "en", 0.004), ("especially", "en", 0.001)]


def test_threshold_maps_to_one_half():
    assert p_other(0.93, 0.93) == pytest.approx(0.5)
    assert p_other(0.0, 0.93) == 0 and p_other(1.0, 0.93) == pytest.approx(1)
    assert p_other(0.84, 0.93) < 0.5 < p_other(0.95, 0.93)       # follows the model's switch decision
    assert p_other(0.9986, 0.93) == pytest.approx(0.99, abs=0.001)


def test_predicted_switch_puts_the_other_language_first():
    # context is Korean, the LM prefers Korean words, but the switch model predicts English next
    out = combine(CANDS, cur_lang="ko", q_other=0.99, k=4)
    assert [c["w"] for c in out] == ["and", "especially", "그리고", "특히"]
    assert out[0]["score"] == pytest.approx(0.99 * 0.004 / 0.005, abs=1e-4)   # renormalized within English


def test_no_switch_keeps_the_current_language_in_lm_order():
    out = combine(CANDS, cur_lang="ko", q_other=0.01, k=3)
    assert [c["w"] for c in out] == ["그리고", "특히", "and"]


def test_word_start_filter():
    assert is_word_start("▁meeting") and is_word_start("▁그래서") and is_word_start("▁I")
    assert not is_word_start("ing")          # continuation piece
    assert not is_word_start("▁,") and not is_word_start("▁x") and not is_word_start("▁123")
