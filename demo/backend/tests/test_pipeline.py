"""The demo's preprocessing must reproduce the notebook's outputs (expected values copied from its Sections 3 and 5)."""
import pytest
import torch
from transformers import AutoTokenizer

from cs_demo.models import collate
from cs_demo.pipeline import align_text, process_turns, window

WORD_CASES = [  # notebook Section 3 `show(...)` outputs: y_sw / y_dur per word
    ("我今日好 busy, 因為 I have three meetings 啊", ("en", "yue"),
     [0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 1, -100], [-1, -1, -1, 0, 0, -1, 1, -1, -1, -1, 0, -1]),
    ("In Zukunft wird er die neuesten Technologien nutzen, um more innovative solutions zu finden.", ("en", "de"),
     [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, -100], [-1] * 8 + [1, -1, -1, 0, -1, -1]),
    ("Mañana tengo que ir al office porque tenemos un meeting muy importante.", ("en", "es"),
     [0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0, -100], [-1, -1, -1, -1, 0, 1, -1, -1, 0, 0, -1, -1]),
    ("ホンダは新しいバイクを発売する。It will be interesting!", ("en", "ja"),
     [0] * 14 + [1, 0, 0, 0, -100], [-1] * 14 + [1, -1, -1, -1, -1]),
    ("Mujhe lagta hai कि ये growth उनकी नई strategies की वजह से हुई है। Their focus is paying off.", ("en", "hi"),
     [0, 0, 0, 0, 1, 1, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, -100],
     [-1, -1, -1, -1, 0, 0, -1, 0, 1, -1, -1, -1, -1, 1, -1, -1, -1, -1, -1]),
]


@pytest.fixture(scope="module")
def xlmr():
    return AutoTokenizer.from_pretrained("xlm-roberta-base")


@pytest.fixture(scope="module")
def mbert():
    return AutoTokenizer.from_pretrained("bert-base-multilingual-cased")


@pytest.mark.parametrize("text,pair,y_sw,y_dur", WORD_CASES)
def test_word_labels(text, pair, y_sw, y_dur, xlmr):
    words = process_turns([text], pair, xlmr).words
    assert [w.gold_switch for w in words] == y_sw
    assert [w.gold_dur for w in words] == y_dur


def test_subword_alignment_xlmr(xlmr):
    # notebook Section 5 `show_subwords` (XLM-R): labels sit on the last sub-word of each word
    a = align_text("我今日好 busy, 因為 I have three meetings 啊", ("en", "yue"), xlmr)
    assert xlmr.convert_ids_to_tokens(a["ids"]) == ["▁我", "今日", "好", "▁busy", ",", "▁因為", "▁I", "▁have",
                                                    "▁three", "▁meeting", "s", "▁", "啊"]
    assert a["sw"] == [0, 0, 1, -100, 1, 1, 0, 0, 0, -100, 1, -100, -100]
    assert a["dur"] == [-1, -1, 0, -1, 0, 1, -1, -1, -1, -1, 0, -1, -1]


def test_subword_alignment_ja_both_tokenizers(xlmr, mbert):
    ja = "ホンダは新しいバイクを発売する。It will be interesting!"
    assert align_text(ja, ("en", "ja"), xlmr)["sw"] == [-100, 0, 0, 0, 0, 0, 0, 0, 0, 1, -100, 0, 0, 0, -100, -100]
    assert align_text(ja, ("en", "ja"), mbert)["sw"] == [0] * 11 + [1, -100, 0, 0, 0, -100, -100]


def test_merged_cjk_words_have_no_prediction_point(xlmr):
    words = process_turns(["我今日好 busy"], ("en", "yue"), xlmr).words
    # "今日" is one XLM-R sub-word: only its last character keeps the prediction point
    assert [w.pos is not None for w in words] == [True, False, True, True, True]


def test_last_word_gets_a_prediction_point(xlmr):
    # training masks the last word of a turn; the demo predicts there (that is what the user is waiting for)
    words = process_turns(["I was going to the store"], ("en", "es"), xlmr).words
    assert words[-1].gold_switch == -100 and words[-1].pos is not None


def test_multi_turn_joined_with_sep(xlmr):
    p = process_turns(["Hola amigo", "Hi there"], ("en", "es"), xlmr)
    assert p.ids.count(xlmr.sep_token_id) == 1
    assert [w.turn for w in p.words] == [0, 0, 1, 1]
    assert p.words[1].gold_switch == -100      # last word of turn 0 is masked


def test_window_and_collate_match_notebook(xlmr, mbert):
    ids = list(range(100, 200))
    assert window(ids, 70) == ids[7:71] and window(ids, 3) == ids[:4]
    b = collate([[5, 6], [7]], xlmr, "xlmr")
    assert b["input_ids"].tolist() == [[0, 5, 6], [1, 0, 7]]          # <s>=0, pad=1, left-padded
    assert b["position_ids"].tolist() == [[2, 3, 4], [1, 2, 3]]       # XLM-R: pad id + 1 onwards, padding = pad id
    b = collate([[5, 6], [7]], mbert, "mbert")
    assert b["position_ids"].tolist() == [[0, 1, 2], [0, 0, 1]]       # BERT: 0 from the first real token
    assert torch.equal(b["attention_mask"], torch.tensor([[1, 1, 1], [0, 1, 1]]))
