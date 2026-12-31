import pytest

from evaluate.vqa_rad import evaluate as rad_eval
from evaluate.winoground import evaluate as wino_eval

GOLD = {(0, 0): "yes", (0, 1): "no", (1, 1): "yes", (1, 0): "no"}


def ex(eid, p00, p01, p11, p10):
    p = {(0, 0): p00, (0, 1): p01, (1, 1): p11, (1, 0): p10}
    return [dict(example_id=eid, image_index=k[0], caption_index=k[1],
                 gold=GOLD[k], pred="yes" if p[k] > 0.5 else "no",
                 p_yes=p[k]) for k in GOLD]


def test_perfect_example():
    r = wino_eval(ex(1, .9, .1, .8, .2))
    assert r["binary_acc"] == 1.0 and r["all_four_correct"] == 1.0
    assert (r["text_score"], r["image_score"], r["group_score"]) == (1, 1, 1)


def test_text_fails_only():
    r = wino_eval(ex(2, .6, .7, .9, .1))
    assert r["binary_acc"] == pytest.approx(0.75)
    assert (r["text_score"], r["image_score"], r["group_score"]) == (0, 1, 0)
    assert r["all_four_correct"] == 0


def test_image_fails_only():
    r = wino_eval(ex(3, .5, .1, .9, .6))
    assert r["binary_acc"] == pytest.approx(0.5)
    assert (r["text_score"], r["image_score"], r["group_score"]) == (1, 0, 0)


def test_tie_counts_as_failure():
    r = wino_eval(ex(4, .5, .5, .9, .1))
    assert r["text_score"] == 0


def test_two_examples_combined():
    r = wino_eval(ex(1, .9, .1, .8, .2) + ex(2, .6, .7, .9, .1))
    assert r["binary_acc"] == pytest.approx(7 / 8)
    assert r["text_score"] == pytest.approx(0.5)
    assert r["image_score"] == pytest.approx(1.0)
    assert r["group_score"] == pytest.approx(0.5)
    assert r["all_four_correct"] == pytest.approx(0.5)


def test_incomplete_example_is_excluded():
    r = wino_eval(ex(5, .9, .1, .8, .2)[:3])
    assert r["n_examples_complete"] == 0 and r["n_examples_incomplete"] == 1
    assert r["all_four_correct"] is None and "text_score" not in r
    assert r["binary_acc"] == 1.0


def test_vqa_rad_eval():
    rows = [
        {"gold": "yes", "pred": "Yes."},
        {"gold": "no", "pred": "yes"},
        {"gold": "left lung", "pred": "The left lung."},
        {"gold": "pa", "pred": "ap"},
        {"gold": "ct", "pred": "CT"},
    ]
    r = rad_eval(rows)
    assert (r["n"], r["n_closed"], r["n_open"]) == (5, 2, 3)
    assert r["closed_acc"] == pytest.approx(0.5)
    assert r["open_acc"] == pytest.approx(2 / 3)
    assert r["overall_acc"] == pytest.approx(3 / 5)


def test_vqa_rad_no_open_questions():
    r = rad_eval([{"gold": "yes", "pred": "yes"}])
    assert r["open_acc"] is None and r["closed_acc"] == 1.0
