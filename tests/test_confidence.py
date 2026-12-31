import math

import pytest

from agents.confidence import dedupe, image_id, rank, softmax, top2_gap
from common.config import load_config


def test_softmax_sums_to_one():
    p = softmax([-1.0, -3.0, -2.0])
    assert sum(p) == pytest.approx(1.0)
    assert p[0] > p[2] > p[1]
    assert softmax([-2.0, -2.0]) == [0.5, 0.5]


def test_softmax_is_stable_for_very_negative_values():
    p = softmax([-1000.0, -1001.0])
    assert sum(p) == pytest.approx(1.0)
    assert p[0] == pytest.approx(1 / (1 + math.exp(-1)))


def test_rank_yes_no():
    cands = [{"answer": "No", "loglik": -2.4, "n_tokens": 1},
             {"answer": "Yes", "loglik": -0.1, "n_tokens": 1}]
    r = rank(cands)
    assert [c["answer"] for c in r] == ["Yes", "No"]
    assert sum(c["conf"] for c in r) == pytest.approx(1.0)
    assert r[0]["conf"] == pytest.approx(1 / (1 + math.exp(-2.3)))
    assert top2_gap(r) == pytest.approx(r[0]["conf"] - r[1]["conf"])


def test_rank_keeps_top_k_only():
    cands = [{"answer": a, "loglik": l, "n_tokens": 1}
             for a, l in (("a", -1.0), ("b", -2.0), ("c", -3.0))]
    r = rank(cands, k=2)
    assert [c["answer"] for c in r] == ["a", "b"]
    assert sum(c["conf"] for c in r) == pytest.approx(1.0)


def test_sum_and_mean_can_disagree():
    a = {"answer": "left lung", "loglik": -3.0, "n_tokens": 2}
    b = {"answer": "lung", "loglik": -2.0, "n_tokens": 1}
    assert rank([a, b], mode="sum")[0]["answer"] == "lung"
    assert rank([a, b], mode="mean")[0]["answer"] == "left lung"


def test_dedupe_merges_and_drops_empty():
    cands = [{"answer": "Yes.", "loglik": -1.0, "n_tokens": 1},
             {"answer": "yes", "loglik": -0.5, "n_tokens": 1},
             {"answer": "  ", "loglik": -0.1, "n_tokens": 1},
             {"answer": "No", "loglik": -2.0, "n_tokens": 1}]
    d = dedupe(cands)
    assert len(d) == 2
    assert max(c["loglik"] for c in d if c["answer"].lower().startswith("y")) == -0.5


def test_top2_gap_needs_two():
    assert top2_gap([{"conf": 1.0}]) is None


def test_image_id():
    w = {"dataset": "winoground", "example_id": 7, "image_index": 1,
         "uid": "winoground/dev/7/1/0"}
    assert image_id(w) == "winoground/7/1"
    r = {"dataset": "vqa_rad", "uid": "vqa_rad/dev/394"}
    assert image_id(r) == "vqa_rad/dev/394"


def test_prompt_template_formats():
    t = load_config()["vlm"]["prompt_template"].format(question="is it x?")
    assert "<image>" in t and "is it x?" in t and t.endswith("ASSISTANT:")
