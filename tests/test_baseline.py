import pytest

from common.baseline import make_row, read_jsonl
from evaluate.analysis import bin_accuracy, gap_table
from evaluate.stats import acc, cluster_bootstrap_ci


def res(a1, c1, a2, c2):
    mk = lambda a, c: {"answer": a, "conf": c, "conf_sum": c,
                       "conf_mean": c, "loglik": -0.1, "n_tokens": 1}
    return {"candidates": [mk(a1, c1), mk(a2, c2)], "pred": a1}


def test_make_row_closed_correct():
    rec = {"uid": "u", "dataset": "vqa_rad", "kind": "closed", "gold": "yes"}
    r = make_row(rec, res("Yes", 0.9, "No", 0.1), "img1", 0.5, "sum")
    assert r["correct"] is True
    assert r["gap"] == pytest.approx(0.8)
    assert r["conf_top1"] == 0.9 and r["cluster"] == "img1"
    assert "p_yes" not in r


def test_make_row_winoground_p_yes_when_top1_is_no():
    rec = {"uid": "u", "dataset": "winoground", "kind": "closed",
           "gold": "no", "example_id": 3, "image_index": 0,
           "caption_index": 1}
    r = make_row(rec, res("No", 0.8, "Yes", 0.2), "w3", 0.5, "sum")
    assert r["correct"] is True
    assert r["p_yes"] == pytest.approx(0.2)
    assert r["example_id"] == 3


def test_make_row_open_normalised_match():
    rec = {"uid": "u", "dataset": "vqa_rad", "kind": "open",
           "gold": "left lung"}
    r = make_row(rec, res("The left lung.", 0.6, "lung", 0.4), "i", 0.1, "sum")
    assert r["correct"] is True


def test_read_jsonl_skips_bad_lines(tmp_path):
    p = tmp_path / "a.jsonl"
    p.write_text('{"a": 1}\n\n{"b": 2\n{"c": 3}\n', encoding="utf-8")
    assert read_jsonl(p) == [{"a": 1}, {"c": 3}]


def test_ci_all_correct():
    rows = [{"c": i % 5, "correct": True} for i in range(50)]
    assert cluster_bootstrap_ci(rows, acc, "c", n_boot=200) == (1.0, 1.0)


def test_ci_contains_mean_and_is_reproducible():
    rows = [{"c": c, "correct": c % 2 == 0} for c in range(20)
            for _ in range(5)]
    a = cluster_bootstrap_ci(rows, acc, "c", n_boot=500)
    b = cluster_bootstrap_ci(rows, acc, "c", n_boot=500)
    assert a == b and a[0] < 0.5 < a[1]


def test_ci_empty():
    assert cluster_bootstrap_ci([], acc, "c") == (None, None)


def test_gap_table_and_bins():
    rows = [{"correct": True, "conf_top1": 0.95, "gap": 0.9},
            {"correct": True, "conf_top1": 0.85, "gap": 0.7},
            {"correct": False, "conf_top1": 0.55, "gap": 0.1}]
    g = gap_table(rows)
    assert g["correct"]["n"] == 2 and g["wrong"]["n"] == 1
    assert g["correct"]["mean_gap"] == pytest.approx(0.8)
    assert g["wrong"]["mean_top1"] == pytest.approx(0.55)
    b = {x["bin"]: x for x in bin_accuracy(rows)}
    assert b["0.50-0.60"]["n"] == 1 and b["0.50-0.60"]["acc"] == 0.0
    assert b["0.90-0.99"]["n"] == 1 and b["0.90-0.99"]["acc"] == 1.0
    assert b["0.60-0.70"]["acc"] is None
