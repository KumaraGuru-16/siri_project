from pathlib import Path

import pytest

from common.data import VqaRad, Winoground

pytestmark = pytest.mark.skipif(
    not Path("data/vqa_rad").exists()
    or not Path("data/winoground_yesno_dev.json").exists(),
    reason="local data not downloaded")


def test_vqa_rad_counts():
    dev, test = VqaRad("dev"), VqaRad("test")
    assert (len(dev.records), len(test.records)) == (268, 451)
    n_closed = lambda d: sum(r["kind"] == "closed" for r in d.records)
    assert (n_closed(dev), n_closed(test)) == (153, 251)
    uids = [r["uid"] for r in dev.records + test.records]
    assert len(uids) == len(set(uids))


def test_winoground_counts_and_alignment():
    dev, test = Winoground("dev"), Winoground("test")
    assert (len(dev.records), len(test.records)) == (480, 1120)
    assert {r["gold"] for r in dev.records} == {"yes", "no"}
    ids = lambda d: {r["example_id"] for r in d.records}
    assert not (ids(dev) & ids(test))
    assert len(ids(dev)) == 120 and len(ids(test)) == 280
