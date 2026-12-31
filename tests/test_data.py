import json
from pathlib import Path

import pytest

from common.data import VqaRad, Winoground

pytestmark = pytest.mark.skipif(
    not Path("data/vqa_rad").exists()
    or not Path("data/winoground_yesno_dev.json").exists(),
    reason="local data not downloaded")


def test_vqa_rad_counts():
    sp = json.loads(Path("splits/vqa_rad.json").read_text())
    dev, test = VqaRad("dev"), VqaRad("test")
    assert len(test.records) == 451
    assert sum(r["kind"] == "closed" for r in test.records) == 251
    assert len(dev.records) == len(sp["dev"]) > 0
    assert sp["version"] == 2 and sp["dev_image_overlap_with_test"] == 0
    uids = [r["uid"] for r in dev.records + test.records]
    assert len(uids) == len(set(uids))


def test_winoground_counts_and_alignment():
    dev, test = Winoground("dev"), Winoground("test")
    assert (len(dev.records), len(test.records)) == (480, 1120)
    assert {r["gold"] for r in dev.records} == {"yes", "no"}
    ids = lambda d: {r["example_id"] for r in d.records}
    assert not (ids(dev) & ids(test))
    assert len(ids(dev)) == 120 and len(ids(test)) == 280
