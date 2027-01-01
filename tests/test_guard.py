import pytest

from common.guard import assert_split_allowed


def test_dev_always_allowed():
    assert_split_allowed("dev")


def test_test_locked_by_default():
    with pytest.raises(PermissionError):
        assert_split_allowed("test")


def test_test_needs_frozen_file(tmp_path):
    with pytest.raises(PermissionError):
        assert_split_allowed("test", allow_test=True,
                             frozen_path=tmp_path / "nope.yaml")


def test_test_allowed_with_flag_and_frozen_file(tmp_path):
    f = tmp_path / "frozen.yaml"
    f.write_text("eta: 0.9\n")
    assert_split_allowed("test", allow_test=True, frozen_path=f)


def test_unknown_split():
    with pytest.raises(ValueError):
        assert_split_allowed("train")
