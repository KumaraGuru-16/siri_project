from common.cache import DiskCache, make_key
from common.config import load_config


def test_key_is_stable_and_order_independent():
    assert make_key(a=1, b="x") == make_key(b="x", a=1)
    assert make_key(a=1) != make_key(a=2)


def test_cache_roundtrip(tmp_path):
    c = DiskCache(tmp_path)
    k = make_key(p="hello")
    assert c.get(k) is None
    c.set(k, "world")
    assert c.get(k) == "world"
    assert (c.hits, c.misses) == (1, 1)


def test_config_values():
    cfg = load_config("configs/base.yaml")
    assert cfg["k_candidates"] == 2
    assert cfg["seeker"]["backend"] == "ollama"
    assert cfg["seeker"]["model"] == "qwen2.5:3b"
    assert cfg["seeker"]["allow_paid_api"] is False


def test_config_override():
    cfg = load_config("configs/base.yaml", {"seeker.model": "x"})
    assert cfg["seeker"]["model"] == "x"
