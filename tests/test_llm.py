import pytest

from common.config import load_config
from common.llm import LLMClient, build_llm


def test_openai_blocked_by_default(tmp_path):
    with pytest.raises(PermissionError):
        LLMClient("openai", "x", cache_dir=tmp_path)


def test_build_llm_from_config(tmp_path):
    cfg = load_config("configs/base.yaml", {"paths.cache_dir": str(tmp_path)})
    llm = build_llm(cfg)
    assert llm.backend == "ollama" and llm.model == "qwen2.5:3b"
    assert llm.temperature == 0 and llm.seed == 42
    assert llm.ollama_opts["num_ctx"] == 2048


def test_complete_uses_cache(tmp_path, monkeypatch):
    llm = LLMClient("ollama", "m", cache_dir=tmp_path)
    calls = []

    def fake(prompt, system, max_tokens, json_mode):
        calls.append(prompt)
        return "hi", {}

    monkeypatch.setattr(llm, "_call", fake)
    a = llm.complete("p")
    b = llm.complete("p")
    assert a["cached"] is False and b["cached"] is True
    assert len(calls) == 1


def test_json_mode_is_part_of_cache_key(tmp_path, monkeypatch):
    llm = LLMClient("ollama", "m", cache_dir=tmp_path)
    monkeypatch.setattr(llm, "_call", lambda p, s, m, j: ("x", {}))
    llm.complete("p", json_mode=False)
    assert llm.complete("p", json_mode=True)["cached"] is False
