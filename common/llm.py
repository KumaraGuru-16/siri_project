import os

from tenacity import retry, stop_after_attempt, wait_exponential

from .cache import DiskCache, make_key


def _get(o, k, default=None):
    try:
        v = o[k]
        return default if v is None else v
    except Exception:
        return getattr(o, k, default)


class LLMClient:
    """Text LLM used by the Seeker. Backends: 'ollama' (local) or 'openai'.
    Every call goes through the disk cache. Paid use must be enabled
    explicitly with allow_paid_api=True."""

    def __init__(self, backend, model, temperature=0.0, seed=42,
                 cache_dir="results/cache/llm", allow_paid_api=False,
                 ollama_opts=None):
        if backend not in ("ollama", "openai"):
            raise ValueError("backend must be 'ollama' or 'openai'")
        if backend == "openai" and not allow_paid_api:
            raise PermissionError(
                "OpenAI is paid. Set allow_paid_api=True only after approval.")
        self.backend, self.model = backend, model
        self.temperature, self.seed = temperature, seed
        self.ollama_opts = ollama_opts or {}
        self.cache = DiskCache(cache_dir)
        self._openai = None
        self._ollama = None

    def complete(self, prompt, system=None, max_tokens=512, tag="",
                 json_mode=False):
        key = make_key(backend=self.backend, model=self.model,
                       temperature=self.temperature, seed=self.seed,
                       system=system, prompt=prompt, max_tokens=max_tokens,
                       tag=tag, json_mode=json_mode,
                       num_ctx=self.ollama_opts.get("num_ctx"))
        hit = self.cache.get(key)
        if hit is not None:
            return {"text": hit, "cached": True, "usage": {}}
        text, usage = self._call(prompt, system, max_tokens, json_mode)
        self.cache.set(key, text, meta={"model": self.model, "usage": usage})
        return {"text": text, "cached": False, "usage": usage}

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8),
           reraise=True)
    def _call(self, prompt, system, max_tokens, json_mode=False):
        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": prompt})
        if self.backend == "ollama":
            if self._ollama is None:
                import ollama
                self._ollama = ollama.Client(
                    host=self.ollama_opts.get("host", "http://localhost:11434"))
            options = {"temperature": self.temperature, "seed": self.seed,
                       "num_predict": max_tokens}
            if self.ollama_opts.get("num_ctx"):
                options["num_ctx"] = self.ollama_opts["num_ctx"]
            kwargs = {}
            if json_mode:
                kwargs["format"] = "json"
            if self.ollama_opts.get("keep_alive"):
                kwargs["keep_alive"] = self.ollama_opts["keep_alive"]
            r = self._ollama.chat(model=self.model, messages=msgs,
                                  options=options, **kwargs)
            text = _get(_get(r, "message"), "content", "")
            usage = {"prompt_tokens": _get(r, "prompt_eval_count"),
                     "completion_tokens": _get(r, "eval_count")}
            return text, usage
        if self._openai is None:
            from openai import OpenAI
            self._openai = OpenAI()  # reads OPENAI_API_KEY from environment
        extra = {"response_format": {"type": "json_object"}} if json_mode else {}
        r = self._openai.chat.completions.create(
            model=self.model, messages=msgs, temperature=self.temperature,
            seed=self.seed, max_tokens=max_tokens, **extra)
        usage = {"prompt_tokens": r.usage.prompt_tokens,
                 "completion_tokens": r.usage.completion_tokens}
        return r.choices[0].message.content, usage


def build_llm(cfg, model=None, cache_subdir="llm"):
    s = cfg["seeker"]
    return LLMClient(
        backend=s["backend"], model=model or s["model"],
        temperature=s.get("temperature", 0.0), seed=cfg.get("seed", 42),
        cache_dir=f"{cfg['paths']['cache_dir']}/{cache_subdir}",
        allow_paid_api=s.get("allow_paid_api", False),
        ollama_opts=s.get("ollama", {}))
