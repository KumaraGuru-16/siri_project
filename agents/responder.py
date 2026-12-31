import torch
from transformers import (AutoProcessor, BitsAndBytesConfig,
                          LlavaForConditionalGeneration)

from common.cache import DiskCache, make_key

from .confidence import dedupe, image_id, rank


class Responder:
    """VLM agent. Confidence comes from the model's own log-likelihoods:
    closed questions score each option; open questions use beam search for
    candidate texts and then rescore each candidate the same way."""

    def __init__(self, cfg):
        assert torch.cuda.is_available(), "Responder needs a GPU (Colab)."
        v = cfg["vlm"]
        self.v, self.k = v, cfg["k_candidates"]
        self.model_id = v["model_id"]
        self.q4 = bool(v.get("load_in_4bit", True))
        kw = dict(device_map="auto", torch_dtype=torch.float16)
        if self.q4:
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4")
        self.model = LlavaForConditionalGeneration.from_pretrained(
            self.model_id, **kw).eval()
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.cache = DiskCache(f"{cfg['paths']['cache_dir']}/vlm")

    def _inputs(self, image, text):
        return self.processor(images=image, text=text,
                              return_tensors="pt").to(
            self.model.device, torch.float16)

    @torch.no_grad()
    def _loglik(self, image, prompt, option):
        """Sum of token log-probs of `option` after `prompt` (teacher
        forcing, no end-of-sequence term). Returns (loglik, n_tokens)."""
        p_ids = self._inputs(image, prompt)["input_ids"][0]
        inputs = self._inputs(image, prompt + " " + option)
        ids = inputs["input_ids"][0]
        n = p_ids.shape[0]
        if ids.shape[0] <= n or not torch.equal(ids[:n], p_ids):
            raise RuntimeError(f"tokenisation boundary mismatch: {option!r}")
        logits = self.model(**inputs).logits[0].float()
        logp = torch.log_softmax(logits[n - 1:-1], dim=-1)
        tgt = ids[n:]
        ll = logp.gather(1, tgt.unsqueeze(1)).sum().item()
        return ll, int(tgt.shape[0])

    @torch.no_grad()
    def _beam_texts(self, image, prompt):
        o = self.v["open"]
        inputs = self._inputs(image, prompt)
        out = self.model.generate(
            **inputs, num_beams=o["num_beams"],
            num_return_sequences=o["n_return"],
            max_new_tokens=o["max_new_tokens"], do_sample=False,
            early_stopping=True)
        new = out[:, inputs["input_ids"].shape[1]:]
        return [self.processor.decode(s, skip_special_tokens=True).strip()
                for s in new]

    def candidates(self, rec, image):
        prompt = self.v["prompt_template"].format(question=rec["question"])
        is_open = not rec["options"]
        key = make_key(task="cands", model=self.model_id, q4=self.q4,
                       prompt=prompt, image=image_id(rec),
                       options=rec["options"], k=self.k,
                       open=self.v["open"] if is_open else None)
        hit = self.cache.get(key)
        if hit is not None:
            res = dict(hit)
            res["uid"] = rec["uid"]
            return res
        if not is_open:
            raw = []
            for opt in rec["options"]:
                ll, n = self._loglik(image, prompt, opt)
                raw.append({"answer": opt, "loglik": ll, "n_tokens": n})
            mode = "sum"
        else:
            texts = dedupe([{"answer": t, "loglik": 0.0, "n_tokens": 1}
                            for t in self._beam_texts(image, prompt)])
            raw = []
            for c in texts:
                ll, n = self._loglik(image, prompt, c["answer"])
                raw.append({"answer": c["answer"], "loglik": ll,
                            "n_tokens": n})
            mode = self.v["open"]["rank_mode"]
        ranked = rank(dedupe(raw), k=self.k, mode=mode)
        if not ranked:
            raise RuntimeError(f"no candidates for {rec['uid']}")
        res = {"kind": rec["kind"], "candidates": ranked,
               "pred": ranked[0]["answer"]}
        self.cache.set(key, res)
        res = dict(res)
        res["uid"] = rec["uid"]
        return res

    @torch.no_grad()
    def caption(self, rec, image):
        prompt = self.v["caption_prompt"]
        n_new = self.v["caption_max_new_tokens"]
        key = make_key(task="caption", model=self.model_id, q4=self.q4,
                       prompt=prompt, image=image_id(rec), n=n_new)
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        inputs = self._inputs(image, prompt)
        out = self.model.generate(**inputs, max_new_tokens=n_new,
                                  do_sample=False)
        text = self.processor.decode(
            out[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True).strip()
        self.cache.set(key, text)
        return text
