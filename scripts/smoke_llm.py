import argparse
import sys
import time

sys.path.insert(0, ".")
from pydantic import BaseModel, Field, ValidationError  # noqa: E402

from common.config import load_config  # noqa: E402
from common.llm import build_llm  # noqa: E402


class Score(BaseModel):
    # This is a SEEKER (LLM) hypothesis score, which the paper has the LLM
    # produce. It is not a Responder (VLM) confidence.
    score: float = Field(ge=0, le=1)


ap = argparse.ArgumentParser()
ap.add_argument("--model", default=None, help="override seeker.model")
args = ap.parse_args()

cfg = load_config()
llm = build_llm(cfg, model=args.model, cache_subdir="smoke")
print("backend:", llm.backend, "| model:", llm.model)

prompt = "Reply with exactly one word: what colour is a clear daytime sky?"
for i in (1, 2):
    t = time.time()
    r = llm.complete(prompt, max_tokens=16)
    print(f"call {i}: text={r['text']!r} cached={r['cached']} "
          f"seconds={time.time() - t:.2f} usage={r['usage']}")
assert r["cached"], "second call should have been served from the cache"
print("OK: cache works")

jp = ('Return ONLY a JSON object like {"score": 0.7}, where score is a '
      'number between 0 and 1 saying how likely this statement is true in '
      'the real world: "If the sky is cloudy, it will rain."')
t = time.time()
r = llm.complete(jp, max_tokens=64, json_mode=True, tag="json-test")
print(f"json call: seconds={time.time() - t:.2f} raw={r['text']!r}")
try:
    print("JSON parse OK:", Score.model_validate_json(r["text"]))
except (ValidationError, ValueError) as e:
    print("JSON parse FAILED:", repr(e))
