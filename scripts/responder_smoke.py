import json
import sys
import time
from pathlib import Path

sys.path.insert(0, ".")
from agents.responder import Responder  # noqa: E402
from common.config import load_config  # noqa: E402
from common.data import VqaRad, Winoground  # noqa: E402

cfg = load_config()
rad, wino = VqaRad("dev"), Winoground("dev")  # DEV ONLY
closed = [r for r in rad.records if r["kind"] == "closed"][:3]
opened = [r for r in rad.records if r["kind"] == "open"][:3]
jobs = [(rad, r) for r in closed + opened] + [(wino, r)
                                              for r in wino.records[:4]]
resp = Responder(cfg)
out = []
for ds, rec in jobs:
    img = ds.image(rec)
    t = time.time()
    c = resp.candidates(rec, img)
    dt = time.time() - t
    cap = resp.caption(rec, img)
    s = sum(x["conf"] for x in c["candidates"])
    assert abs(s - 1.0) < 1e-6, f"confidences do not sum to 1: {s}"
    print(f"\n{rec['uid']} [{rec['kind']}] gold={rec['gold']!r}")
    print("  Q:", rec["question"])
    for x in c["candidates"]:
        print(f"   {x['answer']!r}: conf={x['conf']:.4f} "
              f"loglik={x['loglik']:.3f} n_tokens={x['n_tokens']}")
    print(f"  pred={c['pred']!r} seconds={dt:.2f}")
    print("  caption:", cap)
    out.append({"rec": rec, "cands": c, "caption": cap})

t = time.time()
resp.candidates(jobs[0][1], jobs[0][0].image(jobs[0][1]))
print(f"\ncache re-call seconds={time.time() - t:.3f}")
Path("results/phase3").mkdir(parents=True, exist_ok=True)
Path("results/phase3/responder_smoke.json").write_text(
    json.dumps(out, indent=1))
print("OK")
