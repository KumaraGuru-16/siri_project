import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, ".")
from common.baseline import make_row, read_jsonl  # noqa: E402
from common.config import load_config  # noqa: E402
from common.data import load_split  # noqa: E402
from common.guard import assert_split_allowed  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True, choices=["vqa_rad", "winoground"])
ap.add_argument("--split", default="dev")
ap.add_argument("--rank_mode", default="sum", choices=["sum", "mean"])
ap.add_argument("--out_dir", default="results/baseline")
ap.add_argument("--cache_dir", default=None)
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--allow_test", action="store_true", help="Phase 5 only")
args = ap.parse_args()

assert_split_allowed(args.split, allow_test=args.allow_test)  # FIRST

cfg = load_config(overrides={"vlm.open.rank_mode": args.rank_mode})
if args.cache_dir:
    cfg["paths"]["cache_dir"] = args.cache_dir

data = load_split(args.dataset, args.split)
recs = data.records[: args.limit] if args.limit else data.records

out = Path(args.out_dir)
out.mkdir(parents=True, exist_ok=True)
path = out / f"{args.dataset}_{args.split}_{args.rank_mode}.jsonl"
done = set()
if path.exists():
    done = {r["uid"] for r in read_jsonl(path)}
    if not path.read_text(encoding="utf-8").endswith("\n"):
        with path.open("a", encoding="utf-8") as f:  # repair a cut-off line
            f.write("\n")
todo = [r for r in recs if r["uid"] not in done]
print(f"{len(recs)} records, {len(done)} already done, "
      f"{len(todo)} to run -> {path}")
if not todo:
    print("nothing to do")
    sys.exit(0)

from agents.responder import Responder  # noqa: E402  (needs GPU)

resp = Responder(cfg)
t0 = time.time()
with path.open("a", encoding="utf-8") as f:
    for n, rec in enumerate(todo, 1):
        img = data.image(rec)
        t = time.time()
        res = resp.candidates(rec, img)
        dt = time.time() - t
        cluster = (f"w{rec['example_id']}" if rec["dataset"] == "winoground"
                   else hashlib.sha256(img.tobytes()).hexdigest()[:16])
        row = make_row(rec, res, cluster, dt, args.rank_mode)
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        if n % 25 == 0 or n == len(todo):
            print(f"{n}/{len(todo)} elapsed {time.time() - t0:.0f}s")
print("done")
