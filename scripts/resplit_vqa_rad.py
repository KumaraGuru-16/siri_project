import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, ".")
from datasets import load_from_disk  # noqa: E402

SEED = 42
TARGET_DEV = 268  # same size as the v1 dev split


def h(img):
    return hashlib.sha256(img.convert("RGB").tobytes()).hexdigest()


ds = load_from_disk("data/vqa_rad")
tr, te = ds["train"], ds["test"]
old = json.loads(Path("splits/vqa_rad_v1.json").read_text())

test_hashes = {h(te[i]["image"]) for i in range(len(te))}
groups = defaultdict(list)
for i in range(len(tr)):
    groups[h(tr[i]["image"])].append(i)

eligible = sorted(g for g in groups if g not in test_hashes)
n_elig_q = sum(len(groups[g]) for g in eligible)
print("train images:", len(groups), "| not in test:", len(eligible),
      "| questions on those images:", n_elig_q)

random.Random(SEED).shuffle(eligible)
dev = []
for g in eligible:
    if len(dev) >= TARGET_DEV:
        break
    dev += groups[g]
dev = sorted(dev)
if len(dev) < TARGET_DEV:
    print("WARNING: clean pool smaller than target; dev =", len(dev))

dev_set = set(dev)
train_rest = [i for i in range(len(tr)) if i not in dev_set]
ans = tr["answer"]
closed = sum(a.strip().lower() in ("yes", "no") for a in (ans[i] for i in dev))
dev_hashes = {h(tr[i]["image"]) for i in dev}
overlap = len(dev_hashes & test_hashes)
assert overlap == 0
assert old["test"] == list(range(len(te)))

new = {"version": 2, "dev_from": "train", "test_from": "test",
       "dev": dev, "train_rest": train_rest, "test": old["test"],
       "dev_group_aware": True, "dev_image_overlap_with_test": overlap,
       "replaces": "v1 random split: 157 of 268 dev questions shared an "
                   "image with test"}
Path("splits/vqa_rad.json").write_text(json.dumps(new))
print(json.dumps({"dev_questions": len(dev), "dev_unique_images":
                  len(dev_hashes), "dev_closed": closed,
                  "dev_open": len(dev) - closed,
                  "dev_image_overlap_with_test": overlap,
                  "train_rest": len(train_rest)}, indent=2))
