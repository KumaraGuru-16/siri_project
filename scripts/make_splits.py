import json
import random
from datasets import load_from_disk

SEED = 42

# Winoground: split BY EXAMPLE so all 4 yes/no questions stay together.
wino = load_from_disk("data/winoground")
wsplit = list(wino.keys())[0]
n = len(wino[wsplit])
ids = list(range(n))
random.Random(SEED).shuffle(ids)
n_dev = int(0.3 * n)
w = {
    "dev": sorted(ids[:n_dev]),
    "test": sorted(ids[n_dev:]),
    "source_split": wsplit,
}
assert not set(w["dev"]) & set(w["test"])
with open("splits/winoground.json", "w", encoding="utf-8") as f:
    json.dump(w, f, indent=2)
print("winoground dev/test:", len(w["dev"]), len(w["test"]))

# VQA-RAD: dev is carved from TRAIN; the official test split is untouched.
rad = load_from_disk("data/vqa_rad")
tr = list(range(len(rad["train"])))
random.Random(SEED).shuffle(tr)
n_dev = int(0.15 * len(tr))
r = {
    "dev_from": "train",
    "test_from": "test",
    "dev": sorted(tr[:n_dev]),
    "train_rest": sorted(tr[n_dev:]),
    "test": list(range(len(rad["test"]))),
}
assert not set(r["dev"]) & set(r["train_rest"])
with open("splits/vqa_rad.json", "w", encoding="utf-8") as f:
    json.dump(r, f, indent=2)
print(
    "vqa_rad dev/train_rest/test:",
    len(r["dev"]),
    len(r["train_rest"]),
    len(r["test"]),
)
