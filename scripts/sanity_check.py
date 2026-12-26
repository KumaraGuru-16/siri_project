import json
import os
import random
from datasets import load_from_disk

SEED = 42
OUT_DIR = "results/sanity"
os.makedirs(OUT_DIR, exist_ok=True)

# 1. Check Winoground ID overlap
with open("splits/winoground.json", "r", encoding="utf-8") as f:
    w_splits = json.load(f)
with open("data/winoground_yesno_dev.json", "r", encoding="utf-8") as f:
    w_dev_yn = json.load(f)
with open("data/winoground_yesno_test.json", "r", encoding="utf-8") as f:
    w_test_yn = json.load(f)

w_overlap_idx = set(w_splits["dev"]) & set(w_splits["test"])
assert len(w_overlap_idx) == 0, f"Winoground split index overlap: {w_overlap_idx}"
w_dev_ids = {r["example_id"] for r in w_dev_yn}
w_test_ids = {r["example_id"] for r in w_test_yn}
w_overlap_id = w_dev_ids & w_test_ids
assert len(w_overlap_id) == 0, f"Winoground example_id overlap: {w_overlap_id}"
print(f"Winoground overlap check PASSED: dev={len(w_dev_ids)}, test={len(w_test_ids)}, overlap=0")

# 2. Check VQA-RAD overlap
with open("splits/vqa_rad.json", "r", encoding="utf-8") as f:
    r_splits = json.load(f)
assert r_splits["dev_from"] != r_splits["test_from"], "VQA-RAD dev and test must come from different official splits"
r_overlap_train = set(r_splits["dev"]) & set(r_splits["train_rest"])
assert len(r_overlap_train) == 0, f"VQA-RAD dev/train_rest overlap: {r_overlap_train}"
print(
    f"VQA-RAD overlap check PASSED: dev_from={r_splits['dev_from']} (n={len(r_splits['dev'])}), "
    f"test_from={r_splits['test_from']} (n={len(r_splits['test'])}), "
    f"dev/train_rest overlap=0"
)

# 3. VQA-RAD closed vs open counts (dev and test separately)
rad = load_from_disk("data/vqa_rad")


def count_closed_open(split_ds, indices):
    closed = 0
    open_q = 0
    for idx in indices:
        ans = split_ds[idx]["answer"].strip().lower()
        if ans in ("yes", "no"):
            closed += 1
        else:
            open_q += 1
    return closed, open_q


dev_closed, dev_open = count_closed_open(rad[r_splits["dev_from"]], r_splits["dev"])
test_closed, test_open = count_closed_open(rad[r_splits["test_from"]], r_splits["test"])
print(f"VQA-RAD dev:  total={len(r_splits['dev'])}, closed={dev_closed}, open={dev_open}")
print(f"VQA-RAD test: total={len(r_splits['test'])}, closed={test_closed}, open={test_open}")

# 4. Save 5 random examples per dataset (from dev split only) into results/sanity/
rng = random.Random(SEED)

# VQA-RAD dev samples
rad_dev_sample = rng.sample(r_splits["dev"], 5)
for i, idx in enumerate(rad_dev_sample):
    ex = rad[r_splits["dev_from"]][idx]
    img_path = os.path.join(OUT_DIR, f"vqa_rad_{i}.png")
    txt_path = os.path.join(OUT_DIR, f"vqa_rad_{i}.txt")
    ex["image"].save(img_path)
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(f"split: {r_splits['dev_from']}\nindex: {idx}\nquestion: {ex['question']}\nanswer: {ex['answer']}\n")

# Winoground dev samples
wino = load_from_disk("data/winoground")
w_ds = wino[w_splits["source_split"]]
w_id_to_idx = {int(w_ds[i]["id"]): i for i in w_splits["dev"]}
w_dev_sample = rng.sample(w_dev_yn, 5)
for i, rec in enumerate(w_dev_sample):
    ds_idx = w_id_to_idx[rec["example_id"]]
    ex = w_ds[ds_idx]
    img = ex[f"image_{rec['image_index']}"]
    img_path = os.path.join(OUT_DIR, f"winoground_{i}.png")
    txt_path = os.path.join(OUT_DIR, f"winoground_{i}.txt")
    img.save(img_path)
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(
            f"example_id: {rec['example_id']}\n"
            f"image_index: {rec['image_index']}\n"
            f"caption_index: {rec['caption_index']}\n"
            f"question: {rec['question']}\n"
            f"answer: {rec['answer']}\n"
        )

print(f"Saved 5 VQA-RAD dev samples and 5 Winoground dev samples to {OUT_DIR}/")
