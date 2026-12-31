import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, ".")
from datasets import load_from_disk  # noqa: E402


def h(img):
    return hashlib.sha256(img.convert("RGB").tobytes()).hexdigest()


sp = json.loads(Path("splits/vqa_rad.json").read_text())
ds = load_from_disk("data/vqa_rad")


def collect(src, idxs):
    d = ds[src]
    qs = d["question"]
    return {i: (h(d[i]["image"]), qs[i].strip().lower()) for i in idxs}


dev = collect(sp["dev_from"], sp["dev"])
test = collect(sp["test_from"], sp["test"])
test_imgs = {v[0] for v in test.values()}
test_pairs = set(test.values())
res = {
    "dev_questions": len(dev),
    "dev_unique_images": len({v[0] for v in dev.values()}),
    "test_questions": len(test),
    "test_unique_images": len(test_imgs),
    "dev_questions_whose_image_is_also_in_test":
        sum(v[0] in test_imgs for v in dev.values()),
    "dev_image_question_pairs_also_in_test":
        sum(v in test_pairs for v in dev.values()),
}
print(json.dumps(res, indent=2))
Path("results/sanity").mkdir(parents=True, exist_ok=True)
Path("results/sanity/vqa_rad_overlap.json").write_text(json.dumps(res, indent=2))
