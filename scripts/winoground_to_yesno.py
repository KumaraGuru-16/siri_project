import json
from datasets import load_from_disk

wino = load_from_disk("data/winoground")
with open("splits/winoground.json", "r", encoding="utf-8") as f:
    splits = json.load(f)

source_split = splits["source_split"]
ds = wino[source_split]

PAIRS = [
    (0, 0, "yes"),
    (0, 1, "no"),
    (1, 1, "yes"),
    (1, 0, "no"),
]


def build_records(indices):
    records = []
    for idx in indices:
        ex = ds[idx]
        example_id = int(ex["id"])
        for img_idx, cap_idx, ans in PAIRS:
            caption = ex[f"caption_{cap_idx}"]
            records.append(
                {
                    "example_id": example_id,
                    "image_index": img_idx,
                    "caption_index": cap_idx,
                    "question": f"Does '{caption}' describe the image?",
                    "answer": ans,
                }
            )
    return records


dev_records = build_records(splits["dev"])
test_records = build_records(splits["test"])

with open("data/winoground_yesno_dev.json", "w", encoding="utf-8") as f:
    json.dump(dev_records, f, indent=2)

with open("data/winoground_yesno_test.json", "w", encoding="utf-8") as f:
    json.dump(test_records, f, indent=2)

print(f"winoground_yesno_dev questions: {len(dev_records)} ({len(splits['dev'])} examples)")
print(f"winoground_yesno_test questions: {len(test_records)} ({len(splits['test'])} examples)")
