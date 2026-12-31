import json
from pathlib import Path

from .text import is_closed_gold

YESNO = ["Yes", "No"]


def _splits(name, splits_dir):
    return json.loads(Path(splits_dir, f"{name}.json").read_text())


class VqaRad:
    """VQA-RAD records for split 'dev' (carved from train) or 'test'."""

    def __init__(self, split, data_dir="data", splits_dir="splits"):
        from datasets import load_from_disk
        if split not in ("dev", "test"):
            raise ValueError("split must be 'dev' or 'test'")
        sp = _splits("vqa_rad", splits_dir)
        src = sp["dev_from"] if split == "dev" else sp["test_from"]
        self.ds = load_from_disk(f"{data_dir}/vqa_rad")[src]
        qs, ans = self.ds["question"], self.ds["answer"]
        self.records = []
        for i in sp[split]:
            closed = is_closed_gold(ans[i])
            self.records.append({
                "uid": f"vqa_rad/{split}/{i}", "dataset": "vqa_rad",
                "index": i, "question": qs[i], "gold": ans[i],
                "kind": "closed" if closed else "open",
                "options": list(YESNO) if closed else None})

    def image(self, rec):
        return self.ds[rec["index"]]["image"].convert("RGB")


class Winoground:
    """Winoground yes/no records for split 'dev' or 'test'."""

    def __init__(self, split, data_dir="data", splits_dir="splits"):
        from datasets import load_from_disk
        if split not in ("dev", "test"):
            raise ValueError("split must be 'dev' or 'test'")
        sp = _splits("winoground", splits_dir)
        self.ds = load_from_disk(f"{data_dir}/winoground")[sp["source_split"]]
        ids = self.ds["id"]
        for i in sp[split]:  # example_id must equal the dataset row index
            if ids[i] != i:
                raise ValueError(f"id mismatch at row {i}: {ids[i]}")
        raw = json.loads(
            Path(data_dir, f"winoground_yesno_{split}.json").read_text())
        self.records = []
        for r in raw:
            e, ii, ci = r["example_id"], r["image_index"], r["caption_index"]
            self.records.append({
                "uid": f"winoground/{split}/{e}/{ii}/{ci}",
                "dataset": "winoground", "example_id": e,
                "image_index": ii, "caption_index": ci,
                "question": r["question"], "gold": r["answer"],
                "kind": "closed", "options": list(YESNO)})

    def image(self, rec):
        return self.ds[rec["example_id"]][
            f"image_{rec['image_index']}"].convert("RGB")


def load_split(dataset, split, **kw):
    if dataset == "vqa_rad":
        return VqaRad(split, **kw)
    if dataset == "winoground":
        return Winoground(split, **kw)
    raise ValueError(f"unknown dataset {dataset}")
