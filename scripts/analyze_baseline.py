import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, ".")
from common.baseline import read_jsonl  # noqa: E402
from evaluate.analysis import bin_accuracy, gap_table  # noqa: E402
from evaluate.stats import acc, cluster_bootstrap_ci  # noqa: E402
from evaluate.vqa_rad import evaluate as rad_eval  # noqa: E402
from evaluate.winoground import evaluate as wino_eval  # noqa: E402


def ci(rows):
    lo, hi = cluster_bootstrap_ci(rows, acc, "cluster")
    return None if lo is None else [round(lo, 4), round(hi, 4)]


ap = argparse.ArgumentParser()
ap.add_argument("--files", nargs="+", required=True)
args = ap.parse_args()

for fp in args.files:
    rows = read_jsonl(fp)
    summary = {"file": str(fp), "n_rows": len(rows)}
    by = defaultdict(list)
    for r in rows:
        by[r["dataset"]].append(r)
    for ds, rs in by.items():
        s = {"n": len(rs)}
        if ds == "winoground":
            ev = [dict(example_id=r["example_id"],
                       image_index=r["image_index"],
                       caption_index=r["caption_index"],
                       gold=r["gold"].lower(), pred=r["pred"].lower(),
                       p_yes=r["p_yes"]) for r in rs]
            s["metrics"] = wino_eval(ev)
            s["binary_acc_ci95_by_example"] = ci(rs)
        else:
            s["metrics"] = rad_eval([{"gold": r["gold"], "pred": r["pred"]}
                                     for r in rs])
            s["overall_ci95_by_image"] = ci(rs)
            s["closed_ci95_by_image"] = ci(
                [r for r in rs if r["kind"] == "closed"])
            s["open_ci95_by_image"] = ci(
                [r for r in rs if r["kind"] == "open"])
        kinds = sorted({r["kind"] for r in rs})
        s["gap_by_kind"] = {k: gap_table([r for r in rs if r["kind"] == k])
                            for k in kinds}
        s["acc_by_top1_conf_bin"] = {
            k: bin_accuracy([r for r in rs if r["kind"] == k]) for k in kinds}
        summary[ds] = s
    print(json.dumps(summary, indent=2))
    Path(fp).with_suffix(".summary.json").write_text(
        json.dumps(summary, indent=2))
