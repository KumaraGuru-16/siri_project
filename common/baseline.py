import json

from .text import normalize_answer


def make_row(rec, res, cluster, seconds, rank_mode):
    cands = res["candidates"]
    top1 = cands[0]
    gap = (top1["conf"] - cands[1]["conf"]) if len(cands) > 1 else None
    row = {
        "uid": rec["uid"], "dataset": rec["dataset"], "kind": rec["kind"],
        "gold": rec["gold"], "pred": res["pred"], "cluster": cluster,
        "correct": normalize_answer(res["pred"]) == normalize_answer(rec["gold"]),
        "conf_top1": top1["conf"], "gap": gap, "rank_mode": rank_mode,
        "seconds": round(seconds, 3),
        "candidates": [{k: c[k] for k in ("answer", "conf", "conf_sum",
                                           "conf_mean", "loglik", "n_tokens")}
                       for c in cands],
    }
    if rec["dataset"] == "winoground":
        row.update(example_id=rec["example_id"],
                   image_index=rec["image_index"],
                   caption_index=rec["caption_index"])
        py = [c["conf"] for c in cands
              if normalize_answer(c["answer"]) == "yes"]
        row["p_yes"] = py[0] if py else 0.0
    return row


def read_jsonl(path):
    """Read a jsonl file, skipping blank or malformed lines (for example a
    line cut off by a disconnect)."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows
