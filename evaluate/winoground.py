from collections import defaultdict

# keys are (image_index, caption_index); image_i matches caption_i
KEYS = [(0, 0), (0, 1), (1, 1), (1, 0)]


def _groups(rows):
    g = defaultdict(dict)
    for r in rows:
        g[r["example_id"]][(r["image_index"], r["caption_index"])] = r
    return g


def evaluate(rows):
    """rows: dicts with example_id, image_index, caption_index, gold, pred
    ('yes'/'no', lowercase) and optionally p_yes (P(yes) normalised over
    yes/no). Examples with fewer than 4 questions are excluded from the
    per-example metrics and counted."""
    n = len(rows)
    groups = _groups(rows)
    complete = [g for g in groups.values() if all(k in g for k in KEYS)]
    out = {
        "n_questions": n,
        "binary_acc": (sum(r["pred"] == r["gold"] for r in rows) / n)
        if n else None,
        "n_examples_complete": len(complete),
        "n_examples_incomplete": len(groups) - len(complete),
        "all_four_correct": None,
    }
    if complete:
        out["all_four_correct"] = sum(
            all(g[k]["pred"] == g[k]["gold"] for k in KEYS)
            for g in complete) / len(complete)
        if all("p_yes" in r for r in rows):
            t = i = gr = 0
            for g in complete:
                p = {k: g[k]["p_yes"] for k in KEYS}
                text = p[(0, 0)] > p[(0, 1)] and p[(1, 1)] > p[(1, 0)]
                image = p[(0, 0)] > p[(1, 0)] and p[(1, 1)] > p[(0, 1)]
                t += text
                i += image
                gr += (text and image)
            m = len(complete)
            out.update(text_score=t / m, image_score=i / m,
                       group_score=gr / m)
    return out
