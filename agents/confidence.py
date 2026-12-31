import math

from common.text import normalize_answer


def softmax(xs):
    m = max(xs)
    es = [math.exp(x - m) for x in xs]
    s = sum(es)
    return [e / s for e in es]


def image_id(rec):
    """Stable id of the image a record refers to (used as a cache key)."""
    if rec["dataset"] == "winoground":
        return f"winoground/{rec['example_id']}/{rec['image_index']}"
    return rec["uid"]


def dedupe(cands):
    """cands: dicts with answer, loglik, n_tokens. Keep the best loglik per
    normalised answer; drop empty answers."""
    best = {}
    for c in cands:
        key = normalize_answer(c["answer"])
        if not key:
            continue
        if key not in best or c["loglik"] > best[key]["loglik"]:
            best[key] = c
    return list(best.values())


def _score(c, mode):
    if mode == "sum":
        return c["loglik"]
    return c["loglik"] / max(c["n_tokens"], 1)


def rank(cands, k=2, mode="sum"):
    """Rank candidates by sum (or per-token mean) log-likelihood, keep the
    top k, and attach confidences = softmax over the kept candidates. Both
    versions are stored (conf_sum, conf_mean); conf follows mode."""
    ordered = sorted(cands, key=lambda c: _score(c, mode), reverse=True)[:k]
    if not ordered:
        return []
    cs = softmax([_score(c, "sum") for c in ordered])
    cm = softmax([_score(c, "mean") for c in ordered])
    out = []
    for c, a, b in zip(ordered, cs, cm):
        d = dict(c)
        d["conf_sum"], d["conf_mean"] = a, b
        d["conf"] = a if mode == "sum" else b
        out.append(d)
    return out


def top2_gap(ranked):
    if len(ranked) < 2:
        return None
    return ranked[0]["conf"] - ranked[1]["conf"]
