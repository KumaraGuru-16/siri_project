import random


def acc(rows):
    return sum(bool(r["correct"]) for r in rows) / len(rows) if rows else None


def cluster_bootstrap_ci(rows, metric_fn, cluster_key, n_boot=1000,
                         seed=42, alpha=0.05):
    """Percentile CI obtained by resampling whole clusters (images or
    examples), because questions about one image are not independent."""
    if not rows:
        return (None, None)
    clusters = {}
    for r in rows:
        clusters.setdefault(r[cluster_key], []).append(r)
    keys = list(clusters)
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        sample = []
        for _ in keys:
            sample += clusters[rng.choice(keys)]
        v = metric_fn(sample)
        if v is not None:
            vals.append(v)
    if not vals:
        return (None, None)
    vals.sort()
    lo = vals[int(alpha / 2 * len(vals))]
    hi = vals[max(int((1 - alpha / 2) * len(vals)) - 1, 0)]
    return (lo, hi)
