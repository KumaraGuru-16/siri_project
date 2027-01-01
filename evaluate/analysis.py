BINS = [(0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 0.99),
        (0.99, 1.0001)]


def _mean(xs):
    return sum(xs) / len(xs) if xs else None


def gap_table(rows):
    """Mean top-1 confidence and mean top1-top2 gap for correct vs wrong
    answers (the idea of the paper's Table II, on our own model). With K=2
    the gap equals 2*top1-1, so the two carry the same information."""
    out = {}
    for name, flag in (("correct", True), ("wrong", False)):
        sub = [r for r in rows
               if bool(r["correct"]) == flag and r.get("gap") is not None]
        out[name] = {"n": len(sub),
                     "mean_top1": _mean([r["conf_top1"] for r in sub]),
                     "mean_gap": _mean([r["gap"] for r in sub])}
    return out


def bin_accuracy(rows):
    """Accuracy by top-1 confidence bin (dev only; informs the eta grid)."""
    out = []
    for lo, hi in BINS:
        sub = [r for r in rows if lo <= r["conf_top1"] < hi]
        out.append({"bin": f"{lo:.2f}-{min(hi, 1.0):.2f}", "n": len(sub),
                    "acc": _mean([float(bool(r["correct"])) for r in sub])})
    return out
