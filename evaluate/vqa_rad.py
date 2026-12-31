from common.text import is_closed_gold, normalize_answer


def _acc(rows):
    if not rows:
        return None
    return sum(normalize_answer(r["pred"]) == normalize_answer(r["gold"])
               for r in rows) / len(rows)


def evaluate(rows):
    """rows: dicts with gold and pred strings. Closed = gold is yes/no.
    Normalised exact match; closed and open reported separately."""
    closed = [r for r in rows if is_closed_gold(r["gold"])]
    open_ = [r for r in rows if not is_closed_gold(r["gold"])]
    return {"n": len(rows), "n_closed": len(closed), "n_open": len(open_),
            "closed_acc": _acc(closed), "open_acc": _acc(open_),
            "overall_acc": _acc(rows)}
