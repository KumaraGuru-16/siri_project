import string

_ARTICLES = {"a", "an", "the"}
_TABLE = str.maketrans({c: " " for c in string.punctuation})


def normalize_answer(s) -> str:
    """Lowercase, punctuation -> space, drop articles a/an/the, collapse
    spaces."""
    s = str(s).lower().strip().translate(_TABLE)
    return " ".join(t for t in s.split() if t not in _ARTICLES)


def is_closed_gold(answer) -> bool:
    """VQA-RAD closed question = gold answer is exactly yes or no."""
    return str(answer).strip().lower() in ("yes", "no")
