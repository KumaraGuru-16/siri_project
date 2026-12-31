from common.text import is_closed_gold, normalize_answer


def test_normalize():
    assert normalize_answer("The Left Lung.") == "left lung"
    assert normalize_answer("  Yes! ") == "yes"
    assert normalize_answer("an X-ray") == "x ray"
    assert normalize_answer("5.5 cm") == "5 5 cm"


def test_closed_gold():
    assert is_closed_gold(" Yes ") and is_closed_gold("no")
    assert not is_closed_gold("yes, both")
