import pytest

from client.core.rules import calculate_score


@pytest.mark.parametrize("gap", [0, 1, 2])
def test_clear_in_window(gap):
    assert calculate_score(4, 2, 6, gap) == (144, 7, 0)


def test_third_miss_expires():
    assert calculate_score(1, 0, 6, 2) == (1, 0, 3)
    assert calculate_score(1, 1, 0, 3) == (11, 1, 0)
