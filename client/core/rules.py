"""One placement consumes one move, even across a bank boundary."""

STREAK_CLEAR_WINDOW = 3

def advance_streak(
    streak: int,
    moves_since_clear: int,
    lines_cleared: int,
) -> tuple[int, int]:
    """
    Advance streak state using a 3-move streak window.
    A line clear continues the streak only if the previous clear was <=3 moves ago.
    """
    if lines_cleared > 0:
        if streak > 0 and moves_since_clear < STREAK_CLEAR_WINDOW:
            return streak + 1, 0
        return 1, 0

    next_gap = min(STREAK_CLEAR_WINDOW, max(0, moves_since_clear) + 1)
    if streak > 0 and next_gap < STREAK_CLEAR_WINDOW:
        return streak, next_gap
    return 0, next_gap


def calculate_score(cells_placed: int, lines_cleared: int, streak: int,
                    moves_since_clear: int) -> tuple[int, int, int]:
    streak, gap = advance_streak(streak, moves_since_clear, lines_cleared)
    return cells_placed + 10 * lines_cleared * streak, streak, gap
