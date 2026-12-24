from unittest.mock import Mock

import numpy as np
import pytest

from client.core.types import GameState, Placement, PlanStatus, RoundInput
from client.planner.service import PlanningService, RoundController

DOT = np.pad([[1]], 2)
SQUARE = np.pad(np.ones((2, 2)), ((0, 3), (0, 3)))


def test_cross_bank_streak_and_undo():
    grid = np.zeros((8, 8))
    grid[:2, :7] = 1
    state = GameState(grid)
    grid.fill(0)
    solver = Mock()
    solver.solve.side_effect = [
        (Placement(2, 4, 5), Placement(1, 0, 7), Placement(0, 5, 6)),
        (Placement(0, 3, 0), Placement(2, 1, 7), Placement(1, 4, 7)),
    ]
    planner = PlanningService(solver)
    first = planner.plan(RoundInput(state, (DOT,) * 3))
    assert first.status == PlanStatus.COMPLETE
    assert (first.final_state.streak, first.final_state.moves_since_clear) == (1, 1)
    second = planner.plan(RoundInput(first.final_state, (DOT,) * 3))
    assert solver.solve.call_count == 2
    clear = second.moves[1]
    assert clear.state_before.moves_since_clear == 2
    assert clear.state_after.streak == 2
    assert clear.cleared_rows == (1,)
    assert clear.points == 21
    assert clear.occupied_cells == ((1, 7),)
    controller = RoundController()
    controller.state = state
    controller.commit(first)
    with pytest.raises(ValueError):
        controller.commit(first)
    controller.undo()
    assert controller.state == state
    assert state.board[0][0] == 1


@pytest.mark.parametrize("n", [0, 1, 2])
def test_terminal_prefix(n):
    solver = Mock()
    solver.solve.return_value = tuple(Placement(i, 0, 2*i) for i in range(n))
    board = np.indices((8, 8)).sum(axis=0) % 2
    request = RoundInput(GameState(board), (DOT,) * n + (SQUARE,) * (3-n))
    plan = PlanningService(solver).plan(request)
    assert plan.status == PlanStatus.GAME_OVER
    assert plan.final_state.score == len(plan.moves) == n
    assert solver.solve.call_count == int(n > 0)


@pytest.mark.parametrize("moves", [
    (), (Placement(3, 0, 0),), (Placement(0, 8, 0),),
    (Placement(0, 0, 0), Placement(0, 1, 1)),
    (Placement(0, 0, 0), Placement(1, 0, 0)),
])
def test_invalid_plan(moves):
    solver = Mock()
    solver.solve.return_value = moves
    with pytest.raises(ValueError):
        PlanningService(solver).plan(RoundInput(GameState(), (DOT,) * 3))


def test_empty_piece():
    with pytest.raises(ValueError):
        RoundInput(GameState(), (DOT, DOT, np.zeros((5, 5))))
