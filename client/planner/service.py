"""Replay once against the canonical rules, independently of any renderer."""
import numpy as np

from client.core.board import Board
from client.core.rules import calculate_score
from client.core.types import GameState, PlannedMove, PlanStatus, RoundInput, RoundPlan
from client.engine.interface import Solver


class PlanningService:
    def __init__(self, solver: Solver):
        self.solver = solver

    def plan(self, request: RoundInput) -> RoundPlan:
        state = request.state
        board = Board(np.array(state.board, dtype=np.int8))
        bank = [np.array(p, dtype=np.int8) for p in request.pieces]
        if board.is_game_over(bank):
            return RoundPlan(state, request.pieces, (), PlanStatus.GAME_OVER)

        remaining = set(range(3))
        moves = []
        for placement in self.solver.solve(request):
            index = placement.piece_index
            if index not in remaining:
                raise ValueError(f"Invalid or repeated slot {index}")
            remaining.remove(index)
            piece = bank[index]
            row, col = placement.row, placement.col
            offsets, _, _ = Board.get_footprint(piece)
            cells = tuple((row + int(r), col + int(c)) for r, c in offsets)
            rows, cols = board.apply_with_clears(piece, row, col)
            points, streak, gap = calculate_score(
                len(cells), len(rows) + len(cols), state.streak, state.moves_since_clear
            )
            after = GameState(board.board, state.score + points, streak, gap)
            moves.append(PlannedMove(placement, state, after, cells, rows, cols, points))
            state = after

        if any(board.valid_moves(bank[i]) for i in remaining):
            raise ValueError("Solver stopped with playable pieces remaining")
        status = PlanStatus.GAME_OVER if remaining else PlanStatus.COMPLETE
        return RoundPlan(request.state, request.pieces, tuple(moves), status)


class RoundController:
    """Own auto-advance and one level of undo for interactive clients."""

    def __init__(self):
        self.state = GameState()
        self.previous: GameState | None = None

    def commit(self, plan: RoundPlan):
        if self.state is not plan.initial_state:
            raise ValueError("Stale or already committed plan")
        if plan.moves:
            self.previous = self.state
            self.state = plan.final_state

    def undo(self):
        if self.previous is not None:
            self.state, self.previous = self.previous, None
