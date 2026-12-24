from typing import Protocol

import numpy as np

from client.core.board import Board
from client.core.types import Placement, RoundInput
from client.engine.model import HeuristicAgent


class Solver(Protocol):
    def solve(self, request: RoundInput) -> tuple[Placement, ...]: ...


class HeuristicSolver:
    def __init__(self, agent: HeuristicAgent, profile: str = "balanced"):
        self.agent = agent
        self.profile = profile

    def solve(self, request: RoundInput) -> tuple[Placement, ...]:
        state = request.state
        moves = self.agent.best_plan(
            Board(np.array(state.board, dtype=np.int8)),
            [np.array(piece, dtype=np.int8) for piece in request.pieces],
            [False] * 3, streak=state.streak,
            moves_since_clear=state.moves_since_clear, profile=self.profile,
        )
        return tuple(Placement(*move) for move in moves)
