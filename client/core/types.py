"""Immutable planner inputs and results. Coordinates are zero-based."""
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from client.core.rules import STREAK_CLEAR_WINDOW

Grid = tuple[tuple[int, ...], ...]
PieceBank = tuple[Grid, Grid, Grid]
Cell = tuple[int, int]


def snapshot(value, size: int) -> Grid:
    array = np.asarray(value)
    if array.shape != (size, size) or not ((array == 0) | (array == 1)).all():
        raise ValueError(f"Expected a binary {size}x{size} grid")
    return tuple(map(tuple, array.astype(np.int8).tolist()))


@dataclass(frozen=True)
class GameState:
    board: Grid = ((0,) * 8,) * 8
    score: int = 0
    streak: int = 0
    moves_since_clear: int = STREAK_CLEAR_WINDOW

    def __post_init__(self):
        object.__setattr__(self, "board", snapshot(self.board, 8))
        if self.score < 0 or self.streak < 0 or not 0 <= self.moves_since_clear <= STREAK_CLEAR_WINDOW:
            raise ValueError("Invalid score or streak state")
        if self.streak and self.moves_since_clear == STREAK_CLEAR_WINDOW:
            raise ValueError("Active streak requires 0, 1 or 2 moves since the last clear")


@dataclass(frozen=True)
class RoundInput:
    state: GameState
    pieces: PieceBank

    def __post_init__(self):
        pieces = tuple(snapshot(piece, 5) for piece in self.pieces)
        if len(pieces) != 3 or any(not any(map(any, piece)) for piece in pieces):
            raise ValueError("Expected three nonempty pieces")
        object.__setattr__(self, "pieces", pieces)


@dataclass(frozen=True)
class Placement:
    piece_index: int
    row: int
    col: int


@dataclass(frozen=True)
class PlannedMove:
    placement: Placement
    state_before: GameState
    state_after: GameState
    occupied_cells: tuple[Cell, ...]
    cleared_rows: tuple[int, ...]
    cleared_columns: tuple[int, ...]
    points: int


class PlanStatus(StrEnum):
    COMPLETE = "complete"
    GAME_OVER = "game_over"


@dataclass(frozen=True)
class RoundPlan:
    initial_state: GameState
    pieces: PieceBank
    moves: tuple[PlannedMove, ...]
    status: PlanStatus

    @property
    def final_state(self) -> GameState:
        return self.moves[-1].state_after if self.moves else self.initial_state
