import numpy as np

from client.core.board import Board
from client.engine.model import BitBoard


def test_cross_clear():
    grid = np.zeros((8, 8), dtype=np.int8)
    grid[0, 1:] = 1
    grid[1:, 0] = 1
    board = Board(grid.copy())
    assert board.apply_move(np.ones((1, 1), dtype=np.int8), 0, 0) == 2
    assert not board.board.any()
    after, count = BitBoard.from_numpy(grid).place(1)
    assert (after.bits, count) == (0, 2)
