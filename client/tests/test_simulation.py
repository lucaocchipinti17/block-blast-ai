from itertools import islice
from unittest.mock import Mock

import numpy as np

from client.benchmarks.generator import banks
from client.benchmarks.simulation import simulate
from client.core.types import GameState, Placement


def test_isolated_draws():
    a, b = banks(77), banks(77)
    assert list(islice(a, 50)) == list(islice(b, 50))
    assert next(banks(78)) != next(banks(77))


def test_no_extra_draws():
    dot = np.pad([[1]], 2)
    square = np.ones((5, 5))
    stream = iter([(dot,) * 3, (dot, square, square), (square,) * 3])
    solver = Mock()
    solver.solve.side_effect = [
        tuple(Placement(i, 0, 2*i) for i in range(3)),
        (Placement(0, 2, 0),),
    ]
    metrics, durations = simulate(
        solver, stream, start=lambda: GameState(np.indices((8, 8)).sum(axis=0) % 2)
    )
    assert metrics["score"] == metrics["turns"] == 4
    assert metrics["rounds"] == 1
    assert len(durations) == 2
    assert next(stream)[0] is square
