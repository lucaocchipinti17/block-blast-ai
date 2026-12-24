import shutil
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

from client.benchmarks.generator import banks
from client.benchmarks.models import build_solver
from client.core.types import GameState, RoundInput
from client.engine.interface import HeuristicSolver
from client.planner.service import PlanningService


def test_streak_reaches_search():
    agent = Mock()
    agent.best_plan.return_value = []
    HeuristicSolver(agent).solve(RoundInput(GameState(streak=12, moves_since_clear=2), next(banks(7))))
    assert agent.best_plan.call_args.kwargs == {
        "streak": 12, "moves_since_clear": 2, "profile": "balanced"
    }


@pytest.mark.parametrize("backend", ["python", "cpp"])
def test_repeatable_search(backend):
    if backend == "cpp" and not shutil.which("clang++"):
        pytest.skip("No native compiler")
    request = RoundInput(GameState(), next(banks(19)))

    def run():
        solver = build_solver("safe", backend, 76, dict(max_nodes=200, sample_threshold=1, sample_size=5))
        plan = PlanningService(solver).plan(request)
        assert solver.agent._cpp_available == (backend == "cpp")
        return plan

    assert run() == run()


def test_native_rules(tmp_path):
    if not shutil.which("clang++"):
        pytest.skip("No native compiler")
    binary = tmp_path / "check"
    subprocess.run(["clang++", "-std=c++17", str(Path(__file__).with_name("rules.cpp")),
                    "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)
