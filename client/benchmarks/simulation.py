import hashlib
from time import perf_counter

from client.core.types import GameState, PlanStatus, RoundInput
from client.planner.service import PlanningService


def simulate(solver, banks, start=GameState, stop=None):
    planner = PlanningService(solver)
    state = start()
    turns = rounds = lines = 0
    durations = []
    trace = hashlib.sha256()
    started = perf_counter()
    for bank in banks:
        if stop and stop(state, turns, rounds):
            break
        request = RoundInput(state, bank)
        before = perf_counter()
        plan = planner.plan(request)
        if plan.moves:
            durations.append((perf_counter() - before) * 1000)
        for move in plan.moves:
            trace.update(repr(move.placement).encode())
            turns += 1
            lines += len(move.cleared_rows) + len(move.cleared_columns)
        state = plan.final_state
        if plan.status == PlanStatus.GAME_OVER:
            break
        rounds += 1
    return dict(score=state.score, turns=turns, rounds=rounds, lines=lines,
                elapsed_s=perf_counter() - started, move_digest=trace.hexdigest()), durations
