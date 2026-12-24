"""Named factories create fresh solvers per game."""
from client.engine.interface import HeuristicSolver
from client.engine.model import DEFAULT_WEIGHTS, PROFILE_CONFIGS, HeuristicAgent


def build_solver(profile, backend, seed, options):
    if profile not in PROFILE_CONFIGS:
        raise ValueError(f"Unknown profile {profile}")
    allowed = {"weights", "max_nodes", "depth_branch_caps", "sample_threshold", "sample_size", "eval_cache_max"}
    if set(options) - allowed:
        raise ValueError("Unsupported search setting")
    for key in ("max_nodes", "sample_size", "sample_threshold", "eval_cache_max"):
        if key in options and (type(options[key]) is not int or options[key] <= 0):
            raise ValueError(f"{key} must be a positive integer")
    for depth, cap in options.get("depth_branch_caps", {}).items():
        if depth not in (1, 2) or type(cap) is not int or cap <= 0:
            raise ValueError("Use positive branch caps for depths 1 and 2")
    if set(options.get("weights", {})) - DEFAULT_WEIGHTS.keys():
        raise ValueError("Unknown heuristic weight")
    agent = HeuristicAgent(search_seed=seed, time_budget_ms=None,
                           use_cpp_backend=backend == "cpp", require_cpp=backend == "cpp", **options)
    if backend == "cpp" and not agent._cpp_available:
        raise RuntimeError("C++ engine unavailable")
    return HeuristicSolver(agent, profile)


def settings(solver):
    agent = solver.agent
    return dict(profile=solver.profile, **PROFILE_CONFIGS[solver.profile],
                weights=agent.weights, max_nodes=agent.max_nodes,
                depth_branch_caps=agent.depth_branch_caps,
                sample_threshold=agent.sample_threshold, sample_size=agent.sample_size,
                eval_cache_max=agent.eval_cache_max, time_budget_ms=agent.time_budget_ms)
