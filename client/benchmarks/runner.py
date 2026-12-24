"""Run from the client directory with python -m benchmarks.runner."""
import argparse
import csv
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if __package__ == "benchmarks":
    sys.path.insert(0, str(ROOT.parent))

from client.benchmarks.generator import FINGERPRINT, banks
from client.benchmarks.models import build_solver, settings
from client.benchmarks.simulation import simulate
from client.engine import cxx_engine
from client.engine.model import PROFILE_CONFIGS


def summary(rows, durations):
    valid = [r for r in rows if not r["error"]]
    result = {"failed": len(rows) - len(valid), "completed": len(valid)}
    if valid:
        scores = [r["score"] for r in valid]
        result.update(
            mean_score=float(np.mean(scores)), median_score=float(np.median(scores)),
            std_score=float(np.std(scores)), min_score=min(scores), max_score=max(scores),
            mean_turns=float(np.mean([r["turns"] for r in valid])),
            mean_rounds=float(np.mean([r["rounds"] for r in valid])),
            total_lines=sum(r["lines"] for r in valid),
            total_game_s=sum(r["elapsed_s"] for r in valid),
            mean_ms=float(np.mean(durations)) if durations else None,
            p95_ms=float(np.percentile(durations, 95)) if durations else None,
        )
    return result


def revision():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", "--model", nargs="+", default=["balanced"])
    parser.add_argument("--variants", type=Path, help="JSON object of named model options")
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--backend", choices=["auto", "cpp", "python"], default="auto")
    parser.add_argument("--output", type=Path, default=ROOT / "benchmarks" / "results")
    args = parser.parse_args()
    if args.runs < 1 or len(set(args.models)) != len(args.models):
        parser.error("Supply positive runs and distinct model names")
    variants = {name: {"profile": name} for name in PROFILE_CONFIGS}
    if args.variants:
        variants.update(json.loads(args.variants.read_text()))
    backend = args.backend
    if backend == "auto":
        backend = "cpp" if cxx_engine.is_available() else "python"
    configs = {}
    for name in args.models:
        if name not in variants:
            parser.error(f"Unknown model: {name}")
        options = dict(variants[name])
        profile = options.pop("profile", "balanced")
        if "depth_branch_caps" in options:
            options["depth_branch_caps"] = {int(k): v for k, v in options["depth_branch_caps"].items()}
        configs[name] = (profile, options)

    started = time.perf_counter()
    folder = args.output / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder.mkdir(parents=True)
    report = dict(backend=backend, seed=args.seed, runs=args.runs, catalog=FINGERPRINT,
                  revision=revision(), python=platform.python_version(), numpy=np.__version__,
                  platform=platform.platform(), models={}, paired_deltas={})
    baseline = {}
    failures = 0
    with (folder / "games.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "model", "backend", "seed", "search_seed", "score", "turns", "rounds",
            "lines", "elapsed_s", "move_digest", "error",
        ])
        writer.writeheader()
        for name, (profile, options) in configs.items():
            rows, durations, deltas = [], [], {}
            for seed in range(args.seed, args.seed + args.runs):
                search_seed = seed ^ 0x5EED
                solver = build_solver(profile, backend, search_seed, options)
                row = dict(model=name, backend=backend, seed=seed, search_seed=search_seed, error="")
                try:
                    metrics, timings = simulate(solver, banks(seed))
                    if backend == "cpp" and not solver.agent._cpp_available:
                        raise RuntimeError("Native search fell back to Python")
                    row.update(metrics)
                    durations.extend(timings)
                    if name == args.models[0]:
                        baseline[seed] = row["score"]
                    elif seed in baseline:
                        deltas[seed] = row["score"] - baseline[seed]
                except (ValueError, RuntimeError) as exc:
                    row["error"] = str(exc)
                    failures += 1
                rows.append(row)
                writer.writerow(row)
                stream.flush()
            stats = summary(rows, durations)
            report["models"][name] = dict(settings=settings(solver), **stats)
            report["paired_deltas"][name] = deltas
            print(name, stats)
    report["baseline"] = args.models[0]
    report["elapsed_s"] = time.perf_counter() - started
    (folder / "summary.json").write_text(json.dumps(report, indent=2))
    print(folder)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
