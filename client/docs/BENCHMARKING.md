# Comparing solver variants

Run in the client environment. Defaults are ten balanced games starting at 42.
Use an explicit backend for comparisons. Auto selects native if available.
A native failure cannot silently turn a measured run into a Python result.

```sh
python -m benchmarks.runner --backend cpp --models safe balanced aggressive --runs 100 --seed 42
python -m benchmarks.runner --backend python --model safe --runs 1
```

Pass `--variants variants.json --models balanced narrow` with a file like

```json
{
  "narrow": {
    "profile": "balanced",
    "max_nodes": 50000,
    "depth_branch_caps": {"1": 16, "2": 8},
    "weights": {"density": -0.75}
  }
}
```

Options also include sample_threshold, sample_size and eval_cache_max. The
first named model is the paired baseline. Each model starts a fresh agent per
seed with no wall clock cutoff. Piece draws use random.choices with replacement
over sorted catalog names, including aliases. The search RNG uses seed XOR
0x5EED. Compare the same build, backend and catalog fingerprint. Different
backends may select different legal moves.

Each timestamped results directory contains games.csv and summary.json.
CSV records per-game score, turns, complete banks, lines, duration, seed,
backend, placement digest and error. The JSON includes model settings, platform,
revision if available, population statistics and per-seed score differences
(model minus baseline). Compare move digests and scores across repetitions.
Latency includes planning and canonical replay on playable banks. It excludes
capture, rendering and empty terminal checks. Failures are excluded from
aggregates and cause nonzero exit. Generated results stay local.

To add a solver, implement Solver.solve and adapt the model factory and settings
reporter. The simulation only requires the protocol. Pass a custom starting
state factory, bank iterator or between-bank stop callback for experiments.
Fixed mid-bank limits and parameter training are future work.
