# Block Blast desktop client

Use Python 3.12 with Tkinter. Run these commands in the client directory.
The source entrypoints prefer this checkout. Reinstall after edits if using
the installed package from elsewhere.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install '.[desktop,dev]'
python planner/round_planner_gui.py
```

Source development opens the planner offline. Draw the board and three pieces
and press Submit. For live detection attach the mirrored window, then use the
shortcut shown in the UI. Grant macOS Screen Recording and window discovery
permissions as needed. The board remains manual. Undo restores one round.

Use `--show-login` to exercise the in-memory login, activation, and trial UI.
Use a dummy email and dummy password. The password `reject` simulates a 401.
No account is created. Logout returns to login. See [packaging](PACKAGING_NEXT_STEPS.md)
before enabling HTTP.

```sh
python planner/round_planner.py --show-board --verbose
python -m pytest -q
python -m benchmarks.runner --models safe balanced aggressive --runs 10
```

For solver-only work install `.[dev]`. The interactive CLI accepts eight
binary rows or Enter for an empty board, then three patterns like `11/11`.
Native search needs clang++ with C++17 on first use. Without it the application
uses Python, which can be considerably slower.

- [Module graph and contracts](docs/ARCHITECTURE.md)
- [Benchmarking](docs/BENCHMARKING.md)
- [Tests and diagnostics](docs/TESTING.md)
- [Future work and integration history](handoff.md)
