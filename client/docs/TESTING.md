# Client verification

From client/ run `python -m pytest -q`. Install desktop and dev extras for
full coverage. Set CLIENT_TK_TEST=1 on a desktop to run the window test too.
Native tests need clang++. The suite uses local fixtures and fake credentials.

| Test module | Checks |
| --- | --- |
| test_board | Simultaneous intersection clear in NumPy and Python bitboards |
| test_rules | Window boundaries, scoring and expiration |
| test_solver and rules.cpp | Streak inputs, seeded Python and C++ search, native clear and scoring |
| test_planner | Replay, cross-bank streak, duplicate slots, collisions, bounds, terminal prefixes, stale commits and Undo |
| test_simulation | Independent seeded streams, correct draw count and final legal moves |
| test_auth | Offline login failure, activation, heartbeat, trial expiry and logout without HTTP, Keychain or device identity |
| test_vision | Synthetic solid and separated squares, slot indices and unchanged input |
| test_gui | Optional real Tk window with timer, manual preview, Undo and one solver call per synthetic live cycle |

## Manual diagnostics

- `python tools/live_roi_debug.py --help` shows live window and bank calibration options.
- `python tools/piece_bank_cv_test.py --image frame.png` selects a bank with the mouse, prints grids and displays production detection overlays. Use `--screen --watch` for repeated desktop captures.
- `python planner/round_planner.py --show-board --verbose` exercises manual planning.
- See [benchmarks](BENCHMARKING.md) for seeded games. They measure performance separately from the assertion suite.

The old standalone terminal game, embedded demos and duplicate matcher were
retired. The removed experimental screen parser also attempted board extraction.
Production detection still needs a manually supplied board. Real mirrored
footage, device permissions and service compatibility require separate checks.
