# Client module contracts

```mermaid
flowchart TD
    Window[Window capture] --> Frame[BGR frame]
    Frame --> Detector[Piece bank detector]
    Detector --> GUI[Tkinter]
    GUI --> Input[RoundInput]
    CLI[Terminal planner] --> Input
    Generator[Seeded simulation] --> Input
    Input --> Service[PlanningService]
    Service --> Solver[Solver protocol]
    Solver --> Agent[HeuristicAgent]
    Agent --> Native[C++ search or Python fallback]
    Native --> Moves[Ordered Placement values]
    Moves --> Replay[Canonical replay]
    Service --> Replay
    Replay --> Plan[RoundPlan]
    Plan --> GUI
    Plan --> CLI
    Plan --> Generator
    Plan -.-> Future[Future device adapter]
    Auth[Auth service] --> GUI
```

## Boundaries

| Module | Input | Output and responsibility |
| --- | --- | --- |
| core.pieces, core.catalog | Padded shapes, patterns or grids | Piece definitions, normalized footprint keys and aliases |
| core.board | Binary grid, piece and trimmed origin | Legal placements and simultaneous row/column clears on a working copy |
| core.rules | Cells, lines, streak and gap | Points, updated streak and gap |
| core.types | Lists, tuples or NumPy grids | Frozen binary snapshots, placement and plan types |
| engine.interface | RoundInput | Solver protocol and heuristic adapter returning ordered placements |
| engine.model | Board, bank, used flags, streak, gap and profile | Bitboard search, ranking and greedy fallback |
| engine.cxx_engine, cxx/search_engine.cpp | Bit masks, search configuration and seed via ctypes | Native search returning original slot indices and origins |
| planner.service | RoundInput and injected solver | PlanningService validates and replays once. RoundController commits and undoes interactive state |
| vision.stream_capture | CaptureConfig and window title | Latest mirrored window frame and capture statistics |
| vision.piece_bank_detector | BGR frame, normalized bank bounds and cell size | Three zero-based slots with 5x5 arrays, confidence, names, bounds and optional debug frame |
| vision.parser | Capture and detector settings | LiveParser starts/stops capture and parses one latest frame per trigger |
| config.runtime | Local JSON | Validated capture, shortcut and auth settings |
| planner.round_planner_gui | Manual board and bank or detected bank | Ordered previews, score, timer profile and Undo |
| planner.round_planner | CLI patterns | Ordered coordinates, optional board and score |
| auth.service, auth.backend_client | Credentials or session | Session lifecycle, request construction, HTTP or injected response decoding |
| auth.stub | Request object | In-memory HTTP status and JSON bytes, isolated demo session |
| auth.hwid, auth.session_store | Device and session data | HTTP mode identity and Keychain or local fallback storage |
| benchmarks.generator, models, simulation, runner | Seeds, variants, backend | Reproducible banks, solver instances, games and reports |

## One round

```python
from client.core.types import GameState, RoundInput
from client.engine.interface import HeuristicSolver
from client.engine.model import HeuristicAgent
from client.planner.service import PlanningService

state = GameState(board, score=120, streak=4, moves_since_clear=2)
request = RoundInput(state, (left, middle, right))
plan = PlanningService(HeuristicSolver(HeuristicAgent())).plan(request)
```

Supply an 8x8 board and three nonempty 5x5 binary pieces. Input is copied.
A placement (2, 0, 4) uses the rightmost slot at row 1, column 5 in the UI.
Order in the tuple of moves gives play order. Duplicate shapes retain their slots.
Rows and columns are zero-based, relative to the trimmed top-left footprint.
Each preview overlays occupied_cells on state_before. state_after includes clears.
The plan retains initial_state and the bank. final_state follows the last move.

COMPLETE means three placements. GAME_OVER includes zero, one or two legal
placements and no playable remaining slot on that path. An invalid move, reused
slot or premature stop raises ValueError. Search is heuristic and may miss a
better path. The controller commits once by snapshot identity. Undo restores
the exact starting board, score, streak and gap. A future device adapter can
map the same cells and slot IDs through separate frame geometry.

## Streak clock

After a clear the gap is zero. Each non-clear consumes one move, regardless of
bank boundaries. Clearing on the second placement leaves one move in that bank.
If it misses, the next bank starts at gap 1. Its first miss takes the gap to 2.
Its second placement must clear to extend the streak. A third consecutive miss
sets the streak to zero and caps the gap at 3. Simultaneous lines count as one
streak increment. Points equal cells plus 10 times lines times the new streak.
Both search backends use the incoming count and gap when ranking moves.
