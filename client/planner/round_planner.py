"""Interactive planner using slash-separated binary piece patterns."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

# Allow direct script execution: python client/planner/round_planner.py
if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from client.core.board import Board
from client.core.types import GameState, RoundInput, PlanStatus
from client.engine.interface import HeuristicSolver
from client.planner.service import PlanningService
from client.engine.model import HeuristicAgent
from client.core.catalog import PieceMeta, build_piece_catalog, parse_pattern


def choose_piece(
    piece_no: int,
    by_key: Dict[str, List[PieceMeta]],
    verbose: bool = False,
) -> PieceMeta:
    print(f"\nPiece {piece_no} pattern:")

    while True:
        raw = input("> ").strip()
        if not raw:
            continue

        pat = parse_pattern(raw)
        if pat is None:
            print("Invalid pattern. Use 0/1, #/., or X with rows split by '/'.")
            continue

        matches = by_key.get(pat, [])
        if not matches:
            print(f"No piece matches pattern key '{pat}'.")
            continue
        chosen = matches[0]
        if len(matches) > 1 and verbose:
            aliases = ", ".join(m.name for m in matches[1:])
            print(f"Using {chosen.name} for shape {pat} (aliases: {aliases})")
        return chosen


def prompt_initial_board() -> Board:
    print("Initial board setup:")
    print("  Press Enter for an empty board")
    print("  Or enter 8 rows using 0/1 or ./# (8 chars each)")
    print("  Example row: 00111000")

    first = input("row1 (or Enter for empty): ").strip()
    if not first:
        return Board()

    rows = [first]
    for i in range(2, 9):
        rows.append(input(f"row{i}: ").strip())

    arr = np.zeros((8, 8), dtype=np.int8)
    for r, row in enumerate(rows):
        row = row.replace("#", "1").replace(".", "0")
        if len(row) != 8 or any(ch not in {"0", "1"} for ch in row):
            raise ValueError("Each row must be exactly 8 chars of 0/1 or ./#.")
        arr[r, :] = [1 if ch == "1" else 0 for ch in row]

    return Board(arr)


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive Block Blast round planner")
    parser.add_argument(
        "--show-board",
        action="store_true",
        help="Show board state each round (default: hidden).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show extra details (selected bank, coordinates, scoring).",
    )
    args = parser.parse_args()

    _, by_key = build_piece_catalog()
    planner = PlanningService(HeuristicSolver(HeuristicAgent()))
    state = GameState(prompt_initial_board().board)
    round_no = 0

    print("\nPlanner ready. Type Ctrl+C to quit.")
    print("Output mode: ordered move list.")

    while True:
        round_no += 1
        print(f"\n{'=' * 60}")
        print(f"Round {round_no}")
        if args.show_board:
            print(Board(np.asarray(state.board)))
        if args.verbose:
            print(f"Score={state.score}  Streak={state.streak}")

        chosen = [choose_piece(i, by_key, verbose=args.verbose) for i in range(1, 4)]
        names = [m.name for m in chosen]
        plan = planner.plan(RoundInput(state, tuple(m.piece for m in chosen)))
        for number, move in enumerate(plan.moves, 1):
            p = move.placement
            print(f"Move {number}: (P{p.piece_index + 1}), ({p.row + 1}, {p.col + 1})")
            if args.verbose:
                print(f"  {names[p.piece_index]} +{move.points} points")
        state = plan.final_state
        if args.show_board:
            print(Board(np.asarray(state.board)))
        if args.verbose:
            print(f"Score={state.score}  Streak={state.streak}")
        if plan.status == PlanStatus.GAME_OVER:
            print("Game over")
            break


if __name__ == "__main__":
    main()
