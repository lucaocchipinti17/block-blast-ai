"""
round_planner.py
================

Interactive helper to plan Block Blast placements for a 3-piece bank.

What it does each cycle:
1) You input 3 pieces (by menu number, exact name, or shape pattern)
2) Agent computes the best order + placements
3) Script prints the 1-indexed placement index for each step
4) Script applies the moves to the board and repeats

Run:
    python round_planner.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

# Allow direct script execution: python client/planner/round_planner.py
if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from client.core.board import Board
from client.core.game import STREAK_CLEAR_WINDOW, calculate_score
from client.engine.model import HeuristicAgent
from client.planner.piece_catalog import PieceMeta, build_piece_catalog, parse_pattern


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
    agent = HeuristicAgent()
    board = prompt_initial_board()

    score = 0
    streak = 0
    moves_since_clear = STREAK_CLEAR_WINDOW
    round_no = 0

    print("\nPlanner ready. Type Ctrl+C to quit.")
    print("Output mode: ordered move list.")

    while True:
        round_no += 1
        print(f"\n{'=' * 60}")
        print(f"Round {round_no}")
        if args.show_board:
            print(board)
        if args.verbose:
            print(f"Score={score}  Streak={streak}")

        chosen = [choose_piece(i, by_key, verbose=args.verbose) for i in range(1, 4)]
        names = [m.name for m in chosen]
        piece_bank = [m.piece.copy() for m in chosen]
        used = [False, False, False]

        if args.verbose:
            print("\nSelected bank:")
            for i, m in enumerate(chosen, start=1):
                name_hint = " (letter O)" if m.name == "O" else ""
                print(f"  {i}. {m.name}{name_hint}  key={m.key}")

        if board.is_game_over(piece_bank):
            print("\nNo valid move exists for this 3-piece bank. Game over state reached.")
            break

        plan = agent.best_plan(
            board,
            piece_bank,
            used,
            streak=streak,
            moves_since_clear=moves_since_clear,
        )
        if not plan:
            print("\nAgent could not find a valid plan.")
            break

        move_plan_output: List[Tuple[int, int, int, int]] = []
        for step_no, (piece_idx, row, col) in enumerate(plan, start=1):
            piece = piece_bank[piece_idx]
            valid = board.valid_moves(piece)
            if (row, col) not in valid:
                print(f"Step {step_no}: planned move became invalid; stopping round.")
                break

            placement_index_1 = valid.index((row, col)) + 1
            move_plan_output.append((step_no, piece_idx + 1, row + 1, col + 1))
            cells, _, _ = Board.get_footprint(piece)
            lines = board.apply_move(piece, row, col)
            points, streak, moves_since_clear = calculate_score(
                len(cells),
                lines,
                streak,
                moves_since_clear,
            )
            score += points
            used[piece_idx] = True

            if args.verbose:
                print(
                    f"  {step_no}. piece input #{piece_idx + 1} ({names[piece_idx]}) "
                    f"-> placement #{placement_index_1} at ({row + 1},{col + 1}) "
                    f"[valid_count={len(valid)}, lines={lines}, +{points}]"
                )

        for m, p, r, c in move_plan_output:
            print(f"Move {m}: (P{p}), ({r}, {c})")

        if args.show_board:
            print("\nBoard after round:")
            print(board)
        if args.verbose:
            print(f"Score={score}  Streak={streak}")


if __name__ == "__main__":
    main()
