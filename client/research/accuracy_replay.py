"""Offline check of the four labeled frames from the portrait simulator trial."""
import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from client.core.types import GameState, Placement, RoundInput
from client.planner.service import PlanningService
from client.vision.piece_bank_detector import PieceBankDetector, PieceBankDetectorConfig


# Labels transcribed from the screenshots, independent of detector predictions.
TRAYS = [
    ("1111", "111", "10/11"),
    ("", "111", "10/11"),
    ("", "", "10/11"),
    ("1/1/1/1", "010/111", "1/1"),
]


class RecordedMoves:
    def solve(self, request):
        return Placement(0, 6, 1), Placement(1, 6, 5), Placement(2, 6, 0)


def expected_boards():
    pieces = []
    for pattern in TRAYS[0]:
        rows = np.array([list(row) for row in pattern.split("/")], dtype=np.int8)
        grid = np.zeros((5, 5), dtype=np.int8)
        grid[:rows.shape[0], :rows.shape[1]] = rows
        pieces.append(grid)
    plan = PlanningService(RecordedMoves()).plan(RoundInput(GameState(), tuple(pieces)))
    return [plan.initial_state.board] + [move.state_after.board for move in plan.moves]


def read_board(frame):
    """Sample a 5x5 interior lattice per cell. -1 indicates ambiguous evidence."""
    height, width = frame.shape[:2]
    if abs(width / height - 393 / 852) > .001:
        raise ValueError("Expected uncropped portrait simulator frame")
    offsets = np.arange(-24, 25, 12)
    centers = 130 * np.arange(8)[:, None] + offsets
    xs = np.rint((134.5 + centers) * width / 1179).astype(int)
    ys = np.rint((699 + centers) * height / 2556).astype(int)
    samples = frame[ys[:, None, :, None], xs[None, :, None, :]]
    bright = samples.max(axis=-1)
    dark = (bright >= 10) & (bright <= 55)
    colored = (bright >= 150) & (bright - samples.min(axis=-1) >= 40)
    grid = np.full((8, 8), -1, dtype=np.int8)
    grid[dark.mean(axis=(2, 3)) >= .95] = 0
    grid[colored.mean(axis=(2, 3)) >= .90] = 1
    return grid


def read_tray(frame):
    scale = frame.shape[1] / 1179
    detector = PieceBankDetector(PieceBankDetectorConfig(
        bank_roi_norm_xyxy=(.045, .695, .955, .82),
        bank_roi_expand_norm_xy=(0, 0),
        expected_cell_px=57 * scale,
        cell_cluster_tol_px=24 * scale,
    ))
    for piece in detector.detect_piece_bank(frame).pieces:
        shape = "/".join("".join(map(str, row)) for row in piece.tight_matrix.astype(int))
        yield shape, piece.confidence


def evaluate(frames):
    counts = Counter()
    for frame, tray, board in zip(frames, TRAYS, expected_boards(), strict=True):
        observed = read_board(frame)
        counts["cells_correct"] += int(np.sum(observed == board))
        counts["unknown_cells"] += int(np.sum(observed == -1))
        counts["boards_exact"] += int(np.array_equal(observed, board))
        matches = []
        for (shape, score), label in zip(read_tray(frame), tray, strict=True):
            matches.append(shape == label)
            counts["high_score_errors"] += int(shape != label and score >= .95)
        counts["slots_correct"] += sum(matches)
        counts["trays_exact"] += int(all(matches))
    return dict(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("frames", nargs=4, type=Path, help="Initial frame then each settled move")
    args = parser.parse_args()
    frames = [cv2.imread(str(path)) for path in args.frames]
    if any(frame is None for frame in frames):
        parser.error("Could not read all four screenshots")
    print("original", evaluate(frames))
    for width in (393, 786):
        resized = [cv2.resize(frame, (width, width * 852 // 393), interpolation=cv2.INTER_AREA)
                   for frame in frames]
        print("width", width, evaluate(resized))
