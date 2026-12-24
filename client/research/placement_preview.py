"""Offline geometry for a calibrated portrait test game. All inputs use frame pixels."""
from dataclasses import dataclass
from math import isfinite

from client.core.types import RoundPlan
from client.vision.piece_bank_detector import PieceBankDetection


@dataclass(frozen=True)
class Calibration:
    screen: tuple[float, float, float, float]  # x, y, width, height of phone content
    board: tuple[float, float, float, float]   # outer edges of the 8x8 grid, same format
    pickup: tuple[float, float]                # measured contact in the selected slot
    lift: tuple[float, float]                  # lifted footprint center minus contact

    def normalized(self, x, y):
        left, top, width, height = self.screen
        if not (width > 0 and height > width and left <= x < left + width
                and top <= y < top + height):
            raise ValueError("Invalid portrait screen or point outside screen")
        return (x - left) / width, (y - top) / height


def preview(plan: RoundPlan, index: int, detection: PieceBankDetection,
            observed_board, calibration: Calibration, min_confidence: float):
    """Return one normalized start/end pair. Caller supplies a fresh board observation."""
    if not 0 <= index < len(plan.moves) or not 0 < min_confidence <= 1:
        raise ValueError("Invalid move or confidence threshold")
    move = plan.moves[index]
    if tuple(map(tuple, observed_board)) != move.state_before.board:
        raise ValueError("Board changed")
    slot = move.placement.piece_index
    matches = [piece for piece in detection.pieces if piece.slot_idx == slot]
    if len(matches) != 1 or not min_confidence <= matches[0].confidence <= 1:
        raise ValueError("Missing or uncertain slot")
    piece = matches[0]
    if tuple(map(tuple, piece.piece_array_5x5)) != plan.pieces[slot]:
        raise ValueError("Slot shape changed")
    x, y, width, height = piece.slot_bbox
    px, py = calibration.pickup
    if not (x <= px < x + width and y <= py < y + height):
        raise ValueError("Pickup outside selected slot")
    left, top, width, height = calibration.board
    if not (width > 0 and height > 0 and all(map(isfinite, calibration.screen))):
        raise ValueError("Invalid geometry")
    sx, sy, sw, sh = calibration.screen
    if not (sx <= left and sy <= top and left + width <= sx + sw and top + height <= sy + sh):
        raise ValueError("Grid outside screen")
    rows, cols = zip(*move.occupied_cells)
    center_x = left + (min(cols) + max(cols) + 1) * width / 16
    center_y = top + (min(rows) + max(rows) + 1) * height / 16
    dx, dy = calibration.lift
    return calibration.normalized(px, py), calibration.normalized(center_x - dx, center_y - dy)
