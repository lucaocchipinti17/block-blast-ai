"""Inspect the production detector on a screenshot or desktop capture."""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from client.vision.piece_bank_detector import PieceBankDetector, PieceBankDetectorConfig


def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image")
    source.add_argument("--screen", action="store_true")
    parser.add_argument("--min-confidence", type=float, default=0.52)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval", type=float, default=0.75)
    args = parser.parse_args()
    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            parser.error("Cannot load image")
    else:
        import mss
        capture = mss.mss()
        frame = np.array(capture.grab(capture.monitors[1]))[:, :, :3].copy()

    title = "Select the three pieces and press Enter"
    x, y, w, h = cv2.selectROI(title, frame)
    cv2.destroyWindow(title)
    if not w or not h:
        return
    height, width = frame.shape[:2]
    detector = PieceBankDetector(PieceBankDetectorConfig(
        bank_roi_norm_xyxy=(x / width, y / height, (x+w) / width, (y+h) / height),
        min_match_iou=args.min_confidence, debug_visuals=True,
    ))
    while True:
        result = detector.detect_piece_bank(frame)
        for piece in result.pieces:
            print(piece.slot_idx + 1, piece.name, piece.confidence, piece.piece_array_5x5, sep="\n")
        cv2.imshow("Detected bank", result.debug_frame)
        watching = args.screen and args.watch
        key = cv2.waitKey(max(1, int(args.interval * 1000)) if watching else 0)
        if not watching or key in (27, ord("q")):
            break
        frame = np.array(capture.grab(capture.monitors[1]))[:, :, :3].copy()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
