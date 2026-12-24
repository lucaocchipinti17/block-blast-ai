import numpy as np
import pytest

pytest.importorskip("cv2")
from client.vision.piece_bank_detector import PieceBankDetector, PieceBankDetectorConfig


@pytest.mark.parametrize("size", [16, 20])
def test_frame(size):
    frame = np.zeros((120, 360, 3), dtype=np.uint8)
    for x in (40, 160, 280):
        for row in (40, 60):
            for col in (x, x + 20):
                frame[row:row+size, col:col+size] = (0, 0, 255)
    detector = PieceBankDetector(PieceBankDetectorConfig(
        bank_roi_norm_xyxy=(0, 0, 1, 1), debug_visuals=True,
    ))
    original = frame.copy()
    result = detector.detect_piece_bank(frame)
    assert np.array_equal(frame, original)
    assert result.debug_frame is not None
    assert [p.slot_idx for p in result.pieces] == [0, 1, 2]
    for piece in result.pieces:
        assert piece.piece_array_5x5.shape == (5, 5)
        assert piece.key == "11/11"
