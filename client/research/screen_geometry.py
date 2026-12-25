"""One reference coordinate system for full-screen portrait captures and HID."""
import cv2

REFERENCE_SIZE = (1179, 2556)
REFERENCE_WIDTH, REFERENCE_HEIGHT = REFERENCE_SIZE


def reference_frame(frame, display=None):
    """Map x and y independently from the phone's full display to calibration units."""
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("Expected a color screenshot")
    height, width = frame.shape[:2]
    if not 0 < width < height:
        raise ValueError("Expected a portrait screenshot")
    if display is not None and display != (width, height, "rot0"):
        raise ValueError("Screenshot dimensions or orientation differ from the phone display")
    if (width, height) == REFERENCE_SIZE:
        return frame
    return cv2.resize(frame, REFERENCE_SIZE, interpolation=cv2.INTER_LINEAR)


def touch_fraction(position):
    """HID takes fractions of the actual display, never native pixel coordinates."""
    x, y = position
    return float(x / REFERENCE_WIDTH), float(y / REFERENCE_HEIGHT)
