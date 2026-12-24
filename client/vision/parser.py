from dataclasses import dataclass

from client.vision.piece_bank_detector import PieceBankDetector, PieceBankDetection, PieceBankDetectorConfig
from client.vision.stream_capture import CaptureConfig, WindowCaptureLoop


@dataclass(frozen=True)
class LiveCVConfig:
    capture: CaptureConfig
    detector: PieceBankDetectorConfig


class LiveParser:
    def __init__(self, config: LiveCVConfig):
        self.capture = WindowCaptureLoop(config.capture)
        self.detector = PieceBankDetector(config.detector)

    def start(self):
        self.capture.start()

    def stop(self):
        self.capture.stop()

    def process_once(self) -> PieceBankDetection:
        frame = self.capture.get_latest_frame(copy=True)
        if frame is None:
            stats = self.capture.get_stats()
            err = stats.last_error or "Capture frame unavailable (stream not ready yet)."
            raise RuntimeError(err)

        return self.detector.detect_piece_bank(frame)
