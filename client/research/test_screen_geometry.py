"""Offline screen scaling tests. No USB connection or physical input."""
import threading
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import cv2
import numpy as np

import continuous_runner as app
import round_runner as runner
from screen_geometry import REFERENCE_SIZE, reference_frame
from test_continuous_runner import frame_for


SIZES = ((640, 1136), (750, 1334), (828, 1792), (1080, 1920), (1125, 2436),
         (1170, 2532), (1179, 2556), (1206, 2622), (1284, 2778), (1290, 2796), (1320, 2868))


class ScreenTests(unittest.IsolatedAsyncioTestCase):
    def test_portrait_validation(self):
        image = frame_for(np.eye(8), [1])
        self.assertIs(reference_frame(image), image)
        for display in ((1179, 2556, "rot90"), (750, 1334, "rot0")):
            with self.assertRaises(ValueError):
                reference_frame(image, display)
        with self.assertRaises(ValueError):
            reference_frame(image.transpose(1, 0, 2))

    def test_scaled_board_and_tray(self):
        board = np.indices((8, 8)).sum(axis=0) % 2
        image = frame_for(board, [0, 2])
        for size in SIZES:
            with self.subTest(size=size):
                native = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
                np.testing.assert_array_equal(app.read_board(native), board)
                pieces = app.fast_tray(native, partial=True)
                self.assertEqual([p.sum() for p in pieces], [2, 0, 2])
                self.assertEqual([len(runner.tray_cells(native, i)) for i in range(3)], [2, 0, 2])

    async def test_native_capture_and_display_change(self):
        tunnel = MagicMock()
        tunnel.__aenter__.return_value.udid = "test"
        camera = MagicMock()
        native = cv2.resize(frame_for(np.eye(8), [0, 1, 2]), (750, 1334))
        data = cv2.imencode(".png", native)[1].tobytes()
        camera.__aenter__.return_value.capture_screenshot = AsyncMock(return_value={"image": data})
        with patch.multiple(runner, discover=AsyncMock(return_value="test"),
                            inspect_device=AsyncMock(return_value=True),
                            UserspaceRsdTunnel=MagicMock(return_value=tunnel),
                            DeviceInfoService=MagicMock(), ScreenCaptureService=MagicMock(return_value=camera),
                            geometry=AsyncMock(side_effect=[(750, 1334, "rot0"), (828, 1792, "rot0")])):
            async with runner.connect() as (_, _, capture):
                frame = await capture()
                self.assertEqual(frame.shape[:2], REFERENCE_SIZE[::-1])
                np.testing.assert_array_equal(app.read_board(frame), np.eye(8))
                with self.assertRaisesRegex(app.Pause, "display changed"):
                    await capture()

    async def test_alignment_and_touch_path(self):
        board = np.zeros((8, 8), np.int8)
        pieces = app.fast_tray(frame_for(board, [0, 1, 2]))
        planner = app.PlanningService(app.HeuristicSolver(app.HeuristicAgent()))
        move = app.plan_moves(planner, app.GameState(), pieces)[0]
        image = frame_for(board, [])
        center, offsets = runner.footprint_geometry(move)
        for x, y in np.rint(center + offsets).astype(int):
            image[y-61:y+62, x-61:x+62] = (20, 90, 245)
        origin = runner.pickup(move.placement.piece_index)
        expected = None
        for size in (REFERENCE_SIZE, (750, 1334), (828, 1792), (1320, 2868)):
            native = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
            self.assertLess(np.max(abs(runner.displacement(native, move))), 3)
            capture = AsyncMock(return_value=native)
            capture.native_size = size
            hid = AsyncMock()
            with patch.object(runner.asyncio, "sleep", AsyncMock()):
                await runner.drag(hid, capture, move, origin, threading.Event(),
                                  {"segments": []}, continuous=True)
            path = np.array([call.args[:2] for call in hid.send_digitizer.await_args_list])
            np.testing.assert_allclose(path[0], origin / REFERENCE_SIZE)
            self.assertTrue(((path > 0) & (path < 1)).all())
            if expected is None:
                expected = path
            np.testing.assert_allclose(path, expected)


if __name__ == "__main__":
    unittest.main()
