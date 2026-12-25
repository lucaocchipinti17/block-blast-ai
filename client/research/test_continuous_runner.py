"""Run with the research environment's Python. No USB device is accessed."""
import threading
import unittest
from queue import Queue
from unittest.mock import AsyncMock, patch

import numpy as np

import continuous_runner as app
import round_runner as runner


def frame_for(board, slots):
    image = np.full((2556, 1179, 3), 22, np.uint8)
    for row, col in np.argwhere(board):
        y, x = 699 + 130 * row, 134 + 130 * col
        image[y-45:y+45, x-45:x+45] = (20, 90, 245)
    for slot in slots:
        x, y = map(int, app.TRAY_CENTERS[slot])
        for dx in (-29, 29):
            image[y-27:y+28, x+dx-27:x+dx+28] = (20, 90, 245)
    return image


class ContinuousTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.stop = threading.Event()
        self.queue = Queue()
        self.empty = np.zeros((8, 8), np.int8)
        self.planner = app.PlanningService(app.HeuristicSolver(app.HeuristicAgent()))

    async def test_slots(self):
        for mask in range(1, 8):
            slots = {i for i in range(3) if mask & (1 << i)}
            capture = AsyncMock(return_value=frame_for(self.empty, slots))
            board, pieces = await app.observe(capture, self.stop, self.queue)
            moves = app.plan_moves(self.planner, app.GameState(board), pieces)
            self.assertEqual({m.placement.piece_index for m in moves}, slots)
            self.assertEqual(capture.await_count, 1 if mask == 7 else 2)
        self.assertIsNone(app.fast_tray(frame_for(self.empty, []), partial=True))

    async def test_rollover_ignores_overlay(self):
        first = frame_for(self.empty, range(3))
        overlay = first.copy()
        overlay[630:1675] = 255
        moves = []
        def screenshot():
            if not moves:
                return first
            if len(moves) == 3:
                return overlay
            slots = set(range(3)) - {m.placement.piece_index for m in moves}
            frame = frame_for(self.empty, slots)
            frame[630:1675] = 255
            return frame
        capture = AsyncMock(side_effect=screenshot)

        async def drag(hid, capture, move, *args, **kwargs):
            moves.append(move)
            if len(moves) == 4:
                self.stop.set()

        with patch.object(app, "drag", drag), patch.object(app, "save_trace"), \
                patch.object(app, "read_board", wraps=app.read_board) as read:
            await app.play(capture, None, self.stop, self.queue, {})
            self.assertEqual(read.call_count, 1)
            self.assertEqual(capture.await_count, 4)
            self.assertEqual(moves[3].state_before, moves[2].state_after)

    async def test_missed_second_touch(self):
        calls = []
        progress = {}
        def screenshot():
            slots = set(range(3))
            if calls:
                slots.remove(calls[0].placement.piece_index)
            return frame_for(self.empty, slots)

        async def missed(hid, capture, move, origin, stop, trace, **kwargs):
            calls.append(move)
            trace["release"] = "unconfirmed"

        with patch.object(app, "drag", missed), patch.object(app, "save_trace"), \
                patch.object(app.asyncio, "sleep", AsyncMock()):
            with self.assertRaisesRegex(app.Pause, "failed again after replanning"):
                await app.play(AsyncMock(side_effect=screenshot), None, self.stop, self.queue, progress)
        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[2].state_before, app.GameState(self.empty))
        self.assertNotEqual(calls[2].placement.piece_index, calls[0].placement.piece_index)
        self.assertEqual(progress["state"], calls[2].state_before)
        self.assertEqual(len(progress["remaining"]), 2)

    async def test_whole_cell_matches_do_not_move_finger(self):
        pieces = app.fast_tray(frame_for(self.empty, range(3)))
        move = app.plan_moves(self.planner, app.GameState(), pieces)[0]
        for dx in (-127.75, 257, 258, 259, 30):
            trace = {"segments": []}
            with patch.object(runner, "displacement", side_effect=[np.array([dx, .5]), np.zeros(2)]), \
                    patch.object(app.asyncio, "sleep", AsyncMock()):
                await app.drag(AsyncMock(), AsyncMock(), move, app.pickup(move.placement.piece_index),
                               self.stop, trace, continuous=True)
            self.assertEqual(len(trace["segments"]), 2 if dx == 30 else 1)
            self.assertEqual("suspect_alignment" in trace, dx != 30)

    async def test_replan_from_actual_board_and_remaining_slot(self):
        initial = frame_for(self.empty, [0, 2])
        actual = self.empty.copy()
        actual[4, 4] = 1
        moves = []
        def screenshot():
            if not moves:
                return initial
            return frame_for(actual, {0, 2} - {moves[0].placement.piece_index})

        async def drag(hid, capture, move, origin, stop, trace, **kwargs):
            moves.append(move)
            if len(moves) == 1:
                trace["suspect_alignment"] = [258, 0]
            else:
                stop.set()

        with patch.object(app, "drag", drag), patch.object(app, "save_trace"), \
                patch.object(app.asyncio, "sleep", AsyncMock()):
            await app.play(AsyncMock(side_effect=screenshot), None, self.stop, self.queue, {})
        self.assertEqual(len(moves), 2)
        self.assertNotEqual(moves[0].placement.piece_index, moves[1].placement.piece_index)
        self.assertEqual(moves[1].state_before, app.GameState(actual))

    async def test_last_piece_and_unclear_frames(self):
        last = frame_for(self.empty, [1])
        full = frame_for(self.empty, range(3))
        blank = frame_for(self.empty, [])
        remaining = app.visible_slots(app.fast_tray(last, partial=True))
        with patch.object(app.asyncio, "sleep", AsyncMock()):
            result = await app.check_release(AsyncMock(side_effect=[last, blank, full]),
                                             self.stop, remaining, 1, {})
            self.assertEqual(len(app.visible_slots(result[1])), 3)
            with self.assertRaisesRegex(app.Pause, "release unclear"):
                await app.check_release(AsyncMock(return_value=blank), self.stop, remaining, 1, {})

    async def test_reconnect(self):
        for landed in (False, True):
            stop = threading.Event()
            moves = []
            initial = frame_for(self.empty, [0, 2])

            async def session(progress, stop, messages):
                frame = initial
                if moves and landed:
                    frame = frame_for(moves[0].state_after.board, {0, 2} - {moves[0].placement.piece_index})
                await app.play(AsyncMock(return_value=frame), None, stop, messages, progress)

            async def drag(hid, capture, move, *args, **kwargs):
                moves.append(move)
                if len(moves) == 1:
                    raise ConnectionResetError()
                stop.set()

            with patch.object(app, "session", session), patch.object(app, "drag", drag), \
                    patch.object(app, "save_trace"), patch.object(app.asyncio, "sleep", AsyncMock()):
                await app.run_continuous(stop, self.queue)
            self.assertEqual(len(moves), 2)
            self.assertEqual(moves[1].state_before, moves[0].state_after if landed else moves[0].state_before)
            if landed:
                self.assertNotEqual(moves[0].placement.piece_index, moves[1].placement.piece_index)

    def test_unexpected_board_pauses(self):
        pieces = app.fast_tray(frame_for(self.empty, range(3)))
        progress = dict(state=app.GameState(), remaining={i: p.tobytes() for i, p in enumerate(pieces)})
        with self.assertRaises(app.Pause):
            app.resume_state(progress, 1 - self.empty, pieces)


if __name__ == "__main__":
    unittest.main()

