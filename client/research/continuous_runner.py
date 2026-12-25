"""One-click continuous rounds for the calibrated portrait simulator."""
import asyncio
import logging
import threading
import time
import tkinter as tk
from queue import Empty, Queue
from tkinter import ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from round_runner import (
    GameState, Grid, HeuristicAgent, HeuristicSolver, IndigoHIDService, Pause, PlacementFailed,
    PlanningService, RoundInput, connect, drag, failure_message, pickup, read_board,
    read_tray, save_trace, TRAY_CENTERS, USB_ERRORS, TRACE_PATH,
)


from screen_geometry import REFERENCE_WIDTH, reference_frame
from client.core.board import Board
from client.core.rules import calculate_score
from client.core.types import Placement, PlannedMove
from client.core.catalog import build_piece_catalog, key_from_matrix


_, CATALOG = build_piece_catalog()


def fast_tray(frame, threshold=140, *, partial=False):
    """Read centered 57-pixel lattices from the calibrated tray."""
    crop = reference_frame(frame)[1775:2090]
    mask = cv2.inRange(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV), (0, 36, threshold), (180, 255, 255))
    stats = cv2.connectedComponentsWithStats(mask)[2][1:]
    points = [[] for _ in TRAY_CENTERS]
    for x, y, w, h, area in stats.tolist():
        if area < 350 or w < 10 or x < 45 or x + w > 1134:
            continue
        if not (49 <= w <= 61 and 49 <= h <= 61 and area > .75 * w * h):
            return None
        cx = x + w / 2
        points[int(cx // (REFERENCE_WIDTH / 3))].append((cx, y + h / 2 + 1775))
    result = []
    for group, center in zip(points, TRAY_CENTERS):
        if not group:
            if not partial:
                return None
            result.append(np.zeros((5, 5), dtype=np.int8))
            continue
        coords = np.array(group)
        low, high = coords.min(axis=0), coords.max(axis=0)
        if np.max(abs((low + high) / 2 - center)) > 5:
            return None
        lattice = (coords - low) / 57.3
        indices = np.rint(lattice).astype(int)
        if indices.max() >= 5 or np.max(abs(lattice - indices)) > .08:
            return None
        width, height = indices.max(axis=0) + 1
        grid = np.zeros((height, width), dtype=np.int8)
        grid[indices[:, 1], indices[:, 0]] = 1
        if grid.sum() != len(group) or key_from_matrix(grid) not in CATALOG:
            return None
        result.append(np.pad(grid, ((0, 5 - height), (0, 5 - width))))
    return tuple(result) if any(piece.any() for piece in result) else None


def piece_grid(pattern):
    grid = np.zeros((5, 5), dtype=np.int8)
    for row, bits in enumerate(pattern.split("/")):
        grid[row, :len(bits)] = list(bits)
    return grid


async def observe(capture, stop, messages, *, recovering=False):
    """Read a settled position at startup or during recovery."""
    previous = None
    for attempt in range(16):
        if stop.is_set():
            raise Pause("Stopped")
        if attempt:
            await asyncio.sleep(.12)
        frame = await capture()
        board = read_board(frame)
        pieces = fast_tray(frame, partial=True) or fast_tray(frame, 190, partial=True)
        if pieces is None and attempt == 3:
            tray = await asyncio.to_thread(lambda: list(read_tray(frame)))
            if len(tray) == 3 and all(shape for shape, _ in tray):
                candidate = tuple(piece_grid(shape) for shape, _ in tray)
                if all(key_from_matrix(piece) in CATALOG for piece in candidate):
                    pieces = candidate
        if pieces is None or np.any(board < 0):
            previous = None
            continue
        if recovering or any(not piece.any() for piece in pieces):
            # Reject transient empty slots while a tray is appearing or a touch settles.
            signature = (np.asarray(board).tobytes(), *(piece.tobytes() for piece in pieces))
            if previous != signature:
                previous = signature
                continue
        messages.put(("round", (frame, board, pieces)))
        return board, pieces
    raise Pause("Could not read a settled starting position")


def visible_slots(pieces):
    return {i: piece.tobytes() for i, piece in enumerate(pieces) if piece.any()}


async def check_release(capture, stop, remaining, slot, trace):
    """Wait for the used slot to disappear or the last slot to become a new bank."""
    expected = remaining.copy()
    del expected[slot]
    unchanged = 0
    trace["stage"] = "tray after release"
    for attempt in range(7):
        await asyncio.sleep(.14 if attempt == 0 else .12)
        if stop.is_set():
            raise Pause("Stopped")
        frame = await capture()
        pieces = fast_tray(frame, partial=True) or fast_tray(frame, 190, partial=True)
        visible = visible_slots(pieces) if pieces else {}
        trace.setdefault("tray_checks", []).append(sorted(visible))
        if (expected and visible == expected) or (not expected and len(visible) == 3):
            return frame, pieces
        unchanged = unchanged + 1 if visible == remaining else 0
        if unchanged >= 3:
            return None
    raise PlacementFailed(f"Slot {slot+1} release unclear")


def plan_moves(planner, state, pieces):
    used = [not piece.any() for piece in pieces]
    if not any(used):
        return planner.plan(RoundInput(state, pieces)).moves
    # RoundInput requires three nonempty shapes. Keep physical indices intact.
    board = Board(np.asarray(state.board))
    if not any(board.valid_moves(piece) for piece in pieces if piece.any()):
        return ()
    actions = planner.solver.agent.best_plan(
        board, list(pieces), used.copy(), streak=state.streak,
        moves_since_clear=state.moves_since_clear, profile=planner.solver.profile)
    moves = []
    for slot, row, col in actions:
        if slot not in range(3) or used[slot]:
            raise Pause("Invalid remaining slot")
        used[slot] = True
        piece = pieces[slot]
        offsets, _, _ = Board.get_footprint(piece)
        cells = tuple((int(row + r), int(col + c)) for r, c in offsets)
        rows, cols = board.apply_with_clears(piece, row, col)
        points, streak, gap = calculate_score(len(cells), len(rows) + len(cols),
                                               state.streak, state.moves_since_clear)
        after = GameState(board.board, state.score + points, streak, gap)
        moves.append(PlannedMove(Placement(slot, row, col), state, after, cells, rows, cols, points))
        state = after
    return tuple(moves)


def resume_state(progress, board, pieces):
    before = progress.get("state")
    if before is None:
        return GameState(board)
    pending = progress.get("pending")
    remaining = progress["remaining"]
    visible = visible_slots(pieces)

    def matches(state, slots):
        return np.array_equal(board, state.board) and (
            visible == slots if slots else len(visible) == 3)

    if pending is not None:
        after_slots = remaining.copy()
        del after_slots[pending.placement.piece_index]
        if matches(pending.state_after, after_slots):
            return pending.state_after
    if matches(before, remaining):
        return before
    raise Pause("Reconnect position differs from plan. Inspect the phone and press Start to resync.")


async def resync(capture, stop, messages, progress, trace, reason):
    trace["stage"] = "board resync"
    trace["resync_reason"] = reason
    progress["stage"] = "Board resync"
    messages.put(("status", f"{reason} · rereading board and tray…"))
    board, pieces = await observe(capture, stop, messages, recovering=True)
    if stop.is_set():
        raise Pause("Stopped")
    try:
        state = resume_state(progress, board, pieces)
    except Pause:
        # A stale board invalidates the simulated score and streak too.
        state = GameState(board)
        trace["counters_reset"] = True
    trace["board_source"] = "recaptured"
    trace["remaining_slots"] = sorted(visible_slots(pieces))
    trace["verified"] = state is progress["pending"].state_after
    if trace["verified"]:
        progress["resyncs"] = 0
    else:
        progress["resyncs"] = progress.get("resyncs", 0) + 1
    progress.update(state=state, remaining=visible_slots(pieces), pending=None)
    if progress["resyncs"] > 1:
        raise Pause("Placement failed again after replanning. Check the phone.")
    return state, pieces


async def play(capture, hid, stop, messages, progress):
    planner = PlanningService(HeuristicSolver(HeuristicAgent()))
    progress["stage"] = "Initial capture"
    board, pieces = await observe(capture, stop, messages, recovering="state" in progress)
    state = resume_state(progress, board, pieces)
    rounds = 0
    while not stop.is_set():
        rounds += 1
        progress["stage"] = f"Round {rounds} planning"
        messages.put(("status", progress["stage"]))
        started = time.monotonic()
        remaining = visible_slots(pieces)
        progress.update(state=state, remaining=remaining, pending=None)
        moves = await asyncio.to_thread(plan_moves, planner, state, pieces)
        solve_ms = round((time.monotonic() - started) * 1000, 1)
        if not moves:
            raise Pause("No legal move")
        replanning = False
        for index, move in enumerate(moves):
            if stop.is_set():
                return
            slot = move.placement.piece_index
            label = f"Round {rounds} · move {index+1} · slot {slot+1}"
            messages.put(("status", label))
            trace = {"time": time.time(), "slot": slot + 1, "move": index + 1,
                     "cells": move.occupied_cells, "segments": [], "verified": False,
                     "mode": "continuous", "capture_ms": [], "solve_ms": solve_ms if index == 0 else 0}
            move_start = time.monotonic()

            async def timed_capture():
                start = time.monotonic()
                frame = await capture()
                trace["capture_ms"].append(round((time.monotonic() - start) * 1000, 1))
                return frame

            timed_capture.native_size = getattr(capture, "native_size", None)
            try:
                progress["pending"] = move
                async with asyncio.timeout(25):
                    try:
                        await drag(hid, timed_capture, move, pickup(slot), stop, trace, continuous=True)
                        if stop.is_set():
                            return
                        result = await check_release(timed_capture, stop, remaining, slot, trace)
                        if result is None:
                            raise PlacementFailed(f"Slot {slot+1} still occupied")
                        if "suspect_alignment" in trace:
                            raise PlacementFailed("Checking possible whole-cell mismatch")
                        frame, pieces = result
                    except PlacementFailed as failure:
                        if stop.is_set() or "release_error" in trace:
                            raise
                        state, pieces = await resync(timed_capture, stop, messages, progress,
                                                     trace, str(failure))
                        replanning = True
                        break
                trace["tray_confirmed"] = True
                state = move.state_after
                del remaining[slot]
                progress.update(state=state, pending=None, retries=0, resyncs=0)
                trace["board_source"] = "predicted"
                messages.put(("round", (frame, state.board, pieces)))
            except Exception as error:
                progress["stage"] = f"{label} · {trace.get('stage', 'pickup')}"
                trace["failure"] = failure_message(error)
                raise
            finally:
                trace["move_ms"] = round((time.monotonic() - move_start) * 1000, 1)
                save_trace(trace)
        if stop.is_set():
            return
        if replanning:
            continue
        if remaining:
            raise Pause("No remaining legal move")


async def session(progress, stop, messages):
    async with asyncio.timeout(15) as setup:
        async with connect(recover_capture=True) as (serial, rsd, capture):
            if progress.setdefault("serial", serial) != serial:
                raise Pause("Different phone connected")
            async with IndigoHIDService(rsd) as hid:
                setup.reschedule(None)
                await play(capture, hid, stop, messages, progress)


async def run_continuous(stop, messages):
    progress = {"retries": 0}
    while not stop.is_set():
        progress["stage"] = "USB setup"
        try:
            return await session(progress, stop, messages)
        except Exception as error:
            if stop.is_set():
                return
            retry = (isinstance(error, (*USB_ERRORS, TimeoutError, asyncio.IncompleteReadError))
                     and progress["retries"] < 6 and not stop.is_set())
            detail = failure_message(error)
            save_trace({"time": time.time(), "stage": progress["stage"], "detail": detail,
                        "error": type(error).__name__, "retry": retry},
                       TRACE_PATH.with_name("connection_events.jsonl"))
            if not retry:
                raise Pause(f"{progress['stage']} · {detail}") from error
            progress["retries"] += 1
            count = progress["retries"]
            messages.put(("status", f"Reconnecting to iPhone ({count}/6)…"))
            for _ in range(10 * min(count, 3)):
                if stop.is_set():
                    return
                await asyncio.sleep(.1)


class ContinuousRunner:
    def __init__(self, root):
        self.root = root
        root.title("Simulator · Continuous rounds")
        self.stop = threading.Event()
        self.messages = Queue()
        self.running = False
        self.closing = False
        self.preview = ttk.Label(root, text="Phone capture", anchor="center", width=32)
        self.preview.grid(row=0, column=0, padx=12, pady=10)
        panel = ttk.Frame(root, padding=16)
        panel.grid(row=0, column=1)
        ttk.Label(panel, text="Board · predicted after start", font=("Helvetica", 18, "bold")).pack()
        self.board = Grid(panel, 8, 30)
        self.board.pack(pady=10)
        bank = ttk.Frame(panel)
        bank.pack(pady=12)
        self.grids = []
        for i, label in enumerate(("Left", "Middle", "Right")):
            ttk.Label(bank, text=label).grid(row=0, column=i)
            grid = Grid(bank, 5, 25)
            grid.grid(row=1, column=i, padx=5, pady=6)
            self.grids.append(grid)
        self.status = ttk.Label(panel, text="Ready · Open the simulator with 1–3 pieces", wraplength=400)
        self.status.pack(pady=12)
        self.start_button = ttk.Button(panel, text="Start", command=self.start)
        self.start_button.pack(fill="x")
        self.stop_button = ttk.Button(panel, text="Stop", command=self.request_stop, state="disabled")
        self.stop_button.pack(fill="x", pady=6)
        root.bind("<Escape>", lambda event: self.request_stop())
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(40, self.poll)

    def start(self):
        if self.running:
            return
        self.running = True
        self.stop.clear()
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.status.configure(text="Connecting…")
        threading.Thread(target=self.worker, daemon=True).start()

    def worker(self):
        result = "Stopped"
        try:
            asyncio.run(run_continuous(self.stop, self.messages))
        except Exception as error:
            result = failure_message(error)
        self.messages.put(("finished", result))

    def request_stop(self):
        if self.running:
            self.stop.set()
            self.status.configure(text="Stopping…")

    def close(self):
        if self.running:
            self.closing = True
            self.request_stop()
        else:
            self.root.destroy()

    def poll(self):
        try:
            while True:
                kind, value = self.messages.get_nowait()
                if kind == "finished":
                    self.running = False
                    if self.closing:
                        self.root.destroy()
                        return
                    self.start_button.configure(state="normal")
                    self.stop_button.configure(state="disabled")
                    self.status.configure(text=value)
                elif kind == "status":
                    if not self.stop.is_set():
                        self.status.configure(text=value)
                else:
                    frame, board, payload = value
                    if frame is not None:
                        small = cv2.resize(frame, (295, 640), interpolation=cv2.INTER_AREA)
                        self.photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
                        self.preview.configure(image=self.photo, width=0)
                    self.board.values[:] = board
                    self.board.draw()
                    if kind == "round":
                        for grid, piece in zip(self.grids, payload):
                            grid.values[:] = piece
                            grid.draw()
                    elif payload is not None:
                        self.grids[payload].values.fill(0)
                        self.grids[payload].draw()
        except Empty:
            pass
        self.root.after(40, self.poll)


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    root = tk.Tk()
    ContinuousRunner(root)
    root.mainloop()
