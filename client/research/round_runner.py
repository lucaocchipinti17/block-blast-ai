"""Supervised rounds in reference coordinates for portrait simulator screens."""
import asyncio
import json
import logging
import time
import sys
import threading
import tkinter as tk
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from pathlib import Path
from queue import Empty, Queue
from tkinter import ttk

import cv2
import numpy as np
from PIL import Image, ImageTk
from pymobiledevice3.exceptions import (
    ConnectionFailedError, ConnectionTerminatedError, DeviceNotFoundError, NoDeviceConnectedError,
)
from pymobiledevice3.remote.core_device.hid_service import (
    DIGITIZER_EVENT_END, DIGITIZER_EVENT_POSITION, DIGITIZER_EVENT_START,
)
from pymobiledevice3.remote.core_device.screen_capture_service import ScreenCaptureService

from probe import (DeviceInfoService, ExperimentError, MissingUSBDevice, IndigoHIDService, UserspaceRsdTunnel,
                   discover, geometry, inspect_device)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from client.core.types import GameState, RoundInput
from client.engine.interface import HeuristicSolver
from client.engine.model import HeuristicAgent
from client.planner.service import PlanningService
from accuracy_replay import read_board, read_tray
from screen_geometry import REFERENCE_WIDTH, reference_frame, touch_fraction


class Pause(Exception):
    """A condition that requires operator review."""


class PlacementFailed(Pause):
    """The touch ended but the placement needs a fresh observation."""


def cells(frame, size):
    frame = reference_frame(frame)
    mask = cv2.inRange(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), (0, 36, 140), (180, 255, 255))
    stats = cv2.connectedComponentsWithStats(mask)[2]
    return np.array([(x + w / 2, y + h / 2) for x, y, w, h, area in stats
                     if abs(w - size) <= 6 and abs(h - size) <= 6 and area > .75 * w * h],
                    dtype=float).reshape(-1, 2)


def tray_cells(frame, slot):
    points = cells(frame, 55)
    return points[(points[:, 1] > 1780) & (points[:, 1] < 2085)
                  & (points[:, 0] // (REFERENCE_WIDTH / 3) == slot)]


TRAY_CENTERS = ((231.5, 1932.), (589.5, 1932.), (947.5, 1932.))
BOARD_PITCH = 130.
LIFT_PITCH = 129.
LIFT_CENTER_Y = 1691.5
RELEASE_TOLERANCE = 19.
# Per reference pixel, fitted separately on both axes.
MOVEMENT_CURVATURE = 0.000243

# Initial drag correction in board cells. Positive X moves right, positive Y down.
HORIZONTAL_OFFSET = 0.0
VERTICAL_OFFSET = 0.0
# Per-orientation additions (X, Y), keyed by the trimmed piece, top row first.
SHAPE_OFFSETS = {
    "XX/XO": (0.0, 0.0),
}


def drag_offset(move):
    cells = np.array(move.occupied_cells)
    rows, cols = (cells - cells.min(axis=0)).T
    shape = np.full((rows.max() + 1, cols.max() + 1), "O")
    shape[rows, cols] = "X"
    key = "/".join("".join(row) for row in shape)
    dx, dy = SHAPE_OFFSETS.get(key, (0.0, 0.0))
    return BOARD_PITCH * np.array([HORIZONTAL_OFFSET + dx, VERTICAL_OFFSET + dy])


def pickup(slot):
    return np.array(TRAY_CENTERS[slot])


def target_cells(move):
    return np.array([(134.5 + col * BOARD_PITCH, 699 + row * BOARD_PITCH)
                     for row, col in move.occupied_cells])


def footprint_geometry(move):
    """Align the trimmed bounding box, including empty corners of asymmetric pieces."""
    target = target_cells(move)
    center = (target.min(axis=0) + target.max(axis=0)) / 2
    offsets = (target - center) * LIFT_PITCH / BOARD_PITCH
    return center, offsets


def lifted_center(frame, move):
    """Fit the visible enlarged cells around the calibrated slot center."""
    slot = move.placement.piece_index
    expected = np.array([TRAY_CENTERS[slot][0], LIFT_CENTER_Y])
    _, offsets = footprint_geometry(move)
    points = cells(frame, 123)
    estimates = []
    for offset in offsets:
        predicted = expected + offset
        nearby = points[np.max(abs(points - predicted), axis=1) < 32]
        if len(nearby) == 1:
            estimates.append(nearby[0] - offset)
    if not estimates:
        raise Pause("No enlarged cells found at pickup")
    center = np.median(estimates, axis=0)
    if np.max(abs(estimates - center)) > 8:
        raise Pause("Unstable pickup geometry")
    return center


def travel_steps(distance):
    """Shorten nearby moves while retaining the previous 28-step cap."""
    return int(np.clip(np.ceil(np.linalg.norm(distance) / 40), 8, 28))


def displacement(frame, move):
    """Fit a translation of the lifted shape, preserving blocks that overlap old cells."""
    frame = reference_frame(frame)
    destination, offsets = footprint_geometry(move)
    predicted = destination + offsets
    points = cells(frame, 123)
    old = np.argwhere(move.state_before.board)[:, ::-1] * BOARD_PITCH + [134.5, 699]
    if len(old):
        # Masking entire old squares cut holes in a piece crossing occupied cells.
        distances = np.linalg.norm(points[:, None] - old, axis=2)
        points = points[distances.min(axis=1) > 6]
    matches = []
    best_count = 0
    for point in points:
        for delta in point - predicted:
            if np.max(abs(delta)) > 2 * BOARD_PITCH:
                continue
            if any(np.max(abs(delta - other)) < 8 for other in matches):
                continue
            projected = predicted + delta
            visible = projected[(projected[:, 0] >= 62) & (projected[:, 0] <= frame.shape[1] - 62)]
            if len(visible) < max(1, best_count):
                continue
            distances = np.linalg.norm(visible[:, None] - points, axis=2)
            intact = distances.min(axis=1) <= 7
            if not intact.all():
                # One cell can merge with a neighboring occupied block. Require
                # intact anchors and independent evidence for the missing cell.
                if intact.sum() < 2 or (~intact).sum() != 1:
                    continue
                missing = visible[~intact][0]
                if not len(old):
                    continue
                x, y = np.rint(missing).astype(int)
                patch = frame[y-45:y+45, x-45:x+45]
                yy, xx = np.ogrid[y-45:y+45, x-45:x+45]
                fresh = np.ones((90, 90), dtype=bool)
                for ox, oy in old:
                    fresh &= (abs(xx - ox) > 65) | (abs(yy - oy) > 65)
                if fresh.mean() < .20 or patch.shape[:2] != fresh.shape:
                    continue
                patch = patch[fresh]
                bright = patch.max(axis=1)
                if np.mean((bright > 140) & (bright - patch.min(axis=1) > 35)) < .9:
                    continue
            # At screen edges a shifted subset can also match a straight bar.
            # Prefer the translation supported by the most visible cells.
            if len(visible) > best_count:
                matches.clear()
                best_count = len(visible)
            matched = points[distances.argmin(axis=1)]
            matches.append(np.median((matched - visible)[intact], axis=0) + delta)
    if len(matches) != 1:
        raise Pause(f"Found {len(matches)} matching lifted shapes near target")
    return matches[0]


@asynccontextmanager
async def connect(*, recover_capture=False):
    serial = await discover()
    if not await inspect_device(serial):
        raise Pause("Developer Mode and mounted image required")
    async with UserspaceRsdTunnel(serial=serial, autopair=False, remotepairing_fallback=False) as rsd:
        if rsd.udid != serial:
            raise Pause("USB device changed")
        async with AsyncExitStack() as services:
            async def open_services():
                info = await services.enter_async_context(DeviceInfoService(rsd))
                camera = await services.enter_async_context(ScreenCaptureService(rsd))
                return info, camera

            info, camera = await open_services()

            display = None

            async def capture():
                nonlocal info, camera, display
                for attempt in range(2):
                    try:
                        async with asyncio.timeout(4):
                            current_display = await geometry(info)
                            if display is not None and current_display != display:
                                raise Pause("Phone display changed during this session")
                            display = current_display
                            data = (await camera.capture_screenshot())["image"]
                        break
                    except (*USB_ERRORS, TimeoutError) as error:
                        if attempt:
                            event["retry_error"] = type(error).__name__
                            save_trace(event, TRACE_PATH.with_name("connection_events.jsonl"))
                            raise
                        if not recover_capture:
                            raise
                        # Only restart the read services. Never restart a gesture.
                        event = {"time": time.time(), "stage": "capture recovery",
                                 "error": type(error).__name__, "recovered": False}
                        try:
                            async with asyncio.timeout(3):
                                current = await discover()
                                event["same_usb_device"] = current == serial
                                if current != serial:
                                    raise Pause("USB device changed during capture")
                                with suppress(*USB_ERRORS):
                                    await services.aclose()
                                info, camera = await open_services()
                        except BaseException:
                            save_trace(event, TRACE_PATH.with_name("connection_events.jsonl"))
                            raise
                frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                try:
                    frame = reference_frame(frame, display)
                except ValueError as error:
                    raise Pause(str(error)) from error
                capture.native_size = display[:2]
                if attempt:
                    event["recovered"] = True
                    save_trace(event, TRACE_PATH.with_name("connection_events.jsonl"))
                return frame

            yield serial, rsd, capture


TRACE_PATH = Path(__file__).with_name("drag_calibration.jsonl")


def learned_gain(path):
    """Estimate piece pixels per finger pixel from recent verified first movements."""
    samples = [[], []]
    try:
        with path.open(encoding="utf-8") as source:
            for line in source:
                try:
                    record = json.loads(line)
                    if record["verified"] is not True or record.get("estimated_lift"):
                        continue
                    segment = record["segments"][0]
                    for axis in (0, 1):
                        finger = segment["to"][axis] - segment["from"][axis]
                        if abs(finger) < 260:
                            continue
                        motion = record["target"][axis] + segment["error"][axis] - record["lifted"][axis]
                        ratio = motion / finger
                        if .8 <= ratio <= 1.3:
                            samples[axis].append(ratio)
                except (KeyError, IndexError, TypeError, ValueError):
                    continue
    except OSError:
        return np.ones(2)
    return np.array([np.median(values[-15:]) if len(values) >= 3 else 1.0
                     for values in samples])


def save_trace(trace, path=TRACE_PATH):
    try:
        with path.open("a", encoding="utf-8") as output:
            output.write(json.dumps(trace) + "\n")
    except OSError:
        print("Could not save calibration measurements", flush=True)


USB_ERRORS = (MissingUSBDevice, NoDeviceConnectedError, DeviceNotFoundError,
              ConnectionTerminatedError, ConnectionFailedError, ConnectionError)


def failure_message(error):
    if isinstance(error, (ExperimentError, Pause)):
        return str(error)
    if isinstance(error, USB_ERRORS):
        return "Device connection lost. Reconnect and unlock the iPhone"
    if isinstance(error, TimeoutError):
        return "Timed out waiting for the device"
    return type(error).__name__


async def run_operation(operation, stop, messages):
    # Only restart while the entire operation is still read-only.
    progress = {"stage": "USB setup", "touch_started": False}
    for attempt in range(3):
        if stop.is_set():
            raise Pause("Stopped by operator")
        try:
            progress["stage"] = "USB setup"
            return await operation(progress)
        except Exception as error:
            retry = isinstance(error, USB_ERRORS) and not progress["touch_started"] and attempt < 2
            detail = failure_message(error)
            event = {"time": time.time(), "stage": progress["stage"],
                     "error": type(error).__name__, "detail": detail, "retry": retry}
            save_trace(event, TRACE_PATH.with_name("connection_events.jsonl"))
            if not retry:
                raise Pause(f"{progress['stage']} · {detail}") from error
            messages.put(("status", f"{detail}. Retrying USB ({attempt + 1}/2)…"))
            await asyncio.sleep(attempt + 1)


async def drag(hid, capture, move, origin, stop, trace, *, continuous=False):
    if getattr(capture, "native_size", None):
        trace["native_size"] = capture.native_size
    position = origin.copy()
    initial_gain = None if continuous else learned_gain(TRACE_PATH)

    async def send(kind):
        await asyncio.wait_for(hid.send_digitizer(*touch_fraction(position), kind), 2)

    async def travel(end, steps):
        if not (20 < end[0] < REFERENCE_WIDTH - 20 and 100 < end[1] < 2300):
            raise Pause("Correction outside safe area")
        segment = {"steps": steps, "from": position.tolist(), "to": end.tolist()}
        trace["segments"].append(segment)
        started = time.monotonic()
        for point in np.linspace(position, end, steps + 1)[1:]:
            position[:] = point
            await send(DIGITIZER_EVENT_POSITION)
            await asyncio.sleep(.018)
        segment["duration_ms"] = round((time.monotonic() - started) * 1000, 1)

    aligned = False
    try:
        trace["stage"] = "touch down"
        await send(DIGITIZER_EVENT_START)
        await asyncio.sleep(.10)
        if continuous:
            # Measured across 74 pickups at the calibrated native resolution.
            lifted = np.array([origin[0], LIFT_CENTER_Y])
            trace["lift_source"] = "calibrated"
        else:
            trace["stage"] = "pickup capture"
            pickup_frame = await capture()
            if tray_cells(pickup_frame, move.placement.piece_index).size:
                await asyncio.sleep(.15)
                pickup_frame = await capture()
            lifted = lifted_center(pickup_frame, move)
        destination, _ = footprint_geometry(move)
        desired_motion = destination - lifted
        if continuous:
            # Invert motion = travel * (1 + k * abs(travel)) independently per axis.
            initial_gain = (1 + np.sqrt(1 + 4 * MOVEMENT_CURVATURE * abs(desired_motion))) / 2
            trace["movement_curvature"] = MOVEMENT_CURVATURE
        distance = desired_motion / initial_gain + drag_offset(move)
        trace.update(lifted=lifted.tolist(), target=destination.tolist(),
                     initial_gain=initial_gain.tolist())
        print(f"Slot {move.placement.piece_index + 1} · initial finger travel {distance} px", flush=True)
        if stop.is_set():
            raise Pause("Stopped by operator")
        trace["stage"] = "initial drag"
        await travel(origin + distance, travel_steps(distance))
        for attempt in range(3):
            await asyncio.sleep(.10 if continuous else .20)
            trace["stage"] = "alignment capture"
            frame = await capture()
            if stop.is_set():
                raise Pause("Stopped by operator")
            try:
                error = displacement(frame, move)
            except Pause as error_reading:
                if continuous:
                    trace["alignment_skipped"] = str(error_reading)
                    aligned = True
                    break
                await asyncio.sleep(.15)
                error = displacement(await capture(), move)
            trace["segments"][-1]["error"] = error.tolist()
            if stop.is_set():
                raise Pause("Stopped by operator")
            print(f"Alignment {attempt + 1} · error (x, y) {error} px", flush=True)
            if continuous and np.max(abs(error)) >= BOARD_PITCH / 2 and np.max(
                    abs(error - LIFT_PITCH * np.rint(error / LIFT_PITCH))) <= 8:
                # A neighboring cell can match the lifted shape almost exactly.
                trace["suspect_alignment"] = error.tolist()
                trace["alignment_skipped"] = "Possible whole-cell false match"
                aligned = True
                break
            if np.max(abs(error)) <= RELEASE_TOLERANCE:
                aligned = True
                break
            if attempt < 2:
                # Estimate axis response only where the finger travelled far enough.
                travelled = position - origin
                gain = initial_gain.copy()
                np.divide(desired_motion + error, travelled, out=gain, where=abs(travelled) >= 100)
                correction = error / np.clip(gain, .8, 1.3)
                trace["stage"] = "correction"
                await travel(position - correction, 7)
        if not aligned:
            raise PlacementFailed("Could not align the piece")
    except BaseException as error:
        # Keep the original error even if the transport also fails during cleanup.
        try:
            if not isinstance(error, USB_ERRORS) and trace["segments"]:
                await travel(origin, 18)
                trace["return_attempted"] = True
        except Exception as cleanup:
            trace["return_error"] = type(cleanup).__name__
        try:
            await send(DIGITIZER_EVENT_END)
            trace["release"] = "cleanup"
        except Exception as cleanup:
            trace["release_error"] = type(cleanup).__name__
        raise
    trace["stage"] = "release"
    await send(DIGITIZER_EVENT_END)
    trace["release"] = "unconfirmed" if "alignment_skipped" in trace else "aligned"


async def settled(capture, expected, slot, trace):
    previous = False
    for _ in range(7):
        await asyncio.sleep(.20)
        frame = await capture()
        observed = read_board(frame)
        trace["board_differences"] = np.argwhere(observed != expected).tolist()
        matches = not trace["board_differences"]
        if slot is not None:
            matches = matches and not len(tray_cells(frame, slot))
        if previous and matches:
            return frame
        previous = matches
    raise Pause("Board or tray did not settle as predicted")


async def execute(serial, reference, request, stop, messages, progress):
    plan = await asyncio.to_thread(PlanningService(HeuristicSolver(HeuristicAgent())).plan, request)
    if len(plan.moves) != 3:
        raise Pause("Solver found no complete round")
    async with connect() as (current, rsd, capture):
        if serial != current:
            raise Pause("Phone changed since capture")
        async with IndigoHIDService(rsd) as hid:
            for index, move in enumerate(plan.moves):
                slot = move.placement.piece_index
                progress["stage"] = f"Move {index+1} preflight"
                before = await capture()
                if index == 0:
                    if cv2.absdiff(before, reference)[630:2090].mean() > 3:
                        raise Pause("Screen changed since review")
                elif not np.array_equal(read_board(before), move.state_before.board):
                    raise Pause("Board changed before pickup")
                origin = pickup(slot)
                if stop.is_set():
                    raise Pause("Stopped by operator")
                messages.put(("status", f"Move {index+1} of 3 · slot {slot+1}"))
                trace = {
                    "time": time.time(), "slot": slot + 1, "move": index + 1,
                    "cells": move.occupied_cells, "segments": [], "verified": False,
                }
                try:
                    progress["touch_started"] = True
                    await drag(hid, capture, move, origin, stop, trace)
                    trace["stage"] = "board verification"
                    frame = await settled(capture, move.state_after.board,
                                          slot if index < 2 else None, trace)
                    trace["verified"] = True
                except Exception as error:
                    progress["stage"] = f"Move {index+1} {trace.get('stage', 'drag')}"
                    trace["failure"] = failure_message(error)
                    raise
                finally:
                    save_trace(trace)
                messages.put(("frame", frame))
    return plan.final_state


async def scan(progress):
    async with connect() as (serial, _, capture):
        progress["stage"] = "Screen capture"
        frame = await capture()
        return serial, frame, list(read_tray(frame))


class Grid(tk.Canvas):
    def __init__(self, parent, size, step):
        super().__init__(parent, width=size*step, height=size*step, highlightthickness=0)
        self.step = step
        self.values = np.zeros((size, size), dtype=int)
        self.editable = False
        self.bind("<Button-1>", self.toggle)
        self.draw()

    def toggle(self, event):
        if self.editable:
            r, c = event.y // self.step, event.x // self.step
            if 0 <= r < len(self.values) and 0 <= c < len(self.values):
                self.values[r, c] = int(self.values[r, c] != 1)
                self.draw()

    def draw(self):
        self.delete("all")
        for (r, c), v in np.ndenumerate(self.values):
            x, y = c*self.step, r*self.step
            color = {-1: "#e39247", 0: "#233443", 1: "#59d5bc"}[v]
            self.create_rectangle(x, y, x+self.step, y+self.step, fill=color, outline="#101b26")


class Runner:
    def __init__(self, root):
        self.root = root
        root.title("Simulator · Confirmed grids")
        self.messages = Queue()
        self.stop = threading.Event()
        self.saved = None
        self.preview = ttk.Label(root, text="Capture a fresh tray", anchor="center")
        self.preview.grid(row=0, column=0, padx=14, pady=10)
        panel = ttk.Frame(root, padding=14)
        panel.grid(row=0, column=1)
        ttk.Label(panel, text="Board", font=("Helvetica", 18, "bold")).pack()
        self.board = Grid(panel, 8, 29)
        self.board.pack(pady=8)
        ttk.Label(panel, text="Click cells to correct. Orange cells need review.").pack()
        bank = ttk.Frame(panel)
        bank.pack(pady=12)
        self.pieces, self.labels = [], []
        for i, title in enumerate(("Left", "Middle", "Right")):
            label = ttk.Label(bank, text=title)
            label.grid(row=0, column=i)
            grid = Grid(bank, 5, 25)
            grid.grid(row=1, column=i, padx=5, pady=6)
            self.pieces.append(grid)
            self.labels.append(label)
        self.status = ttk.Label(panel, text="Open the simulator with three pieces.", wraplength=410)
        self.status.pack(pady=10)
        self.buttons = {}
        for name, command in [("Capture round", self.capture), ("Confirm pieces and place 3", self.place),
                              ("Stop", self.stop.set), ("Confirm final board", self.confirm),
                              ("Reset game state", self.reset)]:
            button = ttk.Button(panel, text=name, command=command)
            button.pack(fill="x", pady=2)
            self.buttons[name] = button
        self.mode("idle")
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(80, self.poll)

    def mode(self, phase):
        self.phase = phase
        enabled = {"idle": [0, 4], "edit": [0, 1, 4], "busy": [2], "review": [3]}[phase]
        for i, button in enumerate(self.buttons.values()):
            button.configure(state="normal" if i in enabled else "disabled")
        self.board.editable = phase in ("edit", "review")
        for grid in self.pieces:
            grid.editable = phase == "edit"

    def close(self):
        if self.phase == "busy":
            self.stop.set()
            self.status.configure(text="Stopping. Wait for release before closing.")
        else:
            self.root.destroy()

    def submit(self, operation, result):
        self.stop.clear()
        self.mode("busy")
        self.status.configure(text="Capturing…" if result == "scan" else "Planning and checking board…")

        def worker():
            try:
                task = run_operation(operation, self.stop, self.messages)
                value = asyncio.run(asyncio.wait_for(task, timeout=90))
                self.messages.put((result, value))
            except Exception as error:
                detail = failure_message(error)
                self.messages.put(("error", detail))
        threading.Thread(target=worker, daemon=True).start()

    def capture(self):
        self.submit(scan, "scan")

    def place(self):
        try:
            state = GameState(self.board.values)
            if self.saved and self.saved.board == state.board:
                state = self.saved
            request = RoundInput(state, tuple(g.values for g in self.pieces))
        except ValueError:
            self.status.configure(text="Resolve orange cells and enter three nonempty pieces.")
            return

        def place_round(progress):
            return execute(self.serial, self.reference, request, self.stop, self.messages, progress)

        self.submit(place_round, "done")

    def confirm(self):
        state = GameState(self.board.values)
        self.saved = self.final if state.board == self.final.board else state
        self.mode("idle")
        self.status.configure(text="Confirmed. Capture the next tray when ready.")

    def reset(self):
        self.saved = None
        self.mode("idle")
        self.status.configure(text="Score and streak reset. Capture a fresh round.")

    def show(self, frame):
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).resize((295, 640))
        self.photo = ImageTk.PhotoImage(image)
        self.preview.configure(image=self.photo)
        self.board.values[:] = read_board(frame)
        self.board.draw()

    def poll(self):
        try:
            while True:
                kind, value = self.messages.get_nowait()
                if kind == "scan":
                    self.serial, self.reference, tray = value
                    self.show(self.reference)
                    for i, (shape, score) in enumerate(tray):
                        grid = self.pieces[i]
                        grid.values.fill(0)
                        for r, row in enumerate(shape.split("/")):
                            for c, bit in enumerate(row):
                                grid.values[r, c] = int(bit)
                        grid.draw()
                        self.labels[i].configure(text=f"Slot {i+1} · {score:.2f}")
                    self.mode("edit")
                    self.status.configure(text="Review all three pieces and board before placing.")
                elif kind == "frame":
                    self.show(value)
                elif kind == "done":
                    self.final = value
                    self.mode("review")
                    self.status.configure(text="Three placements verified. Review the final board.")
                elif kind == "error":
                    self.mode("idle")
                    self.status.configure(text=f"{value}. Inspect phone before recapturing.")
                else:
                    self.status.configure(text=value)
        except Empty:
            pass
        self.root.after(80, self.poll)


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    root = tk.Tk()
    Runner(root)
    root.mainloop()
