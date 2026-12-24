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
    GameState, Grid, HeuristicAgent, HeuristicSolver, IndigoHIDService, Pause,
    PlanningService, RoundInput, connect, drag, failure_message, pickup, read_board,
    read_tray, run_operation, save_trace, tray_cells,
)


def piece_grid(pattern):
    grid = np.zeros((5, 5), dtype=np.int8)
    for row, bits in enumerate(pattern.split("/")):
        grid[row, :len(bits)] = list(bits)
    return grid


async def observe(capture, stop, messages, expected=None, used_slot=None):
    """Reuse the final verification frame as the next round's input."""
    for attempt in range(12):
        if stop.is_set():
            raise Pause("Stopped")
        if attempt:
            await asyncio.sleep(.12)
        frame = await capture()
        board = read_board(frame)
        if np.any(board < 0) or (expected is not None and not np.array_equal(board, expected)):
            continue
        if used_slot is not None:
            if len(tray_cells(frame, used_slot)):
                continue
            messages.put(("board", (frame, board, used_slot)))
            return board, None
        tray = list(read_tray(frame))
        if len(tray) == 3 and all(shape for shape, _ in tray):
            pieces = tuple(piece_grid(shape) for shape, _ in tray)
            messages.put(("round", (frame, board, pieces)))
            return board, pieces
    messages.put(("board", (frame, board, None)))
    if expected is not None and not np.array_equal(board, expected):
        raise Pause("Board differs from the planned result")
    raise Pause("Waiting for a full tray or settled board timed out")


async def play(capture, hid, stop, messages, progress):
    planner = PlanningService(HeuristicSolver(HeuristicAgent()))
    progress["stage"] = "Initial capture"
    board, pieces = await observe(capture, stop, messages)
    state = GameState(board)
    rounds = 0
    while not stop.is_set():
        rounds += 1
        progress["stage"] = f"Round {rounds} planning"
        messages.put(("status", progress["stage"]))
        plan = await asyncio.to_thread(planner.plan, RoundInput(state, pieces))
        if not plan.moves:
            raise Pause("No legal move")
        for index, move in enumerate(plan.moves):
            if stop.is_set():
                return
            slot = move.placement.piece_index
            label = f"Round {rounds} · move {index+1} · slot {slot+1}"
            messages.put(("status", label))
            trace = {"time": time.time(), "slot": slot + 1, "move": index + 1,
                     "cells": move.occupied_cells, "segments": [], "verified": False,
                     "mode": "continuous"}
            try:
                progress["touch_started"] = True
                async with asyncio.timeout(25):
                    await drag(hid, capture, move, pickup(slot), stop, trace, continuous=True)
                    trace["stage"] = "board verification"
                    await asyncio.sleep(.12)
                    _, next_tray = await observe(capture, stop, messages, move.state_after.board,
                                                 None if index == 2 else slot)
                trace["verified"] = True
                state = move.state_after
                if next_tray is not None:
                    pieces = next_tray
            except Exception as error:
                progress["stage"] = f"{label} · {trace.get('stage', 'pickup')}"
                trace["failure"] = failure_message(error)
                raise
            finally:
                save_trace(trace)
        if len(plan.moves) < 3:
            raise Pause("No remaining legal move")


async def session(progress, stop, messages):
    async with connect() as (_, rsd, capture):
        async with IndigoHIDService(rsd) as hid:
            await play(capture, hid, stop, messages, progress)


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
        ttk.Label(panel, text="Board", font=("Helvetica", 18, "bold")).pack()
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
        self.status = ttk.Label(panel, text="Ready · Open a full tray in the simulator", wraplength=400)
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
        async def operation(progress):
            await session(progress, self.stop, self.messages)
        result = "Stopped"
        try:
            asyncio.run(run_operation(operation, self.stop, self.messages))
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
