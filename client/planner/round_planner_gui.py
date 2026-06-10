"""
round_planner_gui.py
====================

Tkinter GUI round planner for Block Blast, now gated by backend auth.

Features:
- Terminal login / re-login flow before the GUI opens
- Stored session restore and periodic backend validation
- Editable current board (8x8) via click-to-toggle cells
- Three piece editors (5x5) via click-to-toggle cells
- Three move previews (8x8), always ordered left->right as Move 1/2/3
- Submit button runs HeuristicAgent plan for the 3 input pieces
- Plan is applied to the current board for the next cycle
"""

from __future__ import annotations

import argparse
import json
import tkinter as tk
import time
import sys
from tkinter import messagebox
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np

# Allow direct script execution: python client/planner/round_planner_gui.py
if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from client.auth.backend_client import BackendAuthError
from client.auth.service import AuthService
from client.auth.session_store import SessionData
from client.core.board import Board
from client.core.game import STREAK_CLEAR_WINDOW, calculate_score
from client.vision.live_cv_bridge import LiveCVConfig, LiveCVPlanner
from client.engine.model import HeuristicAgent
from client.vision.piece_bank_detector import PieceBankDetectorConfig
from client.vision.stream_capture import CaptureConfig
from client.planner.piece_catalog import (
    PieceMeta,
    build_piece_catalog,
    footprint_from_grid,
    key_from_matrix,
)

PROFILE_MODES = ("auto", "safe", "balanced", "aggressive")
VALIDATION_INTERVAL_MS = 15 * 60 * 1000


@dataclass(frozen=True)
class RoundSnapshot:
    board: np.ndarray
    score: int
    streak: int
    moves_since_clear: int
    source_label: str


def parse_norm_roi_xyxy(raw: str) -> tuple[float, float, float, float]:
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 4:
        raise ValueError("ROI must be 4 comma-separated floats: x0,y0,x1,y1")
    vals = [float(p) for p in parts]
    x0, y0, x1, y1 = vals
    if not (0.0 <= x0 <= 1.0 and 0.0 <= y0 <= 1.0 and 0.0 <= x1 <= 1.0 and 0.0 <= y1 <= 1.0):
        raise ValueError("ROI values must be in [0,1].")
    if x1 <= x0 or y1 <= y0:
        raise ValueError("ROI must satisfy x1>x0 and y1>y0.")
    return x0, y0, x1, y1


def derive_norm_roi_from_approx_abs(
    window_xyxy: tuple[float, float, float, float],
    roi_xyxy: tuple[float, float, float, float],
    max_extent: float = 0.98,
) -> tuple[float, float, float, float]:
    wx0, wy0, wx1, wy1 = [float(v) for v in window_xyxy]
    rx0, ry0, rx1, ry1 = [float(v) for v in roi_xyxy]

    ww = max(1.0, wx1 - wx0)
    wh = max(1.0, wy1 - wy0)

    nx0 = (rx0 - wx0) / ww
    ny0 = (ry0 - wy0) / wh
    nx1 = (rx1 - wx0) / ww
    ny1 = (ry1 - wy0) / wh

    cx = 0.5 * (nx0 + nx1)
    cy = 0.5 * (ny0 + ny1)
    ex = abs(nx1 - nx0)
    ey = abs(ny1 - ny0)

    ex = float(np.clip(ex, 0.02, max_extent))
    ey = float(np.clip(ey, 0.02, max_extent))

    cx = float(np.clip(cx, ex * 0.5, 1.0 - ex * 0.5))
    cy = float(np.clip(cy, ey * 0.5, 1.0 - ey * 0.5))

    x0 = float(np.clip(cx - ex * 0.5, 0.0, 1.0))
    y0 = float(np.clip(cy - ey * 0.5, 0.0, 1.0))
    x1 = float(np.clip(cx + ex * 0.5, 0.0, 1.0))
    y1 = float(np.clip(cy + ey * 0.5, 0.0, 1.0))

    if x1 <= x0:
        x1 = min(1.0, x0 + 0.05)
    if y1 <= y0:
        y1 = min(1.0, y0 + 0.05)
    return x0, y0, x1, y1


def format_norm_roi_xyxy(roi: tuple[float, float, float, float]) -> str:
    return ",".join(f"{v:.4f}" for v in roi)


DEFAULT_WINDOW_APPROX_XYXY = (1028.0, 25.0, 1439.0, 899.0)
DEFAULT_BANK_ROI_APPROX_XYXY = (1054.0, 632.0, 1407.0, 736.0)
DEFAULT_BANK_ROI_NORM = derive_norm_roi_from_approx_abs(
    window_xyxy=DEFAULT_WINDOW_APPROX_XYXY,
    roi_xyxy=DEFAULT_BANK_ROI_APPROX_XYXY,
)

RUNTIME_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "runtime_config.json"
DEFAULT_RUNTIME_CONFIG = {
    "auth_api_base_url": "http://127.0.0.1:5000",
    "live_window_title_contains": "Movie Recording",
    "live_bank_roi_norm_xyxy": DEFAULT_BANK_ROI_NORM,
    "expected_cell_px": 20.0,
    "capture_target_fps": 20.0,
    "capture_window_refresh_sec": 1.0,
    "live_trigger_keybind": "<F8>",
}


def _parse_norm_roi_config_value(raw: object) -> tuple[float, float, float, float]:
    if isinstance(raw, str):
        return parse_norm_roi_xyxy(raw)
    if isinstance(raw, (list, tuple)) and len(raw) == 4:
        return parse_norm_roi_xyxy(",".join(str(v) for v in raw))
    raise ValueError("live_bank_roi_norm_xyxy must be 4 floats (list/tuple) or a comma-separated string.")


def load_runtime_config(path: Path = RUNTIME_CONFIG_PATH) -> dict:
    cfg = dict(DEFAULT_RUNTIME_CONFIG)
    cfg["live_bank_roi_norm_xyxy"] = tuple(DEFAULT_RUNTIME_CONFIG["live_bank_roi_norm_xyxy"])

    if not path.exists():
        return cfg

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Could not parse JSON from {path}: {exc}") from exc

    if not isinstance(raw, dict):
        raise RuntimeError(f"Runtime config at {path} must be a JSON object.")

    api_base_url = raw.get("auth_api_base_url")
    if api_base_url is not None:
        api_base_url = str(api_base_url).strip()
        if not api_base_url:
            raise RuntimeError("auth_api_base_url must be a non-empty string.")
        cfg["auth_api_base_url"] = api_base_url.rstrip("/")

    title = raw.get("live_window_title_contains")
    if title is not None:
        if not isinstance(title, str) or not title.strip():
            raise RuntimeError("live_window_title_contains must be a non-empty string.")
        cfg["live_window_title_contains"] = title.strip()

    roi_val = raw.get("live_bank_roi_norm_xyxy")
    if roi_val is not None:
        cfg["live_bank_roi_norm_xyxy"] = _parse_norm_roi_config_value(roi_val)

    for key in ("expected_cell_px", "capture_target_fps", "capture_window_refresh_sec"):
        if key not in raw:
            continue
        try:
            val = float(raw[key])
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"{key} must be numeric: {exc}") from exc
        if val <= 0:
            raise RuntimeError(f"{key} must be > 0.")
        cfg[key] = val

    trigger_key = raw.get("live_trigger_keybind")
    if trigger_key is not None:
        if not isinstance(trigger_key, str) or not trigger_key.strip():
            raise RuntimeError("live_trigger_keybind must be a non-empty string (e.g. '<F8>' or '<Return>').")
        trigger_norm = trigger_key.strip()
        if not (trigger_norm.startswith("<") and trigger_norm.endswith(">")):
            trigger_norm = f"<{trigger_norm}>"
        cfg["live_trigger_keybind"] = trigger_norm

    return cfg


class AuthDialog(tk.Toplevel):
    def __init__(self, parent: tk.Widget, auth_service: AuthService, note: Optional[str] = None):
        super().__init__(parent)
        self.auth_service = auth_service
        self.result: Optional[SessionData] = None
        self.cancelled = False

        self.title("Block Blast Login")
        self.resizable(False, False)
        self.transient(parent)
        self.grab_set()
        self.protocol("WM_DELETE_WINDOW", self._cancel)

        self.note_var = tk.StringVar(value=note or "Sign in to continue.")
        self.status_var = tk.StringVar(value="")
        self.email_var = tk.StringVar()
        self.password_var = tk.StringVar()
        self.activation_key_var = tk.StringVar()

        root = tk.Frame(self, padx=16, pady=16)
        root.pack(fill=tk.BOTH, expand=True)

        tk.Label(root, text="Block Blast Solver", font=("Helvetica", 14, "bold")).pack(anchor="w")
        tk.Label(root, textvariable=self.note_var, fg="#2a4d8f", justify="left", wraplength=360).pack(
            anchor="w",
            pady=(8, 12),
        )
        tk.Label(root, text=f"API: {auth_service.client.base_url}", fg="#555").pack(anchor="w")
        tk.Label(root, text=f"Device: {auth_service.device_label}", fg="#555").pack(anchor="w")
        tk.Label(root, text="This Mac will be bound to the account license.", fg="#555").pack(anchor="w", pady=(0, 12))

        form = tk.Frame(root)
        form.pack(fill=tk.X)
        tk.Label(form, text="Email").grid(row=0, column=0, sticky="w")
        email_entry = tk.Entry(form, textvariable=self.email_var, width=34)
        email_entry.grid(row=1, column=0, sticky="ew", pady=(2, 10))
        tk.Label(form, text="Password").grid(row=2, column=0, sticky="w")
        password_entry = tk.Entry(form, textvariable=self.password_var, show="*", width=34)
        password_entry.grid(row=3, column=0, sticky="ew", pady=(2, 10))
        tk.Label(form, text="Activation Key (paid setup only)").grid(row=4, column=0, sticky="w")
        activation_entry = tk.Entry(form, textvariable=self.activation_key_var, width=34)
        activation_entry.grid(row=5, column=0, sticky="ew", pady=(2, 10))
        form.columnconfigure(0, weight=1)

        tk.Label(root, textvariable=self.status_var, fg="#b00020", justify="left", wraplength=360).pack(
            anchor="w",
            pady=(0, 12),
        )

        buttons = tk.Frame(root)
        buttons.pack(fill=tk.X)
        tk.Button(buttons, text="Cancel", command=self._cancel).pack(side=tk.RIGHT)
        tk.Button(buttons, text="Start Trial", command=self._start_trial, width=12).pack(side=tk.RIGHT, padx=(0, 8))
        tk.Button(buttons, text="Activate Key", command=self._activate_license, width=12).pack(side=tk.RIGHT, padx=(0, 8))
        tk.Button(buttons, text="Log In", command=self._submit, width=12).pack(side=tk.RIGHT, padx=(0, 8))

        self.bind("<Return>", lambda _event: self._submit())
        self.bind("<Escape>", lambda _event: self._cancel())
        email_entry.focus_set()
        self.after(10, self._center_over_parent)

    def _center_over_parent(self) -> None:
        self.update_idletasks()
        parent = self.master
        if parent is None:
            return
        px = parent.winfo_rootx()
        py = parent.winfo_rooty()
        pw = parent.winfo_width()
        ph = parent.winfo_height()
        ww = self.winfo_width()
        wh = self.winfo_height()
        x = px + max(0, (pw - ww) // 2)
        y = py + max(0, (ph - wh) // 3)
        self.geometry(f"+{x}+{y}")

    def _credentials(self) -> Optional[tuple[str, str]]:
        email = self.email_var.get().strip()
        password = self.password_var.get()
        if not email or not password:
            self.status_var.set("Enter both email and password.")
            return None
        return email, password

    def _submit(self) -> None:
        credentials = self._credentials()
        if credentials is None:
            return
        email, password = credentials
        try:
            self.result = self.auth_service.login(email=email, password=password)
        except BackendAuthError as exc:
            self.password_var.set("")
            self.status_var.set(str(exc))
            return
        self.destroy()

    def _activate_license(self) -> None:
        credentials = self._credentials()
        if credentials is None:
            return
        email, password = credentials
        activation_key = self.activation_key_var.get().strip()
        if not activation_key:
            self.status_var.set("Enter the activation key from your purchase.")
            return
        try:
            self.result = self.auth_service.register_and_login(
                email=email,
                password=password,
                activation_key=activation_key,
            )
        except BackendAuthError as exc:
            self.password_var.set("")
            self.status_var.set(str(exc))
            return
        self.destroy()

    def _start_trial(self) -> None:
        credentials = self._credentials()
        if credentials is None:
            return
        email, password = credentials
        try:
            self.result = self.auth_service.start_trial(email=email, password=password)
        except BackendAuthError as exc:
            self.password_var.set("")
            self.status_var.set(str(exc))
            return
        self.destroy()

    def _cancel(self) -> None:
        self.cancelled = True
        self.destroy()


class ToggleGrid(tk.Canvas):
    def __init__(
        self,
        parent: tk.Widget,
        rows: int,
        cols: int,
        cell: int = 24,
        editable: bool = True,
        **kwargs,
    ):
        super().__init__(
            parent,
            width=cols * cell + 1,
            height=rows * cell + 1,
            bg="white",
            highlightthickness=1,
            highlightbackground="#777",
            **kwargs,
        )
        self.rows = rows
        self.cols = cols
        self.cell = cell
        self.editable = editable
        self.grid_data = np.zeros((rows, cols), dtype=np.int8)
        self._fill_colors = {
            0: "#ffffff",
            1: "#2b2b2b",
            2: "#ffd54f",
        }
        self._drag_active = False
        self._drag_seen: set[tuple[int, int]] = set()
        self._draw()
        if editable:
            self.bind("<ButtonPress-1>", self._on_press)
            self.bind("<B1-Motion>", self._on_drag)
            self.bind("<ButtonRelease-1>", self._on_release)

    def _draw(self) -> None:
        self.delete("all")
        for r in range(self.rows):
            for c in range(self.cols):
                x0 = c * self.cell
                y0 = r * self.cell
                x1 = x0 + self.cell
                y1 = y0 + self.cell
                fill = self._fill_colors.get(int(self.grid_data[r, c]), "#2b2b2b")
                self.create_rectangle(x0, y0, x1, y1, fill=fill, outline="#b0b0b0")

    def _cell_from_event(self, event: tk.Event) -> Optional[tuple[int, int]]:
        c = event.x // self.cell
        r = event.y // self.cell
        if 0 <= r < self.rows and 0 <= c < self.cols:
            return int(r), int(c)
        return None

    def _toggle_cell_once(self, r: int, c: int) -> None:
        if (r, c) in self._drag_seen:
            return
        self._drag_seen.add((r, c))
        self.grid_data[r, c] = 0 if self.grid_data[r, c] else 1
        self._draw()

    def _on_press(self, event: tk.Event) -> None:
        if not self.editable:
            return
        self._drag_active = True
        self._drag_seen.clear()
        rc = self._cell_from_event(event)
        if rc is None:
            return
        self._toggle_cell_once(*rc)

    def _on_drag(self, event: tk.Event) -> None:
        if not self.editable or not self._drag_active:
            return
        rc = self._cell_from_event(event)
        if rc is None:
            return
        self._toggle_cell_once(*rc)

    def _on_release(self, event: tk.Event) -> None:
        if not self.editable:
            return
        self._drag_active = False
        self._drag_seen.clear()

    def set_data(self, arr: np.ndarray) -> None:
        if arr.shape != self.grid_data.shape:
            raise ValueError("Shape mismatch in set_data.")
        self.grid_data = arr.astype(np.int8)
        self._draw()

    def clear(self) -> None:
        self.grid_data[:, :] = 0
        self._draw()

    def get_data(self) -> np.ndarray:
        return self.grid_data.copy()


class PiecePanel(tk.Frame):
    def __init__(self, parent: tk.Widget, idx: int):
        super().__init__(parent, bd=1, relief=tk.GROOVE, padx=6, pady=6)
        self.idx = idx
        tk.Label(self, text=f"Piece {idx + 1} Input (5x5)", font=("Helvetica", 10, "bold")).pack(pady=(0, 4))
        self.editor = ToggleGrid(self, rows=5, cols=5, cell=18, editable=True)
        self.editor.pack()

    def clear(self) -> None:
        self.editor.clear()


class MovePreviewPanel(tk.Frame):
    def __init__(self, parent: tk.Widget, move_no: int):
        super().__init__(parent, bd=1, relief=tk.GROOVE, padx=6, pady=6)
        self.move_no = move_no
        self.title_var = tk.StringVar(value=f"Move {move_no}")
        self.piece_var = tk.StringVar(value="piece: -")

        tk.Label(self, textvariable=self.title_var, font=("Helvetica", 11, "bold")).pack()
        tk.Label(self, textvariable=self.piece_var, font=("Helvetica", 9)).pack(pady=(0, 4))
        self.preview = ToggleGrid(self, rows=8, cols=8, cell=12, editable=False)
        self.preview.pack()

    def reset(self) -> None:
        self.piece_var.set("piece: -")
        self.preview.clear()

    def set_piece_info(self, label: str) -> None:
        self.piece_var.set(label)


class PlannerGUI(tk.Tk):
    def __init__(self, profile_mode: str, auth_service: AuthService, session: Optional[SessionData] = None):
        super().__init__()
        self.title("Block Blast Round Planner")
        self.resizable(True, True)
        if profile_mode not in PROFILE_MODES:
            raise ValueError(f"Invalid profile mode '{profile_mode}'. Expected one of: {', '.join(PROFILE_MODES)}")
        self.profile_mode = profile_mode

        _, self.by_key = build_piece_catalog()
        self.agent = HeuristicAgent()
        self.board = Board()
        self.score = 0
        self.streak = 0
        self.moves_since_clear = STREAK_CLEAR_WINDOW
        self.last_round_snapshot: Optional[RoundSnapshot] = None

        self.timer_total_seconds = 6 * 60
        self.timer_remaining_seconds = self.timer_total_seconds
        self.timer_running = False
        self.timer_job: Optional[str] = None
        self.timer_end_monotonic: Optional[float] = None
        self.live_planner: Optional[LiveCVPlanner] = None
        self.validation_job: Optional[str] = None
        self.session: Optional[SessionData] = session
        self.reauth_required = False
        self.reauth_message = ""

        try:
            self.runtime_config = load_runtime_config()
        except Exception as exc:  # noqa: BLE001
            self.runtime_config = dict(DEFAULT_RUNTIME_CONFIG)
            self.runtime_config["live_bank_roi_norm_xyxy"] = tuple(DEFAULT_RUNTIME_CONFIG["live_bank_roi_norm_xyxy"])
            messagebox.showwarning(
                "Runtime Config",
                f"Failed to load {RUNTIME_CONFIG_PATH.name}; using defaults.\n\n{exc}",
            )

        self.auth_service = auth_service

        self.live_window_title_var = tk.StringVar(value=str(self.runtime_config["live_window_title_contains"]))
        self.live_bank_roi_var = tk.StringVar(
            value=format_norm_roi_xyxy(tuple(self.runtime_config["live_bank_roi_norm_xyxy"]))
        )
        self.live_status_var = tk.StringVar(value="Live stream: detached")
        self.live_expected_cell_px = float(self.runtime_config["expected_cell_px"])
        self.live_capture_target_fps = float(self.runtime_config["capture_target_fps"])
        self.live_capture_window_refresh_sec = float(self.runtime_config["capture_window_refresh_sec"])
        self.live_trigger_keybind = str(self.runtime_config["live_trigger_keybind"])

        self.status_var = tk.StringVar(value="Authenticating...")
        self.score_var = tk.StringVar(value="Score: 0   Streak: 0")
        self.timer_var = tk.StringVar(value=f"Time: {self._format_seconds(self.timer_remaining_seconds)}")
        self.profile_var = tk.StringVar(value="Profile: -")
        self.auth_var = tk.StringVar(value="Not signed in")

        self._build_layout()
        self._sync_board_view()
        self._refresh_profile_label()
        self.live_status_var.set(f"Live stream: detached (config={RUNTIME_CONFIG_PATH.name})")
        self.bind_all(self.live_trigger_keybind, self._on_live_trigger)
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.withdraw()

        if session is not None:
            self._set_session(session)
            self.deiconify()
        else:
            self._prompt_for_login()

    def _build_layout(self) -> None:
        root = tk.Frame(self, padx=8, pady=8)
        root.pack()

        top = tk.Frame(root)
        top.pack(fill=tk.X)
        top_left = tk.Frame(top)
        top_left.pack(side=tk.LEFT, fill=tk.X, expand=True)
        tk.Label(top_left, textvariable=self.score_var, font=("Helvetica", 11, "bold")).pack(side=tk.LEFT)
        tk.Label(
            top_left,
            textvariable=self.status_var,
            fg="#2a4d8f",
            justify="left",
            wraplength=430,
        ).pack(side=tk.LEFT, padx=10)

        top_right = tk.Frame(top)
        top_right.pack(side=tk.RIGHT)
        tk.Label(top_right, textvariable=self.auth_var, font=("Helvetica", 9), fg="#444").pack(side=tk.RIGHT, padx=(0, 10))
        tk.Button(top_right, text="Logout", command=self._logout).pack(side=tk.RIGHT, padx=(0, 10))
        self.start_timer_btn = tk.Button(top_right, text="Start timer", command=self._start_timer)
        self.start_timer_btn.pack(side=tk.RIGHT)
        tk.Label(top_right, textvariable=self.timer_var, font=("Helvetica", 11, "bold")).pack(side=tk.RIGHT, padx=(0, 10))
        tk.Label(top_right, textvariable=self.profile_var, font=("Helvetica", 10)).pack(side=tk.RIGHT, padx=(0, 10))

        middle = tk.Frame(root)
        middle.pack(pady=(6, 8))

        left = tk.Frame(middle, bd=1, relief=tk.GROOVE, padx=8, pady=8)
        left.pack(side=tk.LEFT, padx=(0, 8))
        tk.Label(left, text="Current Board (8x8)", font=("Helvetica", 10, "bold")).pack()
        self.board_view = ToggleGrid(left, rows=8, cols=8, cell=20, editable=True)
        self.board_view.pack(pady=6)

        buttons = tk.Frame(left)
        buttons.pack(pady=(2, 0))
        tk.Button(buttons, text="Clear Board", command=self._clear_board).pack(side=tk.LEFT, padx=4)
        tk.Button(buttons, text="Reset Round Inputs", command=self._clear_piece_inputs).pack(side=tk.LEFT, padx=4)

        right = tk.Frame(middle)
        right.pack(side=tk.LEFT)

        tk.Label(right, text="Move Previews (left -> right execution order)", font=("Helvetica", 10, "bold")).pack(anchor="w")
        previews_row = tk.Frame(right)
        previews_row.pack(pady=(4, 10))
        self.move_panels = [MovePreviewPanel(previews_row, i + 1) for i in range(3)]
        for p in self.move_panels:
            p.pack(side=tk.LEFT, padx=4)

        tk.Label(right, text="Piece Inputs", font=("Helvetica", 10, "bold")).pack(anchor="w")
        editors_row = tk.Frame(right)
        editors_row.pack(pady=(4, 0))
        self.panels = [PiecePanel(editors_row, i) for i in range(3)]
        for p in self.panels:
            p.pack(side=tk.LEFT, padx=4)

        bottom = tk.Frame(root)
        bottom.pack(fill=tk.X)
        tk.Button(bottom, text="Submit", width=18, command=self._submit).pack(side=tk.LEFT)
        self.undo_cycle_btn = tk.Button(
            bottom,
            text="Undo Last Cycle",
            width=18,
            command=self._undo_last_cycle,
            state=tk.DISABLED,
        )
        self.undo_cycle_btn.pack(side=tk.LEFT, padx=8)
        tk.Button(bottom, text="Undo Board Sync", width=18, command=self._sync_board_view).pack(side=tk.LEFT, padx=8)

        live = tk.Frame(root, bd=1, relief=tk.GROOVE, padx=6, pady=6)
        live.pack(fill=tk.X, pady=(8, 0))
        tk.Label(live, text="Live CV Stream", font=("Helvetica", 10, "bold")).grid(row=0, column=0, sticky="w")
        tk.Label(
            live,
            textvariable=self.live_status_var,
            fg="#1f5e9f",
            justify="left",
            wraplength=540,
        ).grid(row=0, column=1, columnspan=5, sticky="w", padx=(8, 0))

        tk.Label(live, text="Window title contains:").grid(row=1, column=0, sticky="w", pady=(6, 0))
        tk.Entry(live, textvariable=self.live_window_title_var, width=22).grid(row=1, column=1, sticky="w", pady=(6, 0))
        tk.Label(live, text="Bank ROI norm x0,y0,x1,y1:").grid(row=1, column=2, sticky="w", padx=(10, 0), pady=(6, 0))
        tk.Entry(live, textvariable=self.live_bank_roi_var, width=18).grid(row=1, column=3, sticky="w", pady=(6, 0))
        tk.Button(live, text="Attach Stream", command=self._attach_live_stream).grid(row=1, column=4, padx=(10, 0), pady=(6, 0))
        tk.Button(live, text="Detach", command=self._detach_live_stream).grid(row=1, column=5, padx=(6, 0), pady=(6, 0))
        tk.Button(live, text=f"Run Cycle ({self.live_trigger_keybind})", command=self._on_live_trigger).grid(
            row=1, column=6, padx=(6, 0), pady=(6, 0)
        )
        tk.Label(
            live,
            text=f"Press {self.live_trigger_keybind}: capture -> detect -> evaluate -> display",
            fg="#555",
        ).grid(row=2, column=0, columnspan=7, sticky="w", pady=(6, 0))

    def _set_session(self, session: SessionData) -> None:
        self.session = session
        self.reauth_required = False
        self.reauth_message = ""
        license_label = session.license_type or "license"
        if session.license_expires_at:
            license_label = f"{license_label} until {session.license_expires_at[:16]}"
        self.auth_var.set(f"{session.email}  |  {license_label}")
        self.status_var.set("Authenticated. Draw board/pieces, then click Submit.")
        self._schedule_validation()

    def _prompt_for_login(self, note: Optional[str] = None) -> None:
        self.withdraw()
        dialog = AuthDialog(self, self.auth_service, note=note)
        self.wait_window(dialog)
        if dialog.cancelled or dialog.result is None:
            self._on_close()
            return
        self._set_session(dialog.result)
        self.deiconify()
        self.lift()
        self.focus_force()

    def _schedule_validation(self) -> None:
        if self.validation_job is not None:
            self.after_cancel(self.validation_job)
        interval_seconds = VALIDATION_INTERVAL_MS // 1000
        if self.session is not None:
            interval_seconds = max(60, int(self.session.heartbeat_interval_seconds or interval_seconds))
        self.validation_job = self.after(interval_seconds * 1000, self._validate_session)

    def _validate_session(self) -> None:
        self.validation_job = None
        if self.session is None:
            return
        refreshed = self.auth_service.validate_session(self.session)
        if refreshed is None:
            self.auth_service.logout()
            self.session = None
            self.auth_var.set("Not signed in")
            self.status_var.set("Session expired. Please sign in again.")
            self._detach_live_stream()
            self._prompt_for_login("Session Expired: Please Log In Again")
            return
        self._set_session(refreshed)

    def _logout(self) -> None:
        self._cancel_validation_job()
        self.auth_service.logout()
        self.session = None
        self.auth_var.set("Not signed in")
        self._detach_live_stream()
        self.status_var.set("Signed out.")
        self._prompt_for_login("Signed Out: Please Log In Again")

    def _cancel_validation_job(self) -> None:
        if self.validation_job is not None:
            self.after_cancel(self.validation_job)
            self.validation_job = None

    def _clear_board(self) -> None:
        self.board = Board()
        self._sync_board_view()
        self.status_var.set("Board cleared.")

    def _clear_piece_inputs(self) -> None:
        for p in self.panels:
            p.clear()
        for p in self.move_panels:
            p.reset()
        self.status_var.set("Piece inputs cleared.")

    def _set_undo_available(self, enabled: bool) -> None:
        state = tk.NORMAL if enabled else tk.DISABLED
        if hasattr(self, "undo_cycle_btn"):
            self.undo_cycle_btn.configure(state=state)

    def _undo_last_cycle(self) -> None:
        snap = self.last_round_snapshot
        if snap is None:
            self.status_var.set("No cycle to undo.")
            return

        self.board = Board(snap.board.copy())
        self.score = int(snap.score)
        self.streak = int(snap.streak)
        self.moves_since_clear = int(snap.moves_since_clear)
        for p in self.move_panels:
            p.reset()
        self._sync_board_view()
        self.last_round_snapshot = None
        self._set_undo_available(False)
        self.status_var.set(f"Undid last cycle ({snap.source_label}).")

    def _sync_board_view(self) -> None:
        self.board_view.set_data(self.board.board)
        self.score_var.set(f"Score: {self.score}   Streak: {self.streak}")
        self._refresh_profile_label()

    @staticmethod
    def _format_seconds(seconds: int) -> str:
        mm = max(0, int(seconds)) // 60
        ss = max(0, int(seconds)) % 60
        return f"{mm:02d}:{ss:02d}"

    def _active_profile(self) -> str:
        if self.profile_mode != "auto":
            return self.profile_mode
        remaining = self._current_remaining_seconds()
        if (not self.timer_running) and remaining == self.timer_total_seconds:
            return "balanced"
        if remaining <= 120:
            return "aggressive"
        if remaining <= 240:
            return "balanced"
        return "safe"

    def _refresh_profile_label(self) -> str:
        self.timer_remaining_seconds = self._current_remaining_seconds()
        self.timer_var.set(f"Time: {self._format_seconds(self.timer_remaining_seconds)}")
        profile = self._active_profile()
        suffix = " (forced)" if self.profile_mode != "auto" else ""
        self.profile_var.set(f"Profile: {profile}{suffix}")
        return profile

    def _current_remaining_seconds(self) -> int:
        if self.timer_running and self.timer_end_monotonic is not None:
            remaining = max(0, int(self.timer_end_monotonic - time.monotonic() + 0.999))
            self.timer_remaining_seconds = remaining
            if remaining <= 0:
                self.timer_running = False
                self.timer_end_monotonic = None
            return remaining
        return self.timer_remaining_seconds

    def _cancel_timer_job(self) -> None:
        if self.timer_job is not None:
            self.after_cancel(self.timer_job)
            self.timer_job = None

    def _start_timer(self) -> None:
        self._cancel_timer_job()
        self.timer_remaining_seconds = self.timer_total_seconds
        self.timer_running = True
        self.timer_end_monotonic = time.monotonic() + self.timer_total_seconds
        self._refresh_profile_label()
        if self.profile_mode == "auto":
            self.status_var.set("Timer started (6:00). Profile auto-switches by time left.")
        else:
            self.status_var.set(f"Timer started (6:00). Profile is forced to {self.profile_mode}.")
        self.timer_job = self.after(1000, self._timer_tick)

    def _timer_tick(self) -> None:
        if not self.timer_running:
            self.timer_job = None
            return

        self.timer_remaining_seconds = self._current_remaining_seconds()
        self.timer_var.set(f"Time: {self._format_seconds(self.timer_remaining_seconds)}")
        self._refresh_profile_label()

        if self.timer_remaining_seconds <= 0:
            self.timer_running = False
            self.timer_end_monotonic = None
            self.timer_job = None
            self.status_var.set("Timer ended. Planner now uses aggressive profile.")
            return

        self.timer_job = self.after(1000, self._timer_tick)

    def _resolve_pieces(self) -> Optional[List[PieceMeta]]:
        chosen: List[PieceMeta] = []
        for i, panel in enumerate(self.panels, start=1):
            fp = footprint_from_grid(panel.editor.get_data())
            if fp is None:
                messagebox.showerror("Invalid piece", f"Piece {i} is empty.")
                return None
            key = key_from_matrix(fp)
            matches = self.by_key.get(key, [])
            if not matches:
                messagebox.showerror("Unknown shape", f"Piece {i} shape '{key}' is not in the catalog.")
                return None
            chosen.append(matches[0])
        return chosen

    def _paint_preview(self, panel: MovePreviewPanel, piece: np.ndarray, row: int, col: int) -> None:
        arr = self.board.board.copy()
        cells, _, _ = Board.get_footprint(piece)
        for dr, dc in cells:
            rr = row + int(dr)
            cc = col + int(dc)
            if 0 <= rr < 8 and 0 <= cc < 8:
                arr[rr, cc] = 2
        panel.preview.set_data(arr)

    def _attach_live_stream(self) -> None:
        title = self.live_window_title_var.get().strip()
        if not title:
            messagebox.showerror("Live Stream", "Window title cannot be empty.")
            return

        try:
            roi = parse_norm_roi_xyxy(self.live_bank_roi_var.get().strip())
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Live Stream", f"Invalid ROI: {exc}")
            return

        self._detach_live_stream()
        try:
            cfg = LiveCVConfig(
                capture=CaptureConfig(
                    window_title_contains=title,
                    target_fps=self.live_capture_target_fps,
                    window_refresh_sec=self.live_capture_window_refresh_sec,
                ),
                detector=PieceBankDetectorConfig(
                    bank_roi_norm_xyxy=roi,
                    debug_visuals=False,
                    expected_cell_px=self.live_expected_cell_px,
                ),
            )
            self.live_planner = LiveCVPlanner(config=cfg, agent=self.agent)
            self.live_planner.start()
            self.live_status_var.set(
                f"Live stream: attached (title~'{title}', roi={format_norm_roi_xyxy(roi)})"
            )
            self.status_var.set(
                f"Live capture attached. Press {self.live_trigger_keybind} to capture/recognize/evaluate."
            )
        except Exception as exc:  # noqa: BLE001
            self.live_planner = None
            messagebox.showerror("Live Stream", f"Failed to attach stream: {exc}")

    def _detach_live_stream(self) -> None:
        if self.live_planner is not None:
            try:
                self.live_planner.stop()
            except Exception:  # noqa: BLE001
                pass
        self.live_planner = None
        self.live_status_var.set("Live stream: detached")

    def _on_live_trigger(self, event=None) -> None:  # noqa: ANN001
        if self.live_planner is None:
            return

        self.board = Board(self.board_view.get_data())
        active_profile = self._refresh_profile_label()
        try:
            result = self.live_planner.process_once(
                self.board,
                streak=self.streak,
                moves_since_clear=self.moves_since_clear,
                profile=active_profile,
            )
        except Exception as exc:  # noqa: BLE001
            self.status_var.set(f"Live cycle failed: {exc}")
            return

        resolved: List[PieceMeta] = []
        for i, det in enumerate(result.detection.pieces):
            self.panels[i].editor.set_data(det.piece_array_5x5.astype(np.int8))
            display_name = det.name or f"UNKNOWN_P{i + 1}"
            meta = PieceMeta(
                name=display_name,
                piece=det.piece_array_5x5.astype(np.int8),
                key=det.key or "",
                height=int(det.tight_matrix.shape[0]),
                width=int(det.tight_matrix.shape[1]),
                cells=int(det.tight_matrix.sum()),
            )
            resolved.append(meta)

        self._run_round(
            resolved=resolved,
            active_profile=active_profile,
            source_label=f"cv {result.total_ms:.0f}ms",
            clear_inputs=False,
        )

    def _run_round(
        self,
        resolved: List[PieceMeta],
        active_profile: str,
        source_label: str,
        clear_inputs: bool = True,
    ) -> None:
        pre_round_snapshot = RoundSnapshot(
            board=self.board.board.copy(),
            score=int(self.score),
            streak=int(self.streak),
            moves_since_clear=int(self.moves_since_clear),
            source_label=source_label,
        )

        piece_bank = [m.piece.copy() for m in resolved]
        used = [False, False, False]

        if self.board.is_game_over(piece_bank):
            self.status_var.set("No valid move exists for this 3-piece set.")
            for p in self.move_panels:
                p.reset()
            return

        plan = self.agent.best_plan(
            self.board,
            piece_bank,
            used,
            self.streak,
            moves_since_clear=self.moves_since_clear,
            profile=active_profile,
        )
        if not plan:
            self.status_var.set("Agent could not find a valid plan.")
            for p in self.move_panels:
                p.reset()
            return

        for p in self.move_panels:
            p.reset()

        lines_out: List[str] = []
        for move_no, (piece_idx, row, col) in enumerate(plan, start=1):
            panel = self.move_panels[move_no - 1]
            piece = piece_bank[piece_idx]
            valid = self.board.valid_moves(piece)
            if (row, col) not in valid:
                self.status_var.set(f"Move {move_no} became invalid; stopped.")
                break

            panel.set_piece_info(f"piece: P{piece_idx + 1} ({resolved[piece_idx].name})")
            self._paint_preview(panel, piece, row, col)

            cells, _, _ = Board.get_footprint(piece)
            lines = self.board.apply_move(piece, row, col)
            pts, self.streak, self.moves_since_clear = calculate_score(
                len(cells),
                lines,
                self.streak,
                self.moves_since_clear,
            )
            self.score += pts

            lines_out.append(f"Move {move_no}: (P{piece_idx + 1}), ({row + 1}, {col + 1})")

        if lines_out and clear_inputs:
            for p in self.panels:
                p.clear()

        self._sync_board_view()
        if lines_out:
            self.last_round_snapshot = pre_round_snapshot
            self._set_undo_available(True)
            self.status_var.set(f"{source_label} | profile={active_profile} | " + " | ".join(lines_out))
        else:
            self.status_var.set("No moves applied.")

    def _submit(self) -> None:
        self.board = Board(self.board_view.get_data())

        resolved = self._resolve_pieces()
        if resolved is None:
            return

        active_profile = self._refresh_profile_label()
        self._run_round(resolved=resolved, active_profile=active_profile, source_label="manual", clear_inputs=True)

    def _on_close(self) -> None:
        self.reauth_required = False
        self._cancel_validation_job()
        self._cancel_timer_job()
        self._detach_live_stream()
        self.destroy()


def main() -> None:
    parser = argparse.ArgumentParser(description="Block Blast round planner GUI")
    parser.add_argument(
        "--profile",
        choices=PROFILE_MODES,
        default="auto",
        help="Planning profile mode: auto (timer-based) or force one profile.",
    )
    args = parser.parse_args()
    try:
        runtime_config = load_runtime_config()
    except Exception:
        runtime_config = dict(DEFAULT_RUNTIME_CONFIG)
        runtime_config["live_bank_roi_norm_xyxy"] = tuple(DEFAULT_RUNTIME_CONFIG["live_bank_roi_norm_xyxy"])
    auth_service = AuthService(base_url=str(runtime_config["auth_api_base_url"]))
    try:
        session = auth_service.restore_session()
    except Exception:
        session = None
    app = PlannerGUI(profile_mode=args.profile, auth_service=auth_service, session=session)
    app.mainloop()


if __name__ == "__main__":
    main()
