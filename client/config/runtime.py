import json
from pathlib import Path

import numpy as np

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
    "auth_mode": "http",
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

    mode = raw.get("auth_mode", "http")
    if mode not in ("http", "offline"):
        raise RuntimeError("Unknown auth_mode")
    cfg["auth_mode"] = mode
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
