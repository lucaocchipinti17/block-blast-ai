from __future__ import annotations

import platform
import re
import subprocess
import uuid


def _run_command(*args: str) -> str:
    try:
        result = subprocess.run(
            args,
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception:
        return ""
    return result.stdout.strip()


def _macos_hwid() -> str:
    ioreg = _run_command("ioreg", "-rd1", "-c", "IOPlatformExpertDevice")
    if ioreg:
        for key in ("IOPlatformUUID", "IOPlatformSerialNumber"):
            match = re.search(rf'"{key}" = "([^"]+)"', ioreg)
            if match:
                return match.group(1).strip()

    serial = _run_command("system_profiler", "SPHardwareDataType")
    match = re.search(r"Serial Number \(system\):\s*(.+)", serial)
    if match:
        return match.group(1).strip()
    return ""


def get_hwid() -> str:
    """
    Return a stable machine identifier string.

    The backend hashes this value before storage. We prefer native macOS
    identifiers and fall back to a host-derived value if needed.
    """
    system = platform.system()
    if system == "Darwin":
        value = _macos_hwid()
        if value:
            return value

    node = platform.node().strip()
    mac_addr = f"{uuid.getnode():012x}"
    fallback = "|".join(part for part in (system, node, mac_addr) if part)
    return fallback or "unknown-device"

