"""USB-only Indigo experiment with independent Safari touch receipts."""
import argparse
import os
import asyncio
import json
import logging
import math
import platform
import secrets
import time
from http.server import BaseHTTPRequestHandler
from socketserver import TCPServer
from importlib.metadata import version
from pathlib import Path
from queue import Empty, Queue
from threading import Thread

import psutil
from pymobiledevice3.lockdown import create_using_usbmux
from pymobiledevice3.remote.core_device.device_info import DeviceInfoService, select_display
from pymobiledevice3.remote.core_device.hid_service import IndigoHIDService, touch_session
from pymobiledevice3.remote.userspace_tunnel import UserspaceRsdTunnel
from pymobiledevice3.services.mobile_image_mounter import PersonalizedImageMounter
from pymobiledevice3.services.springboard import SpringBoardServicesService
from pymobiledevice3.usbmux import list_devices


class ExperimentError(Exception):
    pass


def report(**fields):
    print(json.dumps(fields), flush=True)


class MissingUSBDevice(ExperimentError):
    pass


async def discover():
    started = time.perf_counter()
    devices = [device for device in await list_devices() if device.is_usb]
    report(usb_count=len(devices), discovery_ms=(time.perf_counter() - started) * 1000)
    if not devices:
        raise MissingUSBDevice("No iPhone detected over USB. Reconnect and unlock the phone")
    if len(devices) != 1:
        raise ExperimentError("Connect exactly one authorized iPhone over USB")
    return devices[0].serial


async def inspect_device(serial):
    started = time.perf_counter()
    lockdown = await create_using_usbmux(serial=serial, autopair=False, connection_type="USB")
    async with lockdown as phone:
        if not phone.paired or not (phone.product_type or "").startswith("iPhone"):
            raise ExperimentError("A previously trusted iPhone is required")
        report(trusted_session_ms=(time.perf_counter() - started) * 1000,
               model=phone.product_type, ios=phone.product_version, build=phone.product_build_version)
        async with PersonalizedImageMounter(phone) as mounter:
            enabled = await mounter.query_developer_mode_status()
            images = await mounter.list_images()
        image = next((item for item in images if item.get("MountPath") == "/System/Developer"), {})
        build = (image.get("PersonalizedImageVersionInfo") or {}).get("ProductBuildVersion")
        report(developer_mode=enabled, ddi_mounted=bool(image), ddi_build=build)
        try:
            screen = await phone.get_value(domain="com.apple.mobile.iTunes")
            report(panel_pixels=[screen["ScreenWidth"], screen["ScreenHeight"]],
                   scale=screen["ScreenScaleFactor"])
        except Exception as error:
            report(panel_query_error=type(error).__name__)
        try:
            async with SpringBoardServicesService(phone) as springboard:
                orientation = await springboard.get_interface_orientation()
                report(interface_orientation=orientation.name)
        except Exception as error:
            report(orientation_query_error=type(error).__name__)
        return enabled and bool(image)


async def geometry(info):
    display = select_display(await info.get_display_info())
    width, height = display["currentMode"]["size"]
    rotation = display["currentOrientation"]
    if display.get("external") or rotation != "rot0" or not 0 < width < height:
        raise ExperimentError("Use the built-in display in native portrait orientation")
    return width, height, rotation


def verify(receipt, start, end, tolerance):
    if receipt["type"] != "touchend" or not receipt["trusted"]:
        raise ExperimentError("Missing trusted touch completion")
    width, height = receipt["width"], receipt["height"]
    path = receipt["path"]
    if len(path) < (2 if start == end else 3):
        raise ExperimentError("Incomplete touch path")
    first, last = path[0], path[-1]
    errors = [math.dist(point[:2], (target * width, height / 2))
              for point, target in ((first, start), (last, end))]
    report(start_error_pt=errors[0], end_error_pt=errors[1], samples=len(path),
           touch_ms=last[2], max_vertical_deviation_pt=max(abs(p[1] - height / 2) for p in path))
    if not all(error <= tolerance for error in errors):
        raise ExperimentError("Touch outside tolerance")


def fixture(bind, receipts):
    token = "/" + (os.getenv("FIXTURE_TOKEN") or secrets.token_urlsafe(16))
    page = Path(__file__).with_name("fixture.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        timeout = 3

        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path != token:
                return self.send_error(404)
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(page)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            if self.path != token or not 0 < length <= 65536:
                return self.send_error(400)
            receipts.put((time.perf_counter(), json.loads(self.rfile.read(length))))
            self.send_response(204)
            self.end_headers()

    server = TCPServer((bind, int(os.getenv("FIXTURE_PORT", "0"))), Handler)
    Thread(target=server.serve_forever, daemon=True).start()
    print(f"Open http://{bind}:{server.server_address[1]}{token} in Safari and tap the center circle.", flush=True)
    return server


async def exercise(args, info, hid, display):
    receipts = Queue()
    server = fixture(args.bind, receipts)
    try:
        _, calibration = await asyncio.to_thread(receipts.get, True, 600)
        verify(calibration, .5, .5, 25)
        width, height = calibration["width"], calibration["height"]
        report(css_points=[width, height], pixel_ratio=calibration["scale"])
        if calibration["zoom"] != 1 or abs(width / height - display[0] / display[1]) > .01:
            raise ExperimentError("Display and Safari geometry disagree")
        if not calibration["top"] < height / 2 < calibration["top"] + calibration["viewport"]:
            raise ExperimentError("Screen center outside Safari")
        if await asyncio.to_thread(input, "Confirm Safari is foreground and all circles align. Type RUN: ") != "RUN":
            return
        surface = await hid.active_touchscreen_service_id() if args.universal else None
        process = psutil.Process()
        process.cpu_percent()
        for trial in range(1, args.repeat + 1):
            for start, end in [(.5, .5), (.3, .7)]:
                if await asyncio.wait_for(geometry(info), timeout=10) != display or not receipts.empty():
                    raise ExperimentError("Changed display or unsolicited interaction")
                began = time.perf_counter()
                if args.universal:
                    x1, x2 = round(start * 65535), round(end * 65535)
                    if start == end:
                        action = hid.multi_tap([(x1, 32768)], service_id=surface)
                    else:
                        action = hid.multi_drag([(x1, 32768, x2, 32768)], steps=args.steps,
                                                duration=args.duration, service_id=surface)
                    await asyncio.wait_for(action, timeout=5)
                elif start == end:
                    await asyncio.wait_for(hid.tap(start, .5), timeout=5)
                else:
                    drag = hid.drag(start, .5, end, .5, steps=args.steps, duration=args.duration)
                    await asyncio.wait_for(drag, timeout=5)
                sent = time.perf_counter()
                try:
                    received, receipt = await asyncio.to_thread(receipts.get, True, 3)
                except Empty:
                    report(trial=trial, gesture="tap" if start == end else "drag",
                           send_ms=(sent - began) * 1000, receipt_timeout=True)
                    raise ExperimentError("No Safari receipt within three seconds")
                report(trial=trial, gesture="tap" if start == end else "drag",
                       send_ms=(sent - began) * 1000, receipt_ms=(received - began) * 1000,
                       cpu_percent=process.cpu_percent())
                if received < began or any(receipt[key] != calibration[key] for key in
                                           ("width", "height", "zoom", "top", "viewport")):
                    raise ExperimentError("Stale receipt or changed viewport")
                verify(receipt, start, end, args.tolerance)
                report(verified=True)
    finally:
        server.shutdown()
        server.server_close()


async def run(args):
    report(os=platform.platform(), python=platform.python_version(), library=version("pymobiledevice3"))
    serial = await asyncio.wait_for(discover(), timeout=10)
    if args.mode == "discover":
        return
    started = time.perf_counter()
    ready = await asyncio.wait_for(inspect_device(serial), timeout=20)
    if args.mode == "baseline":
        return
    if not ready:
        raise ExperimentError("Developer Mode and a mounted developer image are required")
    async with UserspaceRsdTunnel(serial=serial, autopair=False, remotepairing_fallback=False) as rsd:
        if rsd.udid != serial:
            raise ExperimentError("Device identity changed")
        async with DeviceInfoService(rsd) as info:
            display = await asyncio.wait_for(geometry(info), timeout=10)
            report(display=display, indigo=IndigoHIDService.SERVICE_NAME in rsd.peer_info["Services"])
            session = touch_session(rsd) if args.universal else IndigoHIDService(rsd)
            async with session as hid:
                report(connection_ms=(time.perf_counter() - started) * 1000)
                if args.mode == "exercise":
                    await exercise(args, info, hid, display)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["discover", "baseline", "inspect", "exercise"])
    parser.add_argument("--universal", action="store_true")
    parser.add_argument("--bind", help="Mac address on a trusted private LAN for the test page")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--duration", type=float, default=.4)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--tolerance", type=float, default=12)
    args = parser.parse_args()
    if args.mode == "exercise" and (not args.bind or not 1 <= args.repeat <= 100
                                    or not .1 <= args.duration <= 3 or not 2 <= args.steps <= 120
                                    or not 0 < args.tolerance <= 25):
        parser.error("Provide --bind and use bounded gesture parameters")
    logging.disable(logging.CRITICAL)
    try:
        asyncio.run(run(args))
    except Exception as error:
        report(failure=type(error).__name__, detail=str(error) if isinstance(error, ExperimentError) else None)
        raise SystemExit(1)
