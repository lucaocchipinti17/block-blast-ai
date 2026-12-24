# Experiment log

24 December 2026 · Mac17,3, macOS 26.6 (25G72), arm64. Python 3.12.3, pymobiledevice3 11.83.2, psutil 7.2.2, developer_disk_image 0.4.0. The physical test used an iPhone16,1 running iOS 18.6.2 (22G100).

## Reproduced locally

| Check | Result |
| --- | --- |
| Isolated install and pip check | Passed. CLI help exposes Indigo, Universal HID and display commands. |
| Initial USB inventory and usbmux | Before the cable was connected, no iPhone appeared in the USB inventory. An initial synchronous list_devices call failed because this version uses a coroutine. Awaited enumeration succeeded with zero devices. |
| Discovery and inspection | Representative empty scans took 0.94, 0.88, 1.16 and 1.13 ms. Inspection stopped before pairing or tunnel creation. These are enumeration times only. |
| Installed Indigo implementation with a mocked send_request | Tap generated start/end. Drag generated start, 24 positions and end at (0.7, 0.5). All 28 payloads matched the expected sequence. No device received them. |
| HTTP fixture | HTTPServer stalled in reverse DNS during bind. Switching to TCPServer removed that lookup. The first retry exposed a missing server_port attribute. Reading the socket address fixed it. Loopback GET and synthetic POST passed. |
| Receipt validation | A synthetic 390 × 844 point drag with a 400 ms event span and zero endpoint error passed. Cancellation, untrusted input and a 25-point miss failed. These are test values. |

## Physical USB baseline

After cable connection, macOS SPUSBHostDataType and usbmux both reported the phone. A scan took 0.68 ms. Three consecutive sessions opened successfully using the existing pairing with automatic pairing disabled. Opening and validating the lockdown session took 70.17, 33.61 and 31.14 ms (median 33.61 ms). These trials reused one cable connection. They exclude the developer tunnel and HID handshake.

A separate run of `python probe.py baseline` measured 1.42 ms for enumeration and 72.55 ms for the trusted session. The mobile iTunes domain returned 1179 × 2556 pixels at 3× (393 × 852 logical points). SpringBoard reported portrait. The image mounter reported Developer Mode disabled and zero images at /System/Developer. Inspection stopped before developer services. No settings changed and no touches were sent.

## Remaining physical trials

Run [setup](SETUP.md) and record model, iOS version/build, actual DDI build, screen mode, orientation, host, cable and package versions. Exclude serials, URLs, pair records, credentials and raw device dumps. Record elapsed onboarding time and each manual approval. Use a new session for each cold connection.

1. Run inspect three times. Record discovery and connection separately. Connection runs from inspection through service entry and includes trust validation, image query, tunnel and display lookup.
2. Run one calibrated pair. The center tap holds for 50 ms. The horizontal drag goes from 30% to 70% of panel width at mid-height. The default is 24 interpolated moves over 400 ms. Verify the orange endpoint and page event count. Check that the desktop pointer stays stationary.
3. Repeat with --repeat 20 on one session. Record attempts, verified completions, failures and timeouts separately for taps and drags. Stop on first failure and preserve the denominator. Repeat at 200 and 800 ms. Summarize median and p95 per condition. The default 12-point tolerance is a provisional lab threshold.
4. Disconnect between sessions. Confirm discovery reports zero. Reconnect, unlock, rerun inspect and recalibrate. Measure time from reconnect to first verified pair. For a separate interruption test unplug during a fixture drag, record the error and check for a partial touch. Start a fresh process after confirming the phone state. No automatic replay.
5. On a separately approved capture setup, repeat with and without video. Measure frame age, dropped frames, sustained FPS, CPU and time to the first changed frame. Compare an external high-speed recording of the fixture and host trigger for end-to-end timing. Log any driver conflicts.

Send time includes the configured hold or drag. Receipt time includes browser processing and LAN return. Touch duration comes from the browser event clock. Endpoint errors are Euclidean distances in CSS pixels. Process CPU is sampled between gestures and can exceed 100% across cores. None of these alone measures first-contact latency or whole-system CPU. The page's trusted flag distinguishes browser-generated events from script dispatch. It does not prove a human touched the screen.

Full HID connection time, gesture latency, accuracy, repeatability, CPU, setup effort and recovery remain unmeasured. The current lab uses a second channel for verification. A single-cable end-to-end result remains open.
