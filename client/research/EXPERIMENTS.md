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

## After enabling Developer Mode

The owner enabled Developer Mode. The baseline confirmed it was active, with no mounted developer image. Enumeration took 1.13 ms and the trusted session opened in 95.50 ms. A separate userspace USB tunnel opened in 138.74 ms with automatic pairing and network fallback disabled. The connected device matched the USB selection. Remote Service Discovery advertised none of the four checked CoreDevice services (deviceinfo, hid.indigo, hid.universalhidservice and displayservice). Repeat after mounting an approved image to test service availability. No input was sent.

## After image mounting

The approved automatic mount completed in about 8 seconds. The phone reported DDI 27C47. A fresh tunnel took 202.10 ms and advertised all four previously absent services. The first full inspection opened Indigo in 690.75 ms including trust and display checks. The developer display reported 1179 × 2556 and rot0. Touch delivery still requires fixture receipts.

## Safari delivery trial

Safari reported a manual 79 ms touch at 393 × 852 CSS pixels and 3× scale. Its center error was 12.97 points, within the manual calibration tolerance. Indigo completed the tap send but no browser receipt arrived within three seconds. The probe stopped before dragging. This leaves delivery unconfirmed. The subsequent Universal HID session failed with DeviceVersionNotSupportedError before input on iOS 18.6.2. The USB session and developer image remained available.

## Authorized test game

The operator confirmed the repeated Indigo drags worked in a separate game. The last batch started at (0.50, 0.75) and ended at (0.50, 0.50), with 36 steps over 600 ms and 1.2 seconds between sends. Host times were 639.9, 641.3 and 640.6 ms. Individual drop accuracy was not measured.

The offline placement preview passed a synthetic test with three identical L shapes in slot order 2, 0, 1, an assumed 80-pixel vertical lift and a cropped grid. All three destinations matched hand calculations and all three post-move boards were rejected as stale. Real pickup coordinates, board bounds and lift still require calibration.

## First measured simulator placement

On the user-identified simulator, two USB screenshots matched exactly across the board and tray. The detector used normalized bounds (0.045, 0.695, 0.955, 0.82), zero expansion, 57 px cells and 24 px clustering tolerance. All three detections scored 0.99. With a visually confirmed empty board, the balanced planner selected slot zero at zero-based (6, 1).

A single Indigo contact began at pixel (232, 1932). At (460, 1600), the lifted yellow bar center was 12 px right and 267.5 px above the finger. Compensating for that offset gave a release at (447, 1747.5). The post-release screenshot showed exactly row 7 columns 2–5 occupied, score 4, and two pieces remaining. This was one measured bar placement with screenshot review. The three-cell bar then measured (+16.5, −285.5) px from contact and landed in row 7 columns 6–8, bringing the score to 7. The L measured (−35.5, −324) px and landed at row 7 column 1. Row 7 cleared, leaving two purple cells at row 8 columns 1–2 and a score of 20 with a fresh tray. All three placements matched the plan by screenshot review. These single observations cannot isolate the effects of pickup point, shape and drag distance. Automatic state verification remains untested.

## Offline accuracy replay

Run from client/research with the client environment and four local screenshots in chronological order.

```sh
PYTHONPATH=../.. ../.venv/bin/python accuracy_replay.py initial.png after1.png after2.png after3.png
```

The screenshot arguments refer to private local captures, excluded from the repository. On the original frames, 12/12 slot labels (9 occupied, 3 empty) and 256/256 cell readings matched, with 4/4 exact boards and trays. Resampling to widths 393 and 786 reproduced those counts. The same images informed thresholds and geometry. These are calibration results from a single round. A blank detection can represent a missed shape and must never establish an empty slot by itself.

For independent validation, freeze calibration and test held-out rounds with all shapes, duplicates, edges, clears, animation frames and different loads. Compare against simulator ground truth when available. Count incorrect accepted states, rejected valid frames, wrong releases, verified placements and timeouts separately. Require consecutive fresh stable frames before pickup. Check the observed lifted footprint against the target cell centers immediately before release. If a valid cancellation path has been tested, cancel uncertain drops. After release compare every cell against state_after and confirm tray consumption or refill. Stop on any mismatch without replaying a gesture. This replay only evaluates settled frames and does not implement live release control.

## Seven-frame pickup calibration

On 1179 × 2556 captures, the enlarged pitch measured 129 px versus 130 px for the board. Bounding-box centers in input order were (589.5, 1691.5), (231.5, 1691.5), (947.5, 1691.5), (581.5, 1685.5), (231, 1691.5), (231.5, 1691.5), (947.5, 1691.5). The original brightness cutoff of 205 missed the two green examples. The runner now fits the actual visible cell centers around the expected slot position, with a value threshold of 140. The piece center in the middle 3×3 example deviates by (−8, −6) px. Widths four and five were absent.

The offline lateral check copied lifted cell interiors from the supplied images onto a blank background at every legal column at horizontal errors of −52, 0 and +52 px. All 144 measured translations were within 3 px of the injected error. This measures localization on synthetic placements. It does not measure phone movement or accuracy on crowded boards. The runner logs desired travel and measured errors in pixels, estimates movement gain separately per axis during correction and requires alignment within 19 px per axis before intentional release.

## Continuous runner timing and calibration

On the 1179 × 2556 portrait simulator, one live round from detected input to the next tray took 3.84 seconds. Planning took 38.8 ms. All three board checks passed after one correction per move. The nine in-move screenshots took 144–182 ms each, rounded. This run preceded the distance-based drag change.

On the saved initial board, median tray processing fell from about 998 ms (5 runs of the general detector) to 0.54 ms (50 fast reads). The fast path checks centered square components at 57.3 px spacing against the exact piece catalog. Ambiguous trays can still use the slower detector. Sampling 25 interior points per board cell took about 0.057 ms. These timings exclude screenshot transport.

For each axis independently, fit piece travel minus finger travel against finger travel times its absolute value on the first 70 verified first segments with measured errors and no estimated_lift flag. Both coefficients rounded to 0.000243 per native pixel. On the following 43 records, absolute prediction errors were at most 1.47 px horizontally and 1.41 px vertically. This measures recorded movement prediction, not drop success. The continuous runner inverts this curve for the first drag and retains visual feedback. Refit before applying it to other layouts.

Offline checks covered same-device read recovery, repeated read failure, no touch replay, uncertain alignment and round rollover. A lost physical USB device still requires reconnection. Test extended sessions and the new drag estimate on device before treating either as reliable across rounds.

## Remaining physical trials

Run [setup](SETUP.md) and record model, iOS version/build, actual DDI build, screen mode, orientation, host, cable and package versions. Exclude serials, URLs, pair records, credentials and raw device dumps. Record elapsed onboarding time and each manual approval. Use a new session for each cold connection.

1. Run inspect three times. Record discovery and connection separately. Connection runs from inspection through service entry and includes trust validation, image query, tunnel and display lookup.
2. Run one calibrated pair. The center tap holds for 50 ms. The horizontal drag goes from 30% to 70% of panel width at mid-height. The default is 24 interpolated moves over 400 ms. Verify the orange endpoint and page event count. Check that the desktop pointer stays stationary.
3. Repeat with --repeat 20 on one session. Record attempts, verified completions, failures and timeouts separately for taps and drags. Stop on first failure and preserve the denominator. Repeat at 200 and 800 ms. Summarize median and p95 per condition. The default 12-point tolerance is a provisional lab threshold.
4. Disconnect between sessions. Confirm discovery reports zero. Reconnect, unlock, rerun inspect and recalibrate. Measure time from reconnect to first verified pair. For a separate interruption test unplug during a fixture drag, record the error and check for a partial touch. Start a fresh process after confirming the phone state. No automatic replay.
5. On a separately approved capture setup, repeat with and without video. Measure frame age, dropped frames, sustained FPS, CPU and time to the first changed frame. Compare an external high-speed recording of the fixture and host trigger for end-to-end timing. Log any driver conflicts.

Send time includes the configured hold or drag. Receipt time includes browser processing and LAN return. Touch duration comes from the browser event clock. Endpoint errors are Euclidean distances in CSS pixels. Process CPU is sampled between gestures and can exceed 100% across cores. None of these alone measures first-contact latency or whole-system CPU. The page's trusted flag distinguishes browser-generated events from script dispatch. It does not prove a human touched the screen.

Full HID connection time, gesture latency, accuracy, repeatability, CPU, setup effort and recovery remain unmeasured. The current lab uses a second channel for verification. A single-cable end-to-end result remains open.
