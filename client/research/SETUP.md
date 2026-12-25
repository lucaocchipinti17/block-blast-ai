# Lab setup

Use a dedicated authorized phone and a private test network. Run from client/research. The virtual environment is separate from the desktop app. The probe uses an existing pairing and declines automatic pairing and network tunnel fallback.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python probe.py discover
python probe.py baseline
python probe.py inspect
```

Discovery requires exactly one USB device. Use a data cable, unlock the phone and check Finder if the count is zero. Baseline times the existing trusted USB session, checks Developer Mode and image status, reads the screen size and scale from the mobile iTunes domain and queries SpringBoard for orientation. This works on the tested iOS 18.6.2 phone with Developer Mode off. Inspect repeats those checks and, when ready, checks the developer display geometry and Indigo availability. It opens a USB tunnel and service but sends no gestures. A missing display size or unexpected orientation stops the run. A null DDI build indicates missing metadata. Check the image status before assuming an image is absent.

## Configuration requires separate approval

1. If trust is missing, obtain owner approval before pairing in Finder. The owner handles all passcode prompts.
2. If Developer Mode is off, obtain approval for the security change and restart. Follow [Apple's Developer Mode procedure](https://developer.apple.com/documentation/xcode/enabling-developer-mode-on-a-device/). Confirm after reboot and unlock.
3. If no compatible image is mounted, request approval for image installation and personalization. The [upstream recipes](https://github.com/doronz88/pymobiledevice3/blob/master/docs/guides/cli-recipes.md) describe `pymobiledevice3 mounter auto-mount` with internet access. On iOS 27 the tool installs a cryptex. Reinspect after reboot. Do not replace or remove an existing image automatically. See [troubleshooting](https://github.com/doronz88/pymobiledevice3/blob/master/docs/guides/troubleshooting.md).

## Screen sizes

Both research runners detect the built-in portrait display automatically. No model selection or resolution setting is needed. The screenshot must cover the entire display and match its reported dimensions. Rotation or a change of display size during a session stops the runner.

The 1179 × 2556 calibration is a reference grid. Each capture scales horizontally and vertically to that grid before analysis. All pixel distances and tolerances below use reference units. The phone receives each touch as a fraction of screen width and height. The trace field `native_size` records the actual width and height.

This assumes the game uses the same proportions and drag response across devices. A shifted layout, letterboxing or changed safe-area margins may require separate calibration. On a new phone use **Capture round** in the supervised runner to compare the preview and grids before testing placement. The offline checks use resized images and simulated input.

## Continuous simulator rounds

Double-click **Run Continuous.command** with the calibrated simulator open in portrait and one to three pieces visible. Press **Start** to read the board and plan the remaining slots. Partial trays require two matching observations. The grids show the latest detected board and remaining pieces. Press **Stop** or Escape to request a stop. A running touch may take a moment to release. Keep the simulator in front and run only one controller at a time.

This mode accepts detected shapes automatically. It uses the calibrated pickup center and a distance-dependent drag estimate in reference coordinates. An inconclusive alignment reading releases at the current position. If a screenshot connection fails, the runner tries to reopen the read services once on the same device. After a disconnect it reconciles the board and tray before planning another touch. Offsets within 8 px of a nonzero whole-cell shift on the lifted grid are treated as possible false matches. The runner releases without that correction and checks the board. Other measured offsets above 19 px still trigger correction. After release the runner waits 140 ms and checks the tray before displaying the predicted board and updated screenshot. The remaining shapes must match, or a full new tray must appear after the last piece. Three unchanged tray reads, an unclear transition or failed alignment trigger two matching board and tray captures. The runner discards the old plan and solves again for the visible slots. A position outside the predicted before/after states resets the estimated score and streak. A second consecutive failure pauses play. Streak overlays do not delay normal board tracking. A missed drop can cause drift. Use Stop and Start to resync after a mismatch or manual move. Each manual Start resets the score and streak estimate.

On connection loss the runner retries the same phone up to six times. Each new session checks the board and slots before moving. It preserves the previous score and streak when the observations match the position before or after an interrupted move. A mismatch pauses play for inspection. Keep the simulator in front during reconnects. For manual edits use **Run Round.command**.

## Supervised simulator rounds

On this Mac double-click **Run Round.command** or run `.venv/bin/python round_runner.py` from client/research. Use the existing research environment with requirements.txt installed. The runner uses USB for both screenshots and input. It requires the proportional portrait layout and dark theme. Keep your authorized simulator in front throughout. The runner checks screen content and geometry but cannot enforce app identity.

1. Choose **Reset game state** at the start of a new game. Open a full tray, then **Capture round**. Compare the screenshot with the board and three editable grids. Click cells to toggle them. Resolve any orange unknown cells.
2. **Confirm pieces and place 3** runs the balanced solver. Confirmed grids determine pickup and planning. A fresh screenshot checks that the reviewed screen is still current. The runner estimates the enlarged center from piece height and measures the lift before moving. The runner uses a separate visual check for lifted cells and two matching settled board observations per move.
3. **Stop** requests a pause. For an unaligned piece the runner attempts to return it to its original position before release. A disconnect or rejected drop may leave an incomplete round. Inspect the phone before continuing. The runner requires a full tray to start and cannot resume a partial tray.
4. Review the final screenshot, adjust the board if needed and choose **Confirm final board**. Capture the next tray manually. Score and streak are held in memory while observations match the predicted board. Corrections that change the board or restarting the runner reset those counters.

## Controlled input

Use the Mac's private LAN IPv4 address in place of MAC_IP. USB carries developer input. The LAN is used only for the test page and receipt telemetry. The temporary server uses a random path and plain HTTP. Keep the URL private and close the tab after testing.

```sh
python probe.py exercise --bind MAC_IP --duration 0.4 --steps 24 --repeat 1
```

Open the printed URL in Safari on the same phone. Keep Safari foreground, portrait, at normal zoom with the page stationary. Tap the center circle manually. Confirm all three circles are visible and centered horizontally at mid-screen. If the calibration misses or Safari reports inconsistent geometry, stop. Type RUN only while the fixture is visible. Keep other apps closed and avoid further interaction. The page has no foreground lock. The program checks geometry before each gesture and stops on a failed receipt. A disconnected phone may have received part of a drag. Inspect it manually before starting a new session.

## Customer effort

The shortest candidate path is a compatible host with working Apple device connectivity, one USB cable, trust, Developer Mode and reboot, image preparation, and a service check. A bundled host runtime could remove Terminal steps only after distribution review. No clean-machine install or unattended recovery was demonstrated. Windows requires its own USB stack validation.

WDA adds Xcode, a signed runner, provisioning, installation, launch and connection forwarding. Appium adds Node, the server and XCUITest driver. [Personal Team profiles](https://developer.apple.com/help/account/basics/about-your-developer-account) expire after seven days. [Registered devices](https://developer.apple.com/help/account/devices/devices-overview) are limited to 100 per product family per membership year. Prebuilding WDA does not solve ongoing provisioning.
