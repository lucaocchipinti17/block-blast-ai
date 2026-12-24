# iPhone input feasibility

24 December 2026 · Research decision for the desktop client

**Hold both Triumph product options.** The [Triumph Arcade terms effective December 16](https://docs.triumpharcade.com/terms-of-use-triumph-arcade) prohibit automated platform use in clause (n) and classify outside software, bots and AI agents as cheating in §8(b). Section 8 applies to games and tournaments. Automated placements fall within that prohibition. A live external solver recommending placements also appears covered, even if the player moves the pieces manually. The [Triumph FAQ](https://docs.triumpharcade.com/frequently-asked-questions-regulatory-and-legal) says game-specific rules may appear inside the game. I found no published Block Blast exception. Obtain written authorization covering the exact feature and mode before considering either for Triumph.

**Continue only in a controlled lab.** The installed library can construct touchscreen messages on a persistent USB tunnel. The Mac established an existing trusted USB session with an iPhone running iOS 18.6.2 and read its 1179 × 2556 display and portrait orientation. After Developer Mode was enabled, a USB tunnel opened in 138.74 ms. Neither touch service was advertised with the developer image absent. Mounting DDI 27C47 exposed both services and Indigo connected. The first Indigo tap had no Safari receipt. Universal HID session setup failed with DeviceVersionNotSupportedError. The operator later confirmed repeated Indigo drags in a separate authorized game. Accurate placement remains unverified. No Triumph interaction was attempted. The [experiment log](EXPERIMENTS.md) separates local results from device tests.

## Decision sequence

1. Inspect a previously trusted phone and record the actual developer image build and advertised services. Try Indigo first because its implementation has no media dependency. Require a manual calibration and a verified tap and drag on the isolated Safari page.
2. Repeat on the same connection, then disconnect and reconnect. If Indigo is absent, record the failure. Compare a separately authorized XCTest run on a controlled app before investing in provisioning. Evaluate Universal HID only where the media session is supported.
3. On an authorized fixture, compare USB-only screen acquisition with concurrent input. Validate fresh frames, latency and CPU under load. Test a clean Windows host separately. Establish onboarding and license costs before choosing a distribution model.

## Client implications

The existing window capture supplies BGR frames. LiveParser reads the latest frame on demand. PlanningService replays the ordered slots and trimmed origins into immutable moves. RoundController commits the final state by snapshot identity. A future adapter would require a separate screen-to-panel transform, a measured finger-to-piece offset and a fresh observation matching each move's expected state. A successful transport write cannot establish that the app accepted a drop. Stop on mismatch or stale frames and never replay an uncertain gesture.

The proposed overlay would need a stable initial round snapshot, latest-edit-only planning and separate rendering over clean frames. Repeated corrections must avoid advancing score or streak. Capture research is in [Methods](METHODS.md). No overlay or production integration was implemented.
