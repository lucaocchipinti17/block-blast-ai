# Input and capture methods

The ranking below is an engineering estimate for authorized test apps. Reliability means repeatable delivery on a compatible setup. Latency is expected overhead, not measured timing. Setup and maintenance rank effort. Compatibility ranks usable device and host coverage. Distribution ranks practical onboarding and licensing. A question mark indicates especially weak evidence.

| Lab priority | Method | Reliability | Latency | Setup | Maintenance | Compatibility | Distribution |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | CoreDevice Indigo | Unknown | Low? | Medium | High | Narrow | Low |
| 2 | XCTest / WebDriverAgent | High? | Medium | High | Medium | Medium | Low |
| 3 | Appium XCUITest | High? | Medium–high | High | Medium | Medium | Low |
| 4 | Universal HID | Unknown | Low? | High | High | Narrow | Low |
| 5 | Physical stylus robot | Medium? | High | Very high | High | Broad | Very low |
| 6 | AssistiveTouch / HID pointer | Medium for pointer | Low? | Medium | Medium | Broad for pointer | Medium for pointer |
| 7 | Apple device management / accessibility APIs | Unsupported for this task | — | — | — | None for arbitrary touch | None for this task |

## Direct input

[pymobiledevice3](https://github.com/doronz88/pymobiledevice3) 11.83.2 exposes Indigo digitizer start, position and end requests on a persistent RemoteXPC service. Native panel coordinates are normalized from 0 to 1. Its drag interpolates a straight line. The underlying API also accepts individual samples for custom paths. No test runner or desktop pointer is involved. The protocol is a developer implementation with no public Apple compatibility guarantee.

Universal HID uses 16-bit coordinates and touchscreen contact/release reports. Its separate swipe command moves a pointer. The installed touch_session opens a display stream, drains its media and keeps the session alive for authorization. The library warns that delivery can silently fail without it. A center tap command alone is weak evidence. [Mirract](https://github.com/RayrenSX/iPhoneMirror) reports Windows control with conditional service support. Its results cannot establish this Mac's compatibility.

## Signed testing

Apple [XCUICoordinate](https://developer.apple.com/documentation/xcuiautomation/xcuicoordinate) offers tap and [press then drag](https://developer.apple.com/documentation/xcuiautomation/xcuicoordinate/press(forduration:thendragto:)). A signed test runner can expose these through [WebDriverAgent](https://github.com/appium/WebDriverAgent) over forwarded HTTP. Keep the runner alive and use the same test app for comparisons. XCTest can wait for UI stability, so measure actual time independently. Appium supplies session management and [gesture commands](https://appium.github.io/appium-xcuitest-driver/latest/guides/gestures/) with an extra server and driver. Both depend on runner provisioning. [go-ios](https://github.com/danielpaulus/go-ios) is another host-side device and test orchestration option. It does not remove signing.

## Apple interfaces and hardware

[AssistiveTouch](https://support.apple.com/guide/iphone/use-assistivetouch-iph96b21954/ios) supports USB and Bluetooth pointing devices and user-recorded gestures. A dedicated HID peripheral can move a pointer independently of the desktop mouse. Pointer acceleration, focus, drag semantics and absolute positioning need target-specific verification. Wired accessories may compete with the data cable. A physical capacitive stylus on a calibrated XY stage could deliver real contact with a separate controller, fixture and camera. This is a hardware proposal.

[UIAccessibility](https://developer.apple.com/documentation/UIKit/uiaccessibility-protocol) exposes application elements to assistive technologies. [Device control](https://developer.apple.com/documentation/xcode/interacting-with-devices-using-the-command-line) manages developer devices and apps. I found no documented public interface in either for arbitrary cross-app touchscreen injection. Desktop mouse scripting would violate the independent-input requirement.

## Capture research

On macOS, investigate the [CoreMediaIO screen-device opt-in](https://developer.apple.com/documentation/coremediaio/kcmiohardwarepropertyallowscreencapturedevices) before enumerating AVFoundation devices. Check whether a connected phone appears with QuickTime closed. An AVCaptureSession with [AVCaptureVideoDataOutput](https://developer.apple.com/documentation/avfoundation/avcapturevideodataoutput) could deliver pixel buffers for conversion into the existing BGR format. Confirm permissions, format changes, rotation, frame age and USB coexistence. Apple documents the components. Direct iPhone capture on this setup remains unverified.

[QuickTime USB research](https://github.com/danielpaulus/quicktime_video_hack) and the [Windows port](https://github.com/chotgpt/quicktime_video_hack_windows) provide reverse-engineered capture alternatives. Validate driver coexistence and decoder licenses. [CoreDevice streaming](https://github.com/doronz88/pymobiledevice3/issues/2151) has a separate OS gate. [WDA MJPEG](https://appium.github.io/appium-xcuitest-driver/latest/guides/mjpeg/) uses port 9100 by default, with a 10 FPS cap configurable from 1 to 60. A configured cap gives no throughput guarantee.
