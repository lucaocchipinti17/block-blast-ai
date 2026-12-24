# Compatibility and redistribution

## Evidence by layer

| Layer | Evidence | Current status |
| --- | --- | --- |
| Mac host | Mac17,3 arm64, macOS 26.6 build 25G72, Python 3.12.3 | Installed and ran discovery. Active developer directory is Command Line Tools. Xcode build unavailable in this configuration. |
| USB transport | [Tunnel guide](https://github.com/doronz88/pymobiledevice3/blob/master/docs/guides/ios17-tunnels.md) | iOS 17.4+ supports the userspace CoreDeviceProxy route on macOS, Windows and Linux. The probe disables network fallback. Earlier iOS versions are outside this experiment. |
| Developer services | Local 11.83.2 package, remote/ddi_services.py | Indigo, Universal HID and displayservice first appear in the table at DDI build 27A5194q. DeviceInfo begins at 15A5160n. The library's latest DDI constant is 27C47. These are image builds, not a measured phone OS floor. |
| iOS 17.4–26 | [Mirract](https://github.com/RayrenSX/iPhoneMirror) and [upstream issue 2151](https://github.com/doronz88/pymobiledevice3/issues/2151) | Conditional touch reports. The maintainer reports that the display service sends no video frames on iOS 26 and earlier, even when touch works. Test service availability independently. |
| iOS 27+ | Same upstream issue | Candidate for native developer video. Check actual device, DDI, service list, stream frames and touch delivery independently. |
| Windows | [Appium non-macOS hosts](https://appium.github.io/appium-xcuitest-driver/latest/guides/non-macos-hosts/) | Limited support with preinstalled or externally managed WDA, explicit device and OS selection. Build and sign on a Mac. Validate Apple USB connectivity and forwarding separately. |
| Physical phone | iPhone16,1 · iOS 18.6.2 (22G100) | USB trust confirmed. 1179 × 2556 pixels at 3×, portrait. Developer Mode enabled. Both HID services appeared after mounting 27C47. Indigo connected. Gesture delivery, reconnect, capture and CPU remain unverified. |

The most important distinction is between being able to open a tunnel and being able to deliver a touch. A newer DDI may expose a service that the installed OS cannot use fully. A successful Safari test would establish browser event delivery only. A game may use different gesture recognizers, timing, drag offsets and coordinate transforms. Triumph compatibility remains unknown and its rules independently restrict use.

## Redistribution

| Component | License evidence | Distribution implications |
| --- | --- | --- |
| pymobiledevice3 11.83.2 | Installed metadata GPL-3.0-or-later, [PyPI](https://pypi.org/project/pymobiledevice3/11.83.2/) | Local research install. Review combined-work and source obligations before offering a proprietary bundle. |
| psutil 7.2.2 | Installed metadata BSD-3-Clause | Retain notices for redistribution. |
| developer_disk_image 0.4.0 | Installed metadata MIT | Package license does not establish redistribution permission for Apple images or signing assets. |
| Mirract | [GPL-3.0-only original code](https://github.com/RayrenSX/iPhoneMirror) | Separate third-party notices. No code copied. |
| WebDriverAgent | [BSD terms](https://github.com/appium/WebDriverAgent/blob/master/LICENSE) | Keep notices and satisfy Apple signing requirements independently. |
| Appium server | [Apache 2.0](https://github.com/appium/appium/blob/master/LICENSE) | Check driver and transitive dependencies separately. |
| go-ios and QuickTime research | [go-ios MIT](https://github.com/danielpaulus/go-ios/blob/main/LICENSE), [USB capture MIT](https://github.com/danielpaulus/quicktime_video_hack), [Windows port MIT](https://github.com/chotgpt/quicktime_video_hack_windows) | Retain notices and review any decoder, driver and packaging dependencies. |

No redistributable installer was built. A release would require a complete dependency inventory and review of Apple program terms, signing and DDI rights.
