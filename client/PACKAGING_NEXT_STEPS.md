# Desktop packaging checklist

1. Build on each target platform using Python 3.12 with Tkinter and install
   `.[desktop,http]`. Verify the HTTP service configuration with test accounts.
2. Set auth_mode to http and set auth_api_base_url to the deployment HTTPS
   endpoint in config/runtime_config.json. Frozen entrypoints always use HTTP.
   Source installs default to offline development and must not be distributed as releases.
3. Build the matching C++17 library from engine/cxx/search_engine.cpp for the
   target architecture. Verify the bb_best_plan_v2 ABI and include the library
   under client/engine/cxx and the JSON under client/config. Keep source and
   compiler requirements out of the frozen bundle.
4. Freeze planner/round_planner_gui.py. Verify login, activation, trial, heartbeat,
   session expiry, logout, capture permissions and native search on a clean machine.
5. Sign and notarize macOS builds. Confirm packaging, dependency licenses and
   platform compatibility before distribution. These are outstanding release checks.
