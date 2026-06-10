# macOS Client Packaging Next Steps

## Current Client Shape

The local client is a Python app with:

- Tkinter GUI entrypoint: `client/planner/round_planner_gui.py`
- OpenCV/numpy screen parsing and planning code
- native C++ engine library: `client/engine/cxx/libblockblast_engine.dylib`
- runtime config: `client/config/runtime_config.json`
- client auth modules:
  - `client/auth/hwid.py`
  - `client/auth/backend_client.py`
  - `client/auth/session_store.py`
  - `client/auth/service.py`

## Packaging Goal

Produce a macOS `.app` bundle first, then wrap that bundle in a `.dmg`.

Do not start with the DMG. The `.app` must work locally first.

## MVP Packaging Requirements

1. Keep backend auth wired into the client.

   The packaged client should call:

   - `POST /auth/register_trial`
   - `POST /auth/register`
   - `POST /auth/login`
   - `POST /auth/heartbeat`
   - `POST /auth/logout`

2. Decide the HWID source.

   Recommended MVP approach:

   - use a deterministic macOS hardware identifier
   - hash only on the server
   - send the raw local HWID string over HTTPS
   - do not treat HWID as a true secret

3. Store the session token.

   Recommended MVP approach:

   - prefer macOS Keychain via `keyring`
   - fall back to a local app-support file only when keychain access fails

4. Package with PyInstaller.

   First draft command:

   ```bash
   pyinstaller --windowed \
     --name "Block Blast Solver" \
     --add-data "client/config/runtime_config.json:client/config" \
     --add-binary "client/engine/cxx/libblockblast_engine.dylib:client/engine/cxx" \
     client/planner/round_planner_gui.py
   ```

5. Test the `.app` bundle.

   Required checks:

   - launches without terminal
   - Tkinter GUI opens
   - OpenCV imports successfully
   - native dylib loads
   - screen capture works after macOS permission approval
   - login succeeds against backend
   - validate blocks use when token/license/HWID is invalid

6. Build the `.dmg` only after the `.app` works.

   Options:

   - `create-dmg` for a nicer installer window
   - `hdiutil` for a minimal built-in macOS flow

## Current/New Client Files

- `client/auth/__init__.py`
- `client/auth/hwid.py`
- `client/auth/backend_client.py`
- `client/auth/session_store.py`
- `client/auth/service.py`
- `client/planner/piece_catalog.py`
- `client/planner/round_planner_gui.py`

## Recommended Implementation Order

1. Install the new GUI/runtime dependencies from `client/requirements.txt`.
2. Exercise trial/register/login/heartbeat/logout against the backend from the Tkinter app.
3. Create and test a PyInstaller `.spec` file.
4. Build `.app`.
5. Build `.dmg`.
6. Sign/notarize later, when distributing beyond internal MVP testing.

## Packaging Risks

- `opencv-python` can make bundles large.
- The C++ `.dylib` may need path handling inside PyInstaller's `_MEIPASS` extraction directory.
- macOS screen recording permissions are per-app bundle, so permission behavior may differ between running Python directly and running the packaged `.app`.
- Unsigned apps will trigger Gatekeeper warnings. This is okay for internal testing, but not for public distribution.
