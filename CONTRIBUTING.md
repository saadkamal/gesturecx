# Contributing to GestureCX

Thanks for your interest in contributing. This project is open source under the [MIT License](LICENSE).

## Getting started

1. Fork the repository and clone your fork.
2. Create a Python virtual environment and install dependencies:

   ```bash
   python3 -m venv .venv
   .venv/bin/python -m pip install -r backend/requirements.txt
   ```

3. Run the camera bridge and backend locally (see [README.md](README.md)).
4. Create a branch for your change:

   ```bash
   git checkout -b your-feature-name
   ```

## What to contribute

- Bug fixes for detection, camera bridge, or ESP32 firmware
- Documentation improvements
- UI polish for `/kiosk` or `/dashboard`
- Tests for detection heuristics (especially welcome)

## Pull request guidelines

- Keep changes focused; one logical change per PR.
- Match existing code style in `backend/app.py` and firmware.
- Do not commit secrets, `.env` files, or local `detection_settings.json`.
- Update README or inline help text if you change behavior operators care about.

## Detection tuning

Sensitivity thresholds live in `DetectionSettings` in `backend/app.py`. The admin panel reads/writes `backend/detection_settings.json` at runtime. If you add new fields, update `DETECTION_SETTINGS_FIELD_HELP` with plain-language guidance.

## Questions

Open a [GitHub issue](https://github.com/saadkamal/gesturecx/issues) for bugs or feature requests.
