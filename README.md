# GestureCX

GestureCX is an open-source, touchless customer feedback kiosk. An ESP32-WROVER camera streams over USB to a local Python stack; MediaPipe detects smiles, thumbs up, and thumbs down (plus negative facial expressions) without anyone touching a screen.

**Customer kiosk:** `http://127.0.0.1:8002/kiosk`  
**Admin panel:** `http://127.0.0.1:8002/dashboard`

## Features

- ESP32-WROVER camera over USB serial (QVGA JPEG)
- Local camera bridge (`localhost:8001`) with frame caching
- FastAPI backend with live gesture detection
- Consumer-facing kiosk UI (positive thank-you / negative coupon flow)
- Admin panel with live annotated preview and detection tuning
- Runtime sensitivity controls (no server restart required)
- Optional I2C 1602 LCD support on ESP32 (PlatformIO / Arduino)

## Architecture

```text
ESP32 camera  --USB serial-->  camera bridge (:8001)
                                    |
                                    v
                             FastAPI backend (:8002)
                               /kiosk  /dashboard
                                    |
                             MediaPipe (hands + face)
```

## Quick start

### 1. Python environment

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r backend/requirements.txt
```

### 2. Camera bridge

Connect the ESP32, then:

```bash
cd camera_serial_localhost
../.venv/bin/python tools/local_camera_server.py
```

Default serial port is configured in `tools/local_camera_server.py` (adjust for your machine).

### 3. Backend

```bash
cd backend
../.venv/bin/python -m uvicorn app:app --host 127.0.0.1 --port 8002 --reload
```

### 4. Open in browser

| URL | Purpose |
|-----|---------|
| http://127.0.0.1:8002/kiosk | Customer-facing display |
| http://127.0.0.1:8002/dashboard | GestureCX Admin Panel |
| http://127.0.0.1:8002/health | Health check |

## ESP32 firmware

Firmware lives in `camera_serial_localhost/` (Arduino C++ via PlatformIO, not MicroPython).

```bash
cd camera_serial_localhost
pio run
pio run --target upload
```

## Admin tuning

The dashboard **Detection sensitivity** section lets you adjust positive/negative thresholds. Changes apply on the next camera frame and are saved to `backend/detection_settings.json` (gitignored locally).

## Project layout

```text
backend/                    FastAPI app, kiosk, admin UI, detection logic
backend/static/             GestureCX logo (SVG)
camera_serial_localhost/    ESP32 USB camera firmware + local bridge
camera_web_ap/              Alternate ESP32 Wi-Fi camera firmware
firmware/                   Reference ESP32 binary
docs (*.md)                 Product and implementation notes
```

## Contributors

See [CONTRIBUTORS.md](CONTRIBUTORS.md).

- Saad Kamal
- Arjun Lingampalli
- [Cursor](https://cursor.com) (AI-assisted development)

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT License — see [LICENSE](LICENSE).
