# GestureCX Backend

FastAPI backend for the GestureCX touchless feedback kiosk.

## Run

```bash
cd backend
../.venv/bin/python -m uvicorn app:app --host 127.0.0.1 --port 8002 --reload
```

Requires the ESP32 camera bridge on `http://127.0.0.1:8001`.

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Health check |
| GET | `/kiosk` | Customer-facing kiosk UI |
| GET | `/dashboard` | GestureCX Admin Panel |
| POST | `/detect-real` | Run gesture detection on latest frame |
| GET | `/stats` | Event counts |
| POST | `/reset` | Clear in-memory events |
| GET | `/camera/stream` | Raw MJPEG (kiosk) |
| GET | `/camera/annotated-stream` | MJPEG with debug overlay (admin) |
| GET | `/admin/detection-settings` | Read tuning values |
| PUT | `/admin/detection-settings` | Save tuning values (live) |

## Detected gestures

- `thumbs_up` (positive)
- `smile` (positive)
- `thumbs_down` (negative)
- `negative_face` (negative)
