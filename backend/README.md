# WaveBack Backend

Local FastAPI backend for the USB-based WaveBack gesture feedback kiosk.

## Run

```bash
cd "/Users/saad/feedback project/backend"
../.venv/bin/python -m uvicorn app:app --host 127.0.0.1 --port 8002 --reload
```

## Endpoints

- `GET /health` - backend health check.
- `POST /detect-real` - run real gesture detection on the latest camera frame.
- `GET /stats` - aggregate counts and recent events.
- `GET /dashboard` - live local dashboard.
- `GET /kiosk` - consumer-facing kiosk screen.
- `GET /camera/annotated-stream` - live annotated MJPEG stream.
- `GET /coupon/qr.svg` - SVG QR code for the demo coupon.
- `POST /reset` - clear in-memory events.

Detected gestures:

- `thumbs_up`
- `thumbs_down`
- `smile`
- `negative_face`
