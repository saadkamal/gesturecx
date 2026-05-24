# WaveBack Local Backend

Local FastAPI skeleton for the USB-based Gesture Feedback Kiosk.

## Run

```bash
cd "/Users/saad/feedback project/backend"
../.venv/bin/python -m uvicorn app:app --host 127.0.0.1 --port 8002 --reload
```

## Endpoints

- `GET /health` - backend health check.
- `POST /detect?gesture=thumbs_up` - fake detector for now.
- `GET /stats` - aggregate counts and recent events.
- `GET /dashboard` - live local dashboard.
- `POST /reset` - clear in-memory events.

Fake gestures:

- `thumbs_up`
- `thumbs_down`
- `smile`
- `none`
