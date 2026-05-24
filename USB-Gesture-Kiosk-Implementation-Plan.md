# USB Gesture Feedback Kiosk Implementation Plan

This file preserves the current project context so a new session can continue without relying on chat history.

## Current Decision

We are building the Gesture Feedback Kiosk using the ESP32 over USB, not ESP32 WiFi.

Chosen architecture:

```text
ESP32-WROVER onboard camera
  -> USB serial cable
  -> laptop localhost bridge
  -> local gesture detection backend
  -> local dashboard / kiosk UI
```

This differs from the original PRD's deployed-cloud architecture. For this build, the ESP32 stays physically connected to the laptop and acts as a USB camera source. The laptop runs the web server, gesture detection, event logging, dashboard, and demo UI.

## Current Working State

- ESP32 detected on macOS as `/dev/cu.usbserial-11230`.
- Board confirmed as `ESP32-D0WD-V3`.
- Camera works over USB serial.
- Current local camera preview runs at:

```text
http://localhost:8001
```

- Current camera settings:

```text
Resolution: 320x240 QVGA
JPEG quality: 14
Serial speed: 460800 baud
```

- Current firmware/project folder:

```text
camera_serial_localhost/
```

- Current local bridge script:

```text
camera_serial_localhost/tools/local_camera_server.py
```

## Key Product Goal

Build a contactless feedback kiosk:

1. User stands in front of camera.
2. User gives thumbs up, thumbs down, or smile.
3. System detects gesture.
4. System records anonymous feedback.
5. Dashboard updates live.
6. Kiosk UI shows a confirmation.

## Scope For This USB Version

In scope:

- USB camera frame capture from ESP32.
- Local Python backend.
- Gesture detection using MediaPipe or OpenCV/MediaPipe.
- Local dashboard.
- Kiosk browser UI.
- Anonymous event logging.
- Cooldown/debounce so one person is counted once.

Out of scope for now:

- ESP32 WiFi.
- Cloud deployment.
- User accounts.
- Storing raw images.
- Multi-kiosk support.
- Complex analytics.
- On-device ML.

## Implementation Checklist

### Phase 1: Stabilize USB Camera Source

- [x] Confirm ESP32 is connected over USB.
- [x] Confirm camera can return valid JPEG frames.
- [x] Run local camera preview at `http://localhost:8001`.
- [x] Tune frame size for usable speed.
- [ ] Add a simple health endpoint to the local camera bridge, e.g. `GET /health`.
- [ ] Add clear startup logging showing serial port, baud rate, frame size, and local URL.
- [ ] Add a command/documented script to start the camera bridge reliably.

Target command:

```bash
cd "/Users/saad/feedback project/camera_serial_localhost"
../.venv/bin/python tools/local_camera_server.py --port /dev/cu.usbserial-11230 --host 127.0.0.1 --http-port 8001
```

### Phase 2: Create Local Backend Skeleton

- [x] Create a local backend folder, e.g. `backend/`.
- [x] Add FastAPI app.
- [x] Add `GET /health`.
- [x] Add `POST /detect`.
- [x] Add `GET /stats`.
- [x] Add `GET /dashboard`.
- [x] Start with fake gesture responses so the frontend/dashboard can be built before ML is ready.

Backend is running locally at:

```text
http://127.0.0.1:8002
```

Dashboard:

```text
http://127.0.0.1:8002/dashboard
```

Initial `/detect` response shape:

```json
{
  "detected": true,
  "rating": "positive",
  "gesture": "thumbs_up",
  "confidence": 0.9
}
```

### Phase 3: Connect Camera Bridge To Backend

- [x] Decide whether backend pulls frames from `http://localhost:8001/jpg` or camera bridge posts frames to backend.
- [x] Recommended first version: backend pulls latest frame from `/jpg` when needed.
- [x] Add a backend endpoint to fetch/process one frame.
- [x] Verify backend receives decodable `320x240` JPEG frames.
- [x] Add logging for frame size and detection latency.

Implemented endpoints:

```text
GET  http://127.0.0.1:8002/camera/frame-info
POST http://127.0.0.1:8002/detect-camera?gesture=thumbs_up
```

Verified example frame:

```text
320x240 JPEG, ~5 KB, fetched from camera bridge in ~200ms
```

### Phase 4: Add Gesture Detection

- [x] Install MediaPipe/OpenCV dependencies.
- [x] Decode JPEG into an OpenCV image.
- [x] Detect hands with MediaPipe Hands.
- [x] Classify thumbs up.
- [x] Classify thumbs down.
- [x] Detect smile using MediaPipe Face Mesh (mouth corner lift + width heuristics).
- [x] Return `detected: false` when no reliable gesture is present.
- [ ] Tune for about 1 meter distance.

Implemented endpoint:

```text
POST http://127.0.0.1:8002/detect-real
```

Current detector status:

```text
MediaPipe Hands first pass is wired up.
Thumbs up/down classification exists.
Smile detection and real-world tuning are still pending.
```

Gesture mapping:

```text
thumbs_up   -> positive
smile       -> positive
thumbs_down -> negative
none        -> no event
```

### Phase 5: Event Logging And Cooldown

- [ ] Add in-memory event list.
- [ ] Log only anonymous event data.
- [ ] Do not store raw images.
- [ ] Add cooldown so a held gesture only counts once.
- [ ] Add simple stability rule: require the same gesture for 2 consecutive detections before logging.

Event shape:

```json
{
  "id": "uuid",
  "rating": "positive",
  "gesture": "thumbs_up",
  "confidence": 0.92,
  "timestamp": "ISO-8601"
}
```

### Phase 6: Dashboard

- [ ] Build `/dashboard` HTML page.
- [ ] Poll `/stats` every second.
- [ ] Show total feedback count.
- [ ] Show positive count.
- [ ] Show negative count.
- [ ] Show latest 10 events.
- [ ] Make it visually demo-friendly.

### Phase 7: Kiosk UI

- [ ] Build a local kiosk page, e.g. `GET /kiosk`.
- [ ] Show camera preview.
- [ ] Show idle prompt: "Enjoyed your visit? Give us a thumbs up."
- [ ] On positive rating: show "Thanks for the love!"
- [ ] On negative rating: show "Sorry we missed it."
- [ ] Return to idle after cooldown.

### Phase 8: Demo Script

- [ ] Open camera preview or kiosk page.
- [ ] Open dashboard in another browser window.
- [ ] Give thumbs up and confirm dashboard increments positive.
- [ ] Give thumbs down and confirm dashboard increments negative.
- [ ] Explain privacy: images are processed live and not stored.
- [ ] Keep a manual fake-event button as demo fallback.

## Recommended Build Order

1. Add backend skeleton with fake `/detect`.
2. Add dashboard and stats.
3. Connect backend to camera bridge.
4. Add MediaPipe gesture detection.
5. Add cooldown/stability.
6. Add polished kiosk UI.
7. Rehearse the demo.

## Important Notes

- USB serial is the transport bottleneck. `320x240` is the current best balance.
- If frame rate becomes more important than quality, use `160x120`.
- If image quality becomes more important than frame rate, use `640x480`.
- For this USB-based version, `localhost` means the laptop, not the ESP32.
- The ESP32 is not hosting the web app in this version.
- The browser talks to the laptop server; the laptop server talks to the ESP32 over serial.

## Existing Reference Files

- `PRD-Gesture-Feedback-Kiosk.md`: original product requirements.
- `ESP32-Implementation-Guide.md`: original deployed/WiFi architecture guide.
- `Tutorial.pdf`: FreeNove hardware tutorial.
- `camera_serial_localhost/`: current USB camera bridge implementation.
- `camera_web_ap/`: earlier ESP32 WiFi access point camera demo.

## Next Action

Start with Phase 2: create the local FastAPI backend skeleton and fake `/detect`, `/stats`, and `/dashboard` endpoints.
