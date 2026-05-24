# ESP32 Implementation Guide: Gesture Feedback Kiosk (WaveBack)

**Audience:** A teammate who knows ESP32 / embedded work.
**Hardware:** FreeNove Super Starter Kit for ESP32 — **ESP32-WROVER board with onboard camera**, plus the kit's display, LEDs, buzzer, jumpers, breadboard.
**Architecture:** The ESP32 is a **thin client**. It captures a frame on its onboard camera, POSTs it to a **deployed cloud API** (Railway/Render/Fly), gets back a gesture rating, and shows a thank-you on its display. No laptop in the loop.

---

## 1. The mental model (one paragraph)

The ESP32 does two things: **capture** (onboard camera) and **display** (thank-you UI). It does **not** run the AI. MediaPipe gesture detection runs in a Python service deployed to the cloud. The board talks to that service directly over WiFi. So the board's whole job is: grab a frame → POST it → read the returned rating → show the message → cooldown → repeat.

**Do NOT attempt on-device gesture ML (TFLite-Micro).** Hand/face landmark detection at useful accuracy will not fit the timeline. The cloud does the thinking.

---

## 2. The contract with the backend (agree this first)

This is the only thing you must agree with whoever builds the cloud service.

**Request — ESP32 → server:**
```
POST https://<your-app>.up.railway.app/detect
Content-Type: image/jpeg        (raw JPEG body)
   — or —
Content-Type: application/json   { "image_b64": "<base64 jpeg>" }
```

**Response — server → ESP32:**
```json
{
  "detected": true,
  "rating": "positive",          // "positive" | "negative" | null
  "gesture": "thumbs_up",        // thumbs_up | thumbs_down | smile | null
  "confidence": 0.92
}
```

When `detected` is true and `rating` is non-null, the board confirms: show the thank-you, then enter cooldown.

Raw JPEG body is lighter than base64 — prefer it if the server accepts it.

---

## 3. Capture cadence & sizing (this keeps it fast)

- **Resolution:** QVGA (320×240). MediaPipe hand detection doesn't need more, and small frames keep the round trip quick over venue WiFi.
- **Cadence:** don't stream. In IDLE, capture + POST one frame every ~400–600ms. That's plenty for a walk-up interaction and keeps bandwidth and cost sane.
- **JPEG quality:** moderate (the camera driver's default JPEG is fine). Smaller = faster round trip.

---

## 4. Wiring (FreeNove kit)

The ESP32-WROVER has the camera onboard, so no camera wiring. For the display + feedback outputs, use kit parts:

**If using the kit's OLED (SSD1306, I²C):**
| OLED pin | ESP32 pin |
|----------|-----------|
| VCC | 3V3 |
| GND | GND |
| SDA | GPIO 21 (default I²C SDA) |
| SCL | GPIO 22 (default I²C SCL) |

**Optional feedback parts from the kit:**
- LED (green) on a free GPIO → resistor → LED → GND (positive confirmation)
- Active buzzer on a free GPIO (pleasant tone on confirm)

> Pin caution: the WROVER camera uses a lot of GPIOs internally. Pick display/LED/buzzer pins that are NOT used by the camera interface. Check the FreeNove camera example's pin map first and choose free pins from there. When in doubt, the kit's own camera + I²C example shows a known-good combination.

---

## 5. Backend side (for the person building the cloud service)

A minimal FastAPI service. MediaPipe runs here, in the cloud container.

```python
# app.py  (deploy to Railway/Render/Fly)
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, HTMLResponse
import mediapipe as mp
import cv2, numpy as np, uuid, datetime

app = FastAPI()
EVENTS = []  # in-memory store; swap for SQLite if time allows

hands = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=4)

def classify(frame_bgr):
    # 1) detect hands; 2) pick PRIMARY subject (largest/most-centered);
    # 3) classify thumbs_up / thumbs_down (and smile via face mesh if added).
    # Reuse Saad's reference logic here. Return (gesture, confidence) or (None, 0).
    ...
    return None, 0.0

@app.post("/detect")
async def detect(request: Request):
    body = await request.body()                       # raw JPEG
    arr = np.frombuffer(body, np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    gesture, conf = classify(frame)
    rating = None
    if gesture in ("thumbs_up", "smile"): rating = "positive"
    elif gesture == "thumbs_down":        rating = "negative"
    if rating:
        EVENTS.append({
            "id": str(uuid.uuid4()), "rating": rating, "gesture": gesture,
            "confidence": conf, "timestamp": datetime.datetime.utcnow().isoformat()
        })
    return JSONResponse({"detected": rating is not None,
                         "rating": rating, "gesture": gesture, "confidence": conf})

@app.get("/stats")
def stats():
    pos = sum(1 for e in EVENTS if e["rating"] == "positive")
    neg = sum(1 for e in EVENTS if e["rating"] == "negative")
    return {"total": len(EVENTS), "positive": pos, "negative": neg,
            "last_10": EVENTS[-10:]}

@app.get("/dashboard", response_class=HTMLResponse)
def dashboard():
    # tiny HTML page that polls /stats every second and renders counts
    ...
```

Deploy notes:
- **Deploy the skeleton early** so you're not debugging the platform at hour 5.
- **Cold starts:** free tiers may sleep the container; hit it once right before the demo to warm it.
- MediaPipe + OpenCV install fine in a standard Python container; pin versions in `requirements.txt`.

---

## 6. Reference firmware (ESP32-WROVER, Arduino, capture → POST → display)

Skeleton — adjust pins, WiFi, and the deployed URL. Uses the ESP32 camera driver, HTTPClient, ArduinoJson, Adafruit SSD1306 + GFX.

```cpp
#include <WiFi.h>
#include <HTTPClient.h>
#include <ArduinoJson.h>
#include "esp_camera.h"
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>

// ---- camera pin map: USE THE FREENOVE WROVER PIN MAP FROM THEIR EXAMPLE ----
// (Fill these from the kit's camera example — they are board-specific.)
// #define PWDN_GPIO_NUM ...  etc.

#define SCREEN_WIDTH 128
#define SCREEN_HEIGHT 64
Adafruit_SSD1306 display(SCREEN_WIDTH, SCREEN_HEIGHT, &Wire, -1);

const char* WIFI_SSID = "VENUE_WIFI";
const char* WIFI_PASS = "VENUE_PASS";
const char* DETECT_URL = "https://YOUR-APP.up.railway.app/detect";

const int LED_PIN = 12;     // pick a pin NOT used by the camera
const int BUZZER_PIN = 13;  // pick a pin NOT used by the camera

unsigned long lastShot = 0;
const unsigned long SHOT_MS = 500;        // capture cadence
bool inCooldown = false;
unsigned long cooldownUntil = 0;

void showIdle() {
  display.clearDisplay();
  display.setTextSize(2); display.setCursor(0, 8);
  display.println("Enjoyed"); display.println("your visit?");
  display.setTextSize(1); display.setCursor(0, 52);
  display.println("Thumbs up to tell us!");
  display.display();
}

void showThanks(bool positive) {
  display.clearDisplay();
  display.setTextSize(2); display.setCursor(0, 16);
  if (positive) { display.println("Thanks for"); display.println("the love!"); digitalWrite(LED_PIN, HIGH); }
  else          { display.println("Sorry we");   display.println("missed it."); }
  display.display();
  tone(BUZZER_PIN, positive ? 880 : 300, 150);
  delay(2500);
  digitalWrite(LED_PIN, LOW);
  showIdle();
}

void setupCamera() {
  camera_config_t config;
  // ... fill from FreeNove example ...
  config.frame_size   = FRAMESIZE_QVGA;   // 320x240
  config.pixel_format = PIXFORMAT_JPEG;
  config.jpeg_quality = 12;               // lower number = higher quality/larger
  config.fb_count     = 1;
  if (esp_camera_init(&config) != ESP_OK) { Serial.println("camera init failed"); }
}

void postFrame() {
  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb) { Serial.println("capture failed"); return; }

  HTTPClient http;
  http.begin(DETECT_URL);
  http.addHeader("Content-Type", "image/jpeg");
  int code = http.POST(fb->buf, fb->len);       // raw JPEG body
  if (code == 200) {
    StaticJsonDocument<256> doc;
    if (!deserializeJson(doc, http.getString())) {
      bool detected = doc["detected"] | false;
      const char* rating = doc["rating"] | "null";
      if (detected && String(rating) != "null") {
        showThanks(String(rating) == "positive");
        inCooldown = true;
        cooldownUntil = millis() + 3000;         // 3s cooldown
      }
    }
  }
  http.end();
  esp_camera_fb_return(fb);
}

void setup() {
  Serial.begin(115200);
  pinMode(LED_PIN, OUTPUT); pinMode(BUZZER_PIN, OUTPUT);
  Wire.begin(21, 22);
  display.begin(SSD1306_SWITCHCAPVCC, 0x3C);
  display.setTextColor(SSD1306_WHITE);
  showIdle();
  setupCamera();
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  while (WiFi.status() != WL_CONNECTED) { delay(300); Serial.print("."); }
  Serial.println("\nWiFi connected");
}

void loop() {
  if (inCooldown) { if (millis() > cooldownUntil) inCooldown = false; return; }
  if (millis() - lastShot < SHOT_MS) return;
  lastShot = millis();
  if (WiFi.status() == WL_CONNECTED) postFrame();
}
```

**Notes for whoever implements this:**
- The camera pin map is board-specific. Copy it verbatim from the FreeNove WROVER camera example rather than guessing — wrong pins = camera init fails.
- Pick LED/buzzer pins that the camera doesn't use. The WROVER camera claims many GPIOs.
- `tone()` may need a `ledcWriteTone` replacement depending on the core version. If it won't compile, swap it.
- Keep WiFi creds + the deployed URL at the very top so they're trivial to change at the venue.
- Prove the round trip (capture → POST → printed rating over serial) **before** wiring up the display. Debug one thing at a time.

---

## 7. MicroPython alternative

The FreeNove kit ships MicroPython examples and the event mentions a MicroPython quickstart (aiko_engine_mp). If the team prefers MicroPython: same flow — `camera.capture()` → `urequests.post(DETECT_URL, data=jpeg)` → parse JSON → drive the display via the kit's display driver. Use whichever language the hardware person is faster in; the backend contract is identical.

---

## 8. Failure modes to plan for at the venue

| Risk | Mitigation |
|------|------------|
| Venue WiFi is slow / flaky | QVGA frames, 500ms cadence; test round-trip latency early |
| Cloud cold start | Warm the endpoint with one request right before demoing |
| Camera init fails | Use the exact FreeNove pin map; confirm with their camera example first |
| Display/LED pin clashes with camera | Choose pins from the free set in the camera example |
| Onboard-camera streaming gets unreliable on stage | Fall back to a laptop webcam POSTing to the SAME `/detect` endpoint, or simulate the kiosk in-browser |

**The deployed backend never changes** across these fallbacks — only the camera source does. That's the safety net: keep the simulated/laptop path ready so the ESP32 is never a single point of demo failure.

---

## 9. What to tell the hardware teammate in one sentence

"Use the FreeNove WROVER's onboard camera to grab a QVGA frame every half-second, POST it to our deployed `/detect` URL, and when the response says a gesture was detected, show the thank-you on the OLED and blink the LED — all the AI runs in the cloud, the board just captures and displays."
