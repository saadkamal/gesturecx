# Product Requirements Document: Gesture Feedback Kiosk

**Project codename:** WaveBack
**Version:** 2.0 (Hackathon MVP — deployed-API architecture)
**Author:** Saad
**Status:** Build-ready
**Target build time:** 4–5 hours
**Hardware:** FreeNove Super Starter Kit for ESP32 (ESP32-WROVER, onboard camera)

---

## 1. The one-line pitch

A contactless customer-feedback kiosk. A camera watches a feedback station; a customer gives a thumbs-up, thumbs-down, or a smile on their way out; the system reads the gesture, thanks them on-screen, and logs the rating. No touchscreen, no app, no friction.

## 2. Why this exists

Every café, restaurant, airport bathroom, and retail store wants feedback, and almost nobody gives it. The current options all have friction: touchscreens are slow and grimy, QR codes require pulling out a phone and typing, and paper forms get ignored. People will happily give a thumbs-up in half a second on their way out the door — they just won't stop and tap a screen.

WaveBack removes the friction entirely. The interaction is glanceable, contactless, and genuinely a little delightful, which is exactly the emotional note you want at the *end* of a customer experience.

## 3. Scope discipline (read this first)

This is a 4–5 hour hackathon build. To stay realistic:

- **The gesture-recognition logic already exists.** Saad has an open-source MediaPipe-based project that detects hands, fingers, facial expressions, thumbs-up, pointing, etc. The team should treat that repo as a **reference and a head start**, not a hard dependency. Read it to understand *how* the detection is done, lift the parts that are useful, but build WaveBack as a clean standalone system. Do not architect it so it can't run without that repo.
- **The "brain" is a deployed cloud service, not a laptop.** MediaPipe runs server-side in a Python service deployed to Railway (or similar). The ESP32 talks to it directly over the internet. There is no laptop in the production loop.
- **No feature beyond Section 6 should be built for the MVP.** Everything else is in the "explicitly out of scope" list (Section 11).

## 4. The core user journey

1. A customer finishes their experience and walks toward the exit.
2. They pass a clearly-placed station with a screen and a camera. The screen shows a friendly prompt: *"Enjoyed your visit? Give us a 👍"*
3. The customer raises a thumbs-up (or thumbs-down, or smiles).
4. Within ~1 second, the screen reacts: it shows the detected rating and a warm confirmation — *"Thanks for the love! 💛"*
5. The rating is sent to the backend and logged. The screen resets to the idle prompt, ready for the next person.

The whole interaction is **2–3 seconds**, contactless, and requires zero instruction.

## 5. System architecture (deployed-API model)

The kiosk is a true thin client. The intelligence lives in a deployed cloud service.

```
┌──────────────────────────┐
│   KIOSK (ESP32-WROVER)    │
│  • onboard camera         │
│  • display (thank-you UI) │
│  • LED / buzzer (optional)│
└───────────┬──────────────┘
            │  WiFi → internet
            │  POST /detect  (a captured frame)
            ▼
┌──────────────────────────────────────────┐
│        CLOUD BACKEND (Railway, etc.)        │
│  Python / FastAPI service                   │
│  • POST /detect  → run MediaPipe on frame   │
│                    → classify gesture       │
│                    → log feedback event     │
│                    → return {rating}        │
│  • GET  /stats   → aggregate counts         │
│  • GET  /dashboard → live stats page        │
│  • in-memory store → SQLite if time         │
└──────────────────────────────────────────┘
            ▲
            │  result {rating: "positive"}
            │
   (ESP32 shows the thank-you for that rating)
```

**Why this architecture is the right one:**
- It's the real-world-correct design — a deployed service any kiosk can hit with just WiFi and a URL.
- It's a stronger demo story: *"This is a live deployed API. The kiosk is a $X board that just needs internet."*
- The dashboard is served from the same backend, so it's live and shareable by URL.

**The one hard boundary:** frames go in, structured feedback events come out and get logged. That boundary is what makes this a product, not a webcam toy.

## 6. Functional requirements (the MVP — build exactly these)

| # | Requirement | Priority | Acceptance criteria |
|---|-------------|----------|---------------------|
| F1 | ESP32 captures frames from onboard camera | Must | Frame captured at QVGA, ready to send |
| F2 | ESP32 POSTs frame to cloud `/detect` over WiFi | Must | Backend receives a decodable image |
| F3 | Backend runs MediaPipe, detects thumbs-up, thumbs-down, smile | Must | Each correctly classified ≥80% at ~1m |
| F4 | Map gesture → rating (👍/smile = positive, 👎 = negative) | Must | Correct rating returned in response |
| F5 | ESP32 shows on-screen confirmation for the returned rating | Must | Friendly message appears within ~1s |
| F6 | Debounce / cooldown so one person = one rating | Must | A held thumbs-up logs exactly once |
| F7 | Backend logs each feedback event | Must | Retrievable via `GET /stats` |
| F8 | Kiosk state machine: idle → detecting → confirmed → cooldown | Must | Screen returns to idle after each rating |
| F9 | Live dashboard served from backend | Should | `/dashboard` shows running counts, updates live |
| F10 | Multi-person handling (see Section 8) | Should | Sensible behaviour with 2+ people in frame |

## 7. The kiosk state machine

The heart of the device firmware. Keep it simple and explicit.

```
        ┌────────┐  gesture detected   ┌───────────┐
        │  IDLE  │ ──────────────────▶ │ DETECTING │
        │ (prompt│                     │ (server    │
        │  shown)│ ◀───── timeout ──── │  confirms) │
        └────────┘                     └─────┬─────┘
            ▲                                 │ rating returned
            │                                 ▼
            │  cooldown done           ┌──────────────┐
            └───────────────────────── │  CONFIRMED   │
                                        │ (thank you,  │
                                        │  event logged)│
                                        └──────────────┘
```

- **IDLE:** show the prompt; periodically capture + send a frame.
- **DETECTING:** server has seen a candidate gesture; require stability (a couple of consecutive positive frames) before confirming, to avoid accidental triggers.
- **CONFIRMED:** lock in the rating, show the thank-you, the event is logged server-side.
- **COOLDOWN:** ignore input for ~3 seconds so the same person walking away doesn't re-trigger, then return to IDLE.

Stability and cooldown can live on either side. Simplest split: the **server** decides "this is a confirmed gesture" (it has the frames), and the **ESP32** enforces the post-confirmation cooldown (it controls the display).

## 8. Multi-person handling

A real kiosk in a doorway sees groups, passers-by, and background motion. The MVP needs a defensible answer.

**MVP rule: "Primary subject only."** The server detects all hands/faces in a frame but acts on only one — the largest (closest) and most centered. Cheap proxy for "the person actually at the kiosk."

**Why it's enough for the demo:** prevents background people registering votes, and it's easy to explain on stage.

**Cooldown protects against double-counting:** once a rating is logged, the ~3s cooldown means a group can't spam ratings.

**Stretch (only if time allows):** sequential ratings — after cooldown, the next person steps up. Do **not** attempt simultaneous multi-person voting for the MVP.

| Situation | MVP behavior |
|-----------|--------------|
| Nobody in frame | Stay IDLE, show prompt |
| Two people both gesturing | Act on nearest/most-centered only |
| Person holds gesture a long time | Log once, cooldown ignores the rest |
| Ambiguous / no clear gesture | Stay DETECTING or fall back to IDLE; never guess |
| Person walks past without gesturing | No false trigger (require gesture stability) |

## 9. Data model

A feedback event is deliberately tiny:

```json
{
  "id": "uuid",
  "rating": "positive | negative",
  "gesture": "thumbs_up | thumbs_down | smile",
  "confidence": 0.0,
  "timestamp": "ISO-8601",
  "session_hint": "optional, e.g. nearest-subject bbox id"
}
```

`GET /stats` returns aggregates:
```json
{
  "total": 0,
  "positive": 0,
  "negative": 0,
  "by_gesture": { "thumbs_up": 0, "thumbs_down": 0, "smile": 0 },
  "last_10": [ /* recent events */ ]
}
```

## 10. The demo script (how you win the room)

Plan the literal 90 seconds:
1. **Frame the problem (10s):** "Everyone wants feedback. Nobody taps the screen."
2. **Live demo (40s):** Walk up to the kiosk. Thumbs-up → "Thanks for the love." Thumbs-down → "Sorry we missed the mark." Let the audience see it react in real time on the ESP32's own screen.
3. **Show the dashboard (20s):** Open the live `/dashboard` URL on the big screen — counts tick up as you vote. This is the "it's a real deployed system" moment.
4. **The pitch (20s):** "Contactless, instant, zero-instruction feedback for any physical space — running on a deployed API and a board that costs pocket change. Any kiosk just needs WiFi and a URL."

The live dashboard updating is the single most convincing element. Prioritize F9.

## 11. Explicitly out of scope (do NOT build tomorrow)

- User accounts, auth, or identity
- Storing or transmitting video for any purpose beyond the instant of detection (privacy — see Section 12)
- Multiple languages / localization
- Analytics beyond simple counts
- Simultaneous multi-person voting
- Scaling / load concerns
- Customizable prompts/branding admin panel
- Any demographic estimation (ethics and accuracy minefield — don't)

## 12. Privacy stance (have an answer ready)

Judges and real customers will ask. The answer is clean: **no images are stored.** A frame is sent to the backend, processed in memory to extract a gesture, then discarded. Only an anonymous rating event (a thumbs-up at a timestamp) is logged. Build it this way and say it clearly — it's both right and a strong talking point. (If you want to go further: detect on-device-adjacent by only sending frames when motion is present. Stretch only.)

## 13. Tech stack (optimized for speed + deploy-ready)

| Layer | Recommendation | Why |
|-------|----------------|-----|
| Detection | MediaPipe (Python) server-side | Runs in the cloud container; reuse Saad's reference logic |
| Backend | Python + FastAPI | One service, a few endpoints; easy MediaPipe integration |
| Hosting | Railway (or Render / Fly) | Public HTTPS endpoint the ESP32 hits directly |
| Store | In-memory dict → SQLite if time | Don't over-engineer persistence |
| Dashboard | A page served by the same backend | Live, shareable by URL |
| Firmware | Arduino-ESP32 or MicroPython | Capture + POST + display loop (see implementation guide) |

## 14. Build order (always have something working)

1. **Hour 1:** FastAPI service with `/detect` running MediaPipe locally; test by POSTing a saved image, confirm it returns the right gesture. Deploy the skeleton to Railway early so you're not debugging deploys at hour 5.
2. **Hour 2:** ESP32 captures a frame and POSTs it to the deployed `/detect`; print the returned rating over serial. (Camera → cloud → result round trip proven.)
3. **Hour 3:** Kiosk state machine + thank-you UI on the ESP32 display. The kiosk *feels* alive.
4. **Hour 4:** `/stats` + live `/dashboard` + "primary subject" logic + cooldown. Polish visuals.
5. **Hour 5:** Buffer. Rehearse the demo. Fix the one flaky thing.

**Keep a fallback.** If the onboard-camera path gets flaky on venue WiFi, fall back to a laptop webcam hitting the same deployed `/detect`, or simulate the kiosk entirely. The deployed backend stays identical either way — only the camera source changes.
