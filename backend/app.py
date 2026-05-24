from datetime import datetime, timezone
from pathlib import Path
import threading
import time
from typing import Any, Literal, Optional
from urllib.request import urlopen
from uuid import uuid4

import cv2
from fastapi import FastAPI, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
import mediapipe as mp
import numpy as np
from pydantic import BaseModel, Field
import qrcode
import qrcode.image.svg


Rating = Literal["positive", "negative"]
Gesture = Literal["thumbs_up", "thumbs_down", "smile", "negative_face", "none"]


class DetectResponse(BaseModel):
    detected: bool
    rating: Optional[Rating]
    gesture: Optional[Gesture]
    confidence: float


class FeedbackEvent(BaseModel):
    id: str
    rating: Rating
    gesture: Gesture
    confidence: float
    timestamp: str


class CameraFrameInfo(BaseModel):
    source_url: str
    bytes: int
    width: Optional[int]
    height: Optional[int]
    fetch_ms: int


class DetectionDebug(BaseModel):
    hand_count: int
    face_detected: bool = False
    reason: str
    folded_count: Optional[int] = None
    thumb_dx: Optional[float] = None
    thumb_dy: Optional[float] = None
    up_score: Optional[int] = None
    down_score: Optional[int] = None
    smile_score: Optional[float] = None
    negative_score: Optional[float] = None
    corner_lift: Optional[float] = None
    mouth_width: Optional[float] = None
    mouth_ratio: Optional[float] = None


class CameraDetectResponse(DetectResponse):
    frame: CameraFrameInfo
    debug: Optional[DetectionDebug] = None


class DetectionSettings(BaseModel):
    gesture_cooldown_sec: float = Field(
        4.0,
        ge=0,
        le=60,
        description="Seconds before the same gesture can be counted again.",
    )
    thumb_up_min_score: int = Field(
        3,
        ge=1,
        le=5,
        description="Thumb-up score required. Lower = easier to trigger.",
    )
    thumb_down_min_score: int = Field(
        3,
        ge=1,
        le=5,
        description="Thumb-down score required. Lower = easier to trigger.",
    )
    smile_mouth_ratio_min: float = Field(
        0.38,
        ge=0.2,
        le=0.6,
        description="Minimum mouth-to-face width ratio for a smile.",
    )
    smile_mouth_width_min: float = Field(
        0.115,
        ge=0.05,
        le=0.25,
        description="Minimum mouth width for a smile.",
    )
    smile_score_min: float = Field(
        14.0,
        ge=1,
        le=40,
        description="Composite smile score threshold.",
    )
    smile_wide_mouth_width_min: float = Field(
        0.135,
        ge=0.08,
        le=0.3,
        description="Wide-mouth smile width shortcut.",
    )
    smile_wide_score_min: float = Field(
        16.0,
        ge=1,
        le=40,
        description="Wide-mouth smile score shortcut.",
    )
    smile_corner_lift_min: float = Field(
        0.012,
        ge=0,
        le=0.08,
        description="Minimum corner lift for corner-based smile detection.",
    )
    smile_corner_ratio_min: float = Field(
        0.34,
        ge=0.15,
        le=0.6,
        description="Mouth ratio for corner-based smile detection.",
    )
    smile_corner_width_min: float = Field(
        0.105,
        ge=0.05,
        le=0.25,
        description="Mouth width for corner-based smile detection.",
    )
    negative_downturn_strict: float = Field(
        0.032,
        ge=0.005,
        le=0.1,
        description="Strong mouth downturn required (strict negative face).",
    )
    negative_downturn_relaxed: float = Field(
        0.024,
        ge=0.005,
        le=0.1,
        description="Relaxed mouth downturn with brow tension.",
    )
    negative_brow_tension_min: float = Field(
        0.018,
        ge=0.005,
        le=0.08,
        description="Minimum brow tension for relaxed negative face.",
    )
    negative_brow_tension_strict: float = Field(
        0.025,
        ge=0.005,
        le=0.08,
        description="Strong brow tension for strict negative face.",
    )
    negative_score_strict: float = Field(
        5.4,
        ge=0.5,
        le=20,
        description="Negative score for strict downturn path.",
    )
    negative_score_relaxed: float = Field(
        5.8,
        ge=0.5,
        le=20,
        description="Negative score for brow-tension paths.",
    )
    negative_compact_mouth_width_max: float = Field(
        0.118,
        ge=0.05,
        le=0.25,
        description="Mouth must be narrower than this for compact-mouth negative.",
    )
    negative_compact_mouth_ratio_max: float = Field(
        0.32,
        ge=0.1,
        le=0.6,
        description="Mouth ratio must be below this for compact-mouth negative.",
    )
    negative_brow_mouth_ratio_max: float = Field(
        0.28,
        ge=0.1,
        le=0.6,
        description="Mouth ratio cap when using brow-tension negative path.",
    )
    negative_mouth_open_max: float = Field(
        0.018,
        ge=0.005,
        le=0.06,
        description="Mouth openness below this counts as compressed/sad.",
    )


DETECTION_SETTINGS_FIELD_HELP: dict[str, dict[str, str]] = {
    "gesture_cooldown_sec": {
        "label": "Repeat gesture cooldown (seconds)",
        "summary": "Blocks the same gesture from being counted twice in a row.",
        "help": (
            "Example: 4 means after a smile is counted, another smile won't count for 4 seconds.\n\n"
            "Too many duplicate counts from one person? Increase (try 6–8).\n"
            "Legitimate gestures not registering often enough? Decrease (try 2–3)."
        ),
    },
    "thumb_up_min_score": {
        "label": "Thumbs up — minimum score",
        "summary": "How many thumb-up cues must match (1 = easiest, 5 = strictest).",
        "help": (
            "Example: 3 = default. The system checks thumb position, direction, and folded fingers.\n\n"
            "Thumbs up missed too often? Lower to 2.\n"
            "False positive thumbs up? Raise to 4."
        ),
    },
    "thumb_down_min_score": {
        "label": "Thumbs down — minimum score",
        "summary": "How many thumb-down cues must match (1 = easiest, 5 = strictest).",
        "help": (
            "Example: 3 = default.\n\n"
            "Thumbs down missed? Lower to 2.\n"
            "Random hand poses counted as thumbs down? Raise to 4."
        ),
    },
    "smile_mouth_ratio_min": {
        "label": "Smile — mouth width vs face",
        "summary": "How wide the mouth looks compared to the face (0.38 ≈ clear smile).",
        "help": (
            "Example: 0.38 = needs a fairly wide mouth relative to the face.\n\n"
            "Smiles not detected (neutral face only)? Lower to 0.34–0.36.\n"
            "Neutral faces counted as smiles? Raise to 0.40–0.42."
        ),
    },
    "smile_mouth_width_min": {
        "label": "Smile — minimum mouth width",
        "summary": "Absolute mouth width on the face mesh.",
        "help": (
            "Example: 0.115 works for the ESP32 camera at arm's length.\n\n"
            "Smiles missed at distance? Lower to 0.10.\n"
            "False smile triggers? Raise to 0.12–0.13."
        ),
    },
    "smile_score_min": {
        "label": "Smile — overall score",
        "summary": "Combined smile strength (shown as smile= in debug line).",
        "help": (
            "Watch the debug line: smile=12 means below default threshold 14.\n\n"
            "People smile but nothing counts? Lower to 12–13.\n"
            "Too many false smiles? Raise to 16–18."
        ),
    },
    "smile_wide_mouth_width_min": {
        "label": "Smile — big grin width shortcut",
        "summary": "Very wide mouths can count as smile with a higher score bar.",
        "help": (
            "Example: wide grin with mouth width 0.14+ can pass even if other checks are borderline.\n\n"
            "Big laughs not counting? Lower wide width to 0.12 or lower wide score.\n"
            "Open mouths without smiling counted? Raise wide score to 18+."
        ),
    },
    "smile_wide_score_min": {
        "label": "Smile — big grin score shortcut",
        "summary": "Score needed when the mouth is very wide.",
        "help": (
            "Pairs with 'big grin width shortcut' above.\n\n"
            "False positives on talking/yawning? Raise to 18–20.\n"
            "Only huge grins detected? Lower to 14–15."
        ),
    },
    "smile_corner_lift_min": {
        "label": "Smile — corner lift",
        "summary": "How much mouth corners turn up (subtle smiles).",
        "help": (
            "Example: 0.012 catches a light smile; 0.02 needs a stronger one.\n\n"
            "Subtle smiles missed? Lower to 0.008–0.010.\n"
            "Neutral face triggers smile? Raise to 0.015+."
        ),
    },
    "smile_corner_ratio_min": {
        "label": "Smile — corner path mouth ratio",
        "summary": "Mouth width ratio when using corner-lift detection.",
        "help": (
            "Used together with corner lift for a third way to detect smiles.\n\n"
            "Corner smiles missed? Lower to 0.30–0.32.\n"
            "False smiles? Raise to 0.36+."
        ),
    },
    "smile_corner_width_min": {
        "label": "Smile — corner path mouth width",
        "summary": "Mouth width when using corner-lift detection.",
        "help": (
            "Example: 0.105 for a small lifted-corner smile.\n\n"
            "Light smiles missed? Lower to 0.09.\n"
            "False positives? Raise to 0.11+."
        ),
    },
    "negative_downturn_strict": {
        "label": "Sad face — strong frown",
        "summary": "How downturned the mouth must be (strict path).",
        "help": (
            "Example: 0.032 = clear frown. Check neg= in the debug line.\n\n"
            "Kiosk says 'sorry' too often? Raise to 0.036–0.040.\n"
            "Obvious frowns missed? Lower to 0.028."
        ),
    },
    "negative_downturn_relaxed": {
        "label": "Sad face — mild frown + brows",
        "summary": "Lower downturn when brows also look tense.",
        "help": (
            "Second path: mild frown plus furrowed brows.\n\n"
            "Too many false negatives? Raise this and brow tension values.\n"
            "Angry/sad faces missed? Lower slightly (0.020–0.022)."
        ),
    },
    "negative_brow_tension_min": {
        "label": "Sad face — brow tension (relaxed path)",
        "summary": "How furrowed the brows must look with a mild frown.",
        "help": (
            "Example: 0.018 = noticeable brow furrow.\n\n"
            "Neutral face triggers sorry? Raise to 0.022–0.025.\n"
            "Frown + brow anger missed? Lower to 0.014."
        ),
    },
    "negative_brow_tension_strict": {
        "label": "Sad face — brow tension (strict path)",
        "summary": "Strong brow furrow without a big frown.",
        "help": (
            "Third path: tense brows and a tight/closed mouth.\n\n"
            "False sorry on concentrating faces? Raise to 0.028+.\n"
            "Frustrated look missed? Lower to 0.020."
        ),
    },
    "negative_score_strict": {
        "label": "Sad face — strict score",
        "summary": "Overall negative score for the strong frown path (neg= in debug).",
        "help": (
            "Example: neg=6.2 passes at default 5.4; neg=5.0 does not.\n\n"
            "Too many false sorry messages? Raise to 6.5–7.5.\n"
            "Clear frowns ignored? Lower to 4.5–5.0."
        ),
    },
    "negative_score_relaxed": {
        "label": "Sad face — relaxed score",
        "summary": "Score needed for brow-tension paths.",
        "help": (
            "Used with mild frown or strict brow paths.\n\n"
            "Sorry screen too sensitive? Raise to 6.5–7.0.\n"
            "Sad faces not offering coupon? Lower to 5.0–5.5."
        ),
    },
    "negative_compact_mouth_width_max": {
        "label": "Sad face — max mouth width",
        "summary": "Frown must be on a relatively small/tight mouth.",
        "help": (
            "Example: 0.118 — wide open mouths won't count as sad (avoids yawn/laugh false negatives).\n\n"
            "Laughing triggers sorry? Lower to 0.11.\n"
            "Sad with open mouth missed? Raise to 0.13."
        ),
    },
    "negative_compact_mouth_ratio_max": {
        "label": "Sad face — max mouth ratio",
        "summary": "Mouth must be narrow relative to face for frown detection.",
        "help": (
            "Example: 0.32 filters out wide-mouth expressions.\n\n"
            "False sorry on neutral faces? Lower to 0.28–0.30.\n"
            "Sad face missed? Raise to 0.34–0.36."
        ),
    },
    "negative_brow_mouth_ratio_max": {
        "label": "Sad face — brow path mouth ratio",
        "summary": "Mouth ratio cap when using brow-tension only.",
        "help": (
            "Tightens brow-only negative detection.\n\n"
            "Sorry too often from brow path? Lower to 0.24–0.26.\n"
            "Brow anger missed? Raise to 0.30."
        ),
    },
    "negative_mouth_open_max": {
        "label": "Sad face — max mouth openness",
        "summary": "Mouth must be fairly closed to look 'compressed/sad'.",
        "help": (
            "Example: 0.018 — open talking mouth won't count as sad.\n\n"
            "Yawning/talking triggers sorry? Lower to 0.014–0.016.\n"
            "Sad with parted lips missed? Raise to 0.020–0.022."
        ),
    },
}


DETECTION_SETTINGS_UI_GROUPS: list[dict[str, Any]] = [
    {
        "id": "general",
        "title": "General",
        "description": "Tip: watch the debug line under the camera while you tweak — numbers update live.",
        "fields": ["gesture_cooldown_sec"],
    },
    {
        "id": "positive_smile",
        "title": "Positive — Smile",
        "description": "False positive smiles? Raise values. Real smiles missed? Lower values.",
        "fields": [
            "smile_mouth_ratio_min",
            "smile_mouth_width_min",
            "smile_score_min",
            "smile_wide_mouth_width_min",
            "smile_wide_score_min",
            "smile_corner_lift_min",
            "smile_corner_ratio_min",
            "smile_corner_width_min",
        ],
    },
    {
        "id": "positive_thumbs",
        "title": "Positive — Thumbs up",
        "description": "False positive thumbs up? Raise score. Missed thumbs up? Lower score (min 1).",
        "fields": ["thumb_up_min_score"],
    },
    {
        "id": "negative_thumbs",
        "title": "Negative — Thumbs down",
        "description": "False positive thumbs down? Raise score. Missed thumbs down? Lower score (min 1).",
        "fields": ["thumb_down_min_score"],
    },
    {
        "id": "negative_face",
        "title": "Negative — Sad / angry face",
        "description": "Kiosk showing sorry too often? Raise downturn & score values. Sad faces ignored? Lower them.",
        "fields": [
            "negative_downturn_strict",
            "negative_downturn_relaxed",
            "negative_brow_tension_min",
            "negative_brow_tension_strict",
            "negative_score_strict",
            "negative_score_relaxed",
            "negative_compact_mouth_width_max",
            "negative_compact_mouth_ratio_max",
            "negative_brow_mouth_ratio_max",
            "negative_mouth_open_max",
        ],
    },
]


app = FastAPI(title="GestureCX Backend", version="0.1.0")

STATIC_DIR = Path(__file__).resolve().parent / "static"
if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

EVENTS: list[FeedbackEvent] = []
DETECTION_SETTINGS_PATH = Path(__file__).resolve().parent / "detection_settings.json"
_last_recorded_at: float = 0.0
_last_recorded_gesture: Optional[Gesture] = None
CAMERA_JPG_URL = "http://127.0.0.1:8001/jpg"
CAMERA_STREAM_URL = "http://127.0.0.1:8001/stream"
COUPON_CODE = "WAVEBACK10"
COUPON_QR_PAYLOAD = "WaveBack coupon: WAVEBACK10 - $10 off your next visit"
MP_HANDS = mp.solutions.hands.Hands(
    static_image_mode=True,
    model_complexity=1,
    max_num_hands=2,
    min_detection_confidence=0.35,
    min_tracking_confidence=0.5,
)
MP_DRAWING = mp.solutions.drawing_utils
MP_DRAWING_STYLES = mp.solutions.drawing_styles
MP_HAND_CONNECTIONS = mp.solutions.hands.HAND_CONNECTIONS
MP_PROCESS_LOCK = threading.Lock()
MP_FACE_MESH = mp.solutions.face_mesh.FaceMesh(
    static_image_mode=True,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.25,
    min_tracking_confidence=0.4,
)
MP_FACE_CONNECTIONS = mp.solutions.face_mesh.FACEMESH_CONTOURS

GESTURE_TO_RATING: dict[str, Rating] = {
    "thumbs_up": "positive",
    "smile": "positive",
    "thumbs_down": "negative",
    "negative_face": "negative",
}


def load_detection_settings() -> DetectionSettings:
    if DETECTION_SETTINGS_PATH.exists():
        try:
            return DetectionSettings.model_validate_json(DETECTION_SETTINGS_PATH.read_text())
        except Exception:
            pass
    return DetectionSettings()


def save_detection_settings(settings: DetectionSettings) -> None:
    DETECTION_SETTINGS_PATH.write_text(settings.model_dump_json(indent=2))


DETECTION_SETTINGS = load_detection_settings()


def get_detection_settings() -> DetectionSettings:
    return DETECTION_SETTINGS


def set_detection_settings(settings: DetectionSettings) -> DetectionSettings:
    global DETECTION_SETTINGS
    DETECTION_SETTINGS = settings
    save_detection_settings(settings)
    return DETECTION_SETTINGS


def detection_settings_payload() -> dict[str, Any]:
    schema = DetectionSettings.model_json_schema()
    properties = schema.get("properties", {})
    groups: list[dict[str, Any]] = []
    for group in DETECTION_SETTINGS_UI_GROUPS:
        fields: list[dict[str, Any]] = []
        for key in group["fields"]:
            field_schema = properties.get(key, {})
            field_help = DETECTION_SETTINGS_FIELD_HELP.get(key, {})
            fields.append(
                {
                    "key": key,
                    "label": field_help.get("label", key.replace("_", " ")),
                    "summary": field_help.get("summary", field_schema.get("description", "")),
                    "help": field_help.get(
                        "help",
                        field_schema.get("description", "Adjust and watch the live preview."),
                    ),
                    "minimum": field_schema.get("minimum"),
                    "maximum": field_schema.get("maximum"),
                    "step": 1 if field_schema.get("type") == "integer" else 0.001,
                }
            )
        groups.append(
            {
                "id": group["id"],
                "title": group["title"],
                "description": group["description"],
                "fields": fields,
            }
        )
    return {
        "settings": DETECTION_SETTINGS.model_dump(),
        "defaults": DetectionSettings().model_dump(),
        "groups": groups,
        "live_update": True,
    }


def classify_fake_gesture(gesture: str) -> DetectResponse:
    normalized = gesture.strip().lower()
    if normalized in ("none", "no_gesture", "unknown", ""):
        return DetectResponse(detected=False, rating=None, gesture=None, confidence=0.0)

    rating = GESTURE_TO_RATING.get(normalized)
    if rating is None:
        return DetectResponse(detected=False, rating=None, gesture=None, confidence=0.0)

    return DetectResponse(
        detected=True,
        rating=rating,
        gesture=normalized,  # type: ignore[arg-type]
        confidence=0.9,
    )


def record_event(result: DetectResponse) -> Optional[FeedbackEvent]:
    global _last_recorded_at, _last_recorded_gesture

    if not result.detected or result.rating is None or result.gesture is None:
        return None

    settings = get_detection_settings()
    now = time.perf_counter()
    if (
        result.gesture == _last_recorded_gesture
        and (now - _last_recorded_at) < settings.gesture_cooldown_sec
    ):
        return None

    event = FeedbackEvent(
        id=str(uuid4()),
        rating=result.rating,
        gesture=result.gesture,
        confidence=result.confidence,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )
    EVENTS.append(event)
    _last_recorded_at = now
    _last_recorded_gesture = result.gesture
    return event


def jpeg_dimensions(data: bytes) -> tuple[Optional[int], Optional[int]]:
    if not data.startswith(b"\xff\xd8"):
        return None, None

    index = 2
    while index + 9 < len(data):
        if data[index] != 0xFF:
            index += 1
            continue

        marker = data[index + 1]
        index += 2

        while marker == 0xFF and index < len(data):
            marker = data[index]
            index += 1

        if marker in (0xD8, 0xD9):
            continue

        if index + 2 > len(data):
            return None, None

        segment_length = int.from_bytes(data[index : index + 2], "big")
        if segment_length < 2 or index + segment_length > len(data):
            return None, None

        # SOF markers carry JPEG dimensions.
        if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            height = int.from_bytes(data[index + 3 : index + 5], "big")
            width = int.from_bytes(data[index + 5 : index + 7], "big")
            return width, height

        index += segment_length

    return None, None


class CameraUnavailableError(Exception):
    pass


def fetch_camera_jpeg() -> tuple[bytes, CameraFrameInfo]:
    started = time.perf_counter()
    try:
        with urlopen(CAMERA_JPG_URL, timeout=8) as response:
            frame = response.read()
    except Exception as exc:
        raise CameraUnavailableError(str(exc)) from exc

    width, height = jpeg_dimensions(frame)
    info = CameraFrameInfo(
        source_url=CAMERA_JPG_URL,
        bytes=len(frame),
        width=width,
        height=height,
        fetch_ms=round((time.perf_counter() - started) * 1000),
    )
    return frame, info


def fetch_camera_frame() -> CameraFrameInfo:
    try:
        _, info = fetch_camera_jpeg()
        return info
    except CameraUnavailableError:
        return CameraFrameInfo(
            source_url=CAMERA_JPG_URL,
            bytes=0,
            width=None,
            height=None,
            fetch_ms=0,
        )


def placeholder_frame_bgr(message: str) -> np.ndarray:
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    cv2.putText(
        frame,
        message,
        (8, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (0, 0, 255),
        1,
        cv2.LINE_AA,
    )
    return frame


def encode_frame_jpeg(frame_bgr: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        raise RuntimeError("failed to encode placeholder frame")
    return encoded.tobytes()


def decode_jpeg(jpeg: bytes) -> Optional[np.ndarray]:
    data = np.frombuffer(jpeg, dtype=np.uint8)
    frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if frame is None:
        return None
    return frame


def classify_hand_landmarks(hand_landmarks: Any, hand_count: int) -> tuple[DetectResponse, DetectionDebug]:
    landmarks = hand_landmarks.landmark
    wrist = landmarks[0]
    thumb_tip = landmarks[4]
    thumb_ip = landmarks[3]
    thumb_mcp = landmarks[2]

    index_folded = landmarks[8].y > landmarks[6].y
    middle_folded = landmarks[12].y > landmarks[10].y
    ring_folded = landmarks[16].y > landmarks[14].y
    pinky_folded = landmarks[20].y > landmarks[18].y
    folded_count = sum([index_folded, middle_folded, ring_folded, pinky_folded])

    thumb_dy = thumb_tip.y - thumb_mcp.y
    thumb_dx = abs(thumb_tip.x - thumb_mcp.x)

    finger_tip_ids = [8, 12, 16, 20]
    fingers_below_thumb = sum(thumb_tip.y < landmarks[index].y for index in finger_tip_ids)
    fingers_above_thumb = sum(thumb_tip.y > landmarks[index].y for index in finger_tip_ids)
    thumb_above_wrist = wrist.y - thumb_tip.y > 0.06
    thumb_below_wrist = thumb_tip.y - wrist.y > 0.06
    thumb_vertical = abs(thumb_dy) > 0.035

    up_score = sum(
        [
            thumb_above_wrist,
            thumb_tip.y < thumb_mcp.y,
            fingers_below_thumb >= 2,
            folded_count >= 1,
            thumb_vertical,
        ]
    )
    down_score = sum(
        [
            thumb_below_wrist,
            thumb_tip.y > thumb_mcp.y,
            fingers_above_thumb >= 2,
            folded_count >= 1,
            thumb_vertical,
        ]
    )

    debug = DetectionDebug(
        hand_count=hand_count,
        reason="hand found, evaluating thumb pose",
        folded_count=folded_count,
        thumb_dx=round(thumb_dx, 3),
        thumb_dy=round(thumb_dy, 3),
        up_score=up_score,
        down_score=down_score,
    )

    settings = get_detection_settings()
    if up_score >= settings.thumb_up_min_score and up_score >= down_score:
        confidence = min(0.95, 0.55 + up_score * 0.08)
        debug.reason = "classified thumbs_up"
        return DetectResponse(detected=True, rating="positive", gesture="thumbs_up", confidence=confidence), debug

    if down_score >= settings.thumb_down_min_score:
        confidence = min(0.95, 0.55 + down_score * 0.08)
        debug.reason = "classified thumbs_down"
        return DetectResponse(detected=True, rating="negative", gesture="thumbs_down", confidence=confidence), debug

    debug.reason = "hand found but thumb pose did not pass threshold"
    return DetectResponse(detected=False, rating=None, gesture=None, confidence=0.0), debug


def prepare_detection_frame(frame_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    processed_bgr = cv2.resize(frame_bgr, (640, 480), interpolation=cv2.INTER_CUBIC)
    processed_bgr = cv2.GaussianBlur(processed_bgr, (3, 3), 0)
    frame_rgb = cv2.cvtColor(processed_bgr, cv2.COLOR_BGR2RGB)
    frame_rgb.flags.writeable = False
    return processed_bgr, frame_rgb


def classify_smile(face_landmarks: Any) -> tuple[DetectResponse, float, float, float, float]:
    landmarks = face_landmarks.landmark
    left_corner = landmarks[61]
    right_corner = landmarks[291]
    upper_lip = landmarks[13]
    lower_lip = landmarks[14]
    left_cheek = landmarks[234]
    right_cheek = landmarks[454]

    mouth_width = ((left_corner.x - right_corner.x) ** 2 + (left_corner.y - right_corner.y) ** 2) ** 0.5
    face_width = ((left_cheek.x - right_cheek.x) ** 2 + (left_cheek.y - right_cheek.y) ** 2) ** 0.5
    mouth_ratio = mouth_width / max(face_width, 0.05)
    mouth_open = abs(upper_lip.y - lower_lip.y)
    corner_y = (left_corner.y + right_corner.y) / 2
    lip_center_y = (upper_lip.y + lower_lip.y) / 2
    corner_lift = lip_center_y - corner_y
    width_to_open = mouth_width / max(mouth_open, 0.008)
    smile_score = round(mouth_ratio * 50 + mouth_width * 40 + width_to_open * 1.5 + max(corner_lift, 0) * 60, 2)

    settings = get_detection_settings()
    is_smile = (
        (
            mouth_ratio >= settings.smile_mouth_ratio_min
            and mouth_width >= settings.smile_mouth_width_min
            and smile_score >= settings.smile_score_min
        )
        or (
            mouth_width >= settings.smile_wide_mouth_width_min
            and smile_score >= settings.smile_wide_score_min
        )
        or (
            corner_lift > settings.smile_corner_lift_min
            and mouth_ratio >= settings.smile_corner_ratio_min
            and mouth_width >= settings.smile_corner_width_min
        )
    )
    if is_smile:
        confidence = min(0.95, 0.4 + mouth_ratio * 1.2 + mouth_width * 2.0)
        return (
            DetectResponse(detected=True, rating="positive", gesture="smile", confidence=confidence),
            smile_score,
            round(corner_lift, 4),
            round(mouth_width, 4),
            round(mouth_ratio, 4),
        )

    return (
        DetectResponse(detected=False, rating=None, gesture=None, confidence=0.0),
        smile_score,
        round(corner_lift, 4),
        round(mouth_width, 4),
        round(mouth_ratio, 4),
    )


def classify_negative_face(
    face_landmarks: Any,
    corner_lift: Optional[float],
    mouth_width: Optional[float],
    mouth_ratio: Optional[float],
) -> tuple[DetectResponse, float]:
    landmarks = face_landmarks.landmark
    upper_lip = landmarks[13]
    lower_lip = landmarks[14]
    left_eye_top = landmarks[159]
    right_eye_top = landmarks[386]
    left_inner_brow = landmarks[70]
    right_inner_brow = landmarks[300]

    mouth_open = abs(upper_lip.y - lower_lip.y)
    downturn = max(-(corner_lift or 0.0), 0.0)
    brow_eye_distance = ((left_eye_top.y - left_inner_brow.y) + (right_eye_top.y - right_inner_brow.y)) / 2
    brow_tension = max(0.0, 0.035 - brow_eye_distance)
    settings = get_detection_settings()
    compressed_mouth = mouth_open < settings.negative_mouth_open_max

    negative_score = round(
        downturn * 150
        + brow_tension * 70
        + (0.8 if compressed_mouth else 0.0)
        + max(0.0, 0.105 - (mouth_width or 0.0)) * 10,
        2,
    )

    # Avoid confusing a wide open/laughing mouth for a negative expression.
    compact_mouth = (
        (mouth_width or 0.0) <= settings.negative_compact_mouth_width_max
        and (mouth_ratio or 0.0) <= settings.negative_compact_mouth_ratio_max
    )
    is_negative_face = (
        (
            downturn >= settings.negative_downturn_strict
            and compact_mouth
            and negative_score >= settings.negative_score_strict
        )
        or (
            downturn >= settings.negative_downturn_relaxed
            and brow_tension >= settings.negative_brow_tension_min
            and compact_mouth
            and negative_score >= settings.negative_score_relaxed
        )
        or (
            brow_tension >= settings.negative_brow_tension_strict
            and compressed_mouth
            and (mouth_ratio or 0.0) <= settings.negative_brow_mouth_ratio_max
            and negative_score >= settings.negative_score_relaxed
        )
    )

    if is_negative_face:
        confidence = min(0.9, 0.45 + negative_score * 0.06)
        return (
            DetectResponse(detected=True, rating="negative", gesture="negative_face", confidence=confidence),
            negative_score,
        )

    return DetectResponse(detected=False, rating=None, gesture=None, confidence=0.0), negative_score


def detect_gesture_from_frame(
    frame_bgr: Optional[np.ndarray],
) -> tuple[DetectResponse, DetectionDebug, Optional[Any], Optional[Any]]:
    if frame_bgr is None:
        return (
            DetectResponse(detected=False, rating=None, gesture=None, confidence=0.0),
            DetectionDebug(hand_count=0, reason="jpeg decode failed"),
            None,
            None,
        )

    _, frame_rgb = prepare_detection_frame(frame_bgr)
    with MP_PROCESS_LOCK:
        hand_results = MP_HANDS.process(frame_rgb)
        face_results = MP_FACE_MESH.process(frame_rgb)

    hand_count = len(hand_results.multi_hand_landmarks or [])
    face_detected = bool(face_results.multi_face_landmarks)

    hand_result = DetectResponse(detected=False, rating=None, gesture=None, confidence=0.0)
    hand_debug = DetectionDebug(hand_count=hand_count, face_detected=face_detected, reason="no hands detected")

    if hand_results.multi_hand_landmarks:
        candidates = [classify_hand_landmarks(hand, hand_count) for hand in hand_results.multi_hand_landmarks]
        detected_hands = [(result, debug) for result, debug in candidates if result.detected]
        if detected_hands:
            hand_result, hand_debug = max(detected_hands, key=lambda candidate: candidate[0].confidence)
        else:
            hand_result, hand_debug = candidates[0]
        hand_debug.face_detected = face_detected

    smile_result = DetectResponse(detected=False, rating=None, gesture=None, confidence=0.0)
    smile_score: Optional[float] = None
    corner_lift: Optional[float] = None
    mouth_width: Optional[float] = None
    mouth_ratio: Optional[float] = None
    negative_result = DetectResponse(detected=False, rating=None, gesture=None, confidence=0.0)
    negative_score: Optional[float] = None

    if face_results.multi_face_landmarks:
        face_landmarks = face_results.multi_face_landmarks[0]
        smile_result, smile_score, corner_lift, mouth_width, mouth_ratio = classify_smile(
            face_landmarks
        )
        negative_result, negative_score = classify_negative_face(
            face_landmarks,
            corner_lift,
            mouth_width,
            mouth_ratio,
        )

    if hand_result.detected:
        return hand_result, hand_debug, hand_results, face_results

    if smile_result.detected:
        smile_debug = DetectionDebug(
            hand_count=hand_count,
            face_detected=True,
            reason="classified smile",
            smile_score=smile_score,
            negative_score=negative_score,
            corner_lift=corner_lift,
            mouth_width=mouth_width,
            mouth_ratio=mouth_ratio,
            up_score=hand_debug.up_score,
            down_score=hand_debug.down_score,
        )
        return smile_result, smile_debug, hand_results, face_results

    if negative_result.detected:
        negative_debug = DetectionDebug(
            hand_count=hand_count,
            face_detected=True,
            reason="classified negative_face",
            smile_score=smile_score,
            negative_score=negative_score,
            corner_lift=corner_lift,
            mouth_width=mouth_width,
            mouth_ratio=mouth_ratio,
            up_score=hand_debug.up_score,
            down_score=hand_debug.down_score,
        )
        return negative_result, negative_debug, hand_results, face_results

    if hand_count > 0:
        hand_debug.smile_score = smile_score
        hand_debug.negative_score = negative_score
        hand_debug.corner_lift = corner_lift
        hand_debug.mouth_width = mouth_width
        hand_debug.mouth_ratio = mouth_ratio
        return hand_result, hand_debug, hand_results, face_results

    if face_detected:
        return (
            smile_result,
            DetectionDebug(
                hand_count=0,
                face_detected=True,
                reason="face found but smile below threshold",
                smile_score=smile_score,
                negative_score=negative_score,
                corner_lift=corner_lift,
                mouth_width=mouth_width,
                mouth_ratio=mouth_ratio,
            ),
            hand_results,
            face_results,
        )

    return (
        DetectResponse(detected=False, rating=None, gesture=None, confidence=0.0),
        DetectionDebug(hand_count=0, face_detected=False, reason="no hands or face detected"),
        hand_results,
        face_results,
    )


def detect_gesture_from_jpeg(jpeg: bytes) -> tuple[DetectResponse, DetectionDebug]:
    result, debug, _, _ = detect_gesture_from_frame(decode_jpeg(jpeg))
    return result, debug


def annotated_camera_jpeg() -> bytes:
    try:
        jpeg, _ = fetch_camera_jpeg()
        frame_bgr = decode_jpeg(jpeg)
        result, debug, hand_results, face_results = detect_gesture_from_frame(frame_bgr)
    except CameraUnavailableError as exc:
        frame_bgr = placeholder_frame_bgr("camera offline")
        result = DetectResponse(detected=False, rating=None, gesture=None, confidence=0.0)
        debug = DetectionDebug(hand_count=0, reason=f"camera unavailable: {exc}")
        hand_results = None
        face_results = None

    if frame_bgr is None:
        frame_bgr = placeholder_frame_bgr("jpeg decode failed")
        debug = DetectionDebug(hand_count=0, reason="jpeg decode failed")
    elif frame_bgr.shape[0] != 480 or frame_bgr.shape[1] != 640:
        frame_bgr, _ = prepare_detection_frame(frame_bgr)

    if hand_results and hand_results.multi_hand_landmarks:
        for hand_landmarks in hand_results.multi_hand_landmarks:
            MP_DRAWING.draw_landmarks(
                frame_bgr,
                hand_landmarks,
                MP_HAND_CONNECTIONS,
                MP_DRAWING_STYLES.get_default_hand_landmarks_style(),
                MP_DRAWING_STYLES.get_default_hand_connections_style(),
            )

    if face_results and face_results.multi_face_landmarks:
        for face_landmarks in face_results.multi_face_landmarks:
            MP_DRAWING.draw_landmarks(
                frame_bgr,
                face_landmarks,
                MP_FACE_CONNECTIONS,
                landmark_drawing_spec=None,
                connection_drawing_spec=MP_DRAWING_STYLES.get_default_face_mesh_contours_style(),
            )

    label = result.gesture if result.detected else debug.reason
    cv2.putText(frame_bgr, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
    cv2.putText(
        frame_bgr,
        f"hands={debug.hand_count} face={int(debug.face_detected)} "
        f"smile={debug.smile_score if debug.smile_score is not None else '-'} "
        f"neg={debug.negative_score if debug.negative_score is not None else '-'} "
        f"mw={debug.mouth_width if debug.mouth_width is not None else '-'} "
        f"mr={debug.mouth_ratio if debug.mouth_ratio is not None else '-'} "
        f"up={debug.up_score} down={debug.down_score}",
        (8, 44),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (0, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return encode_frame_jpeg(frame_bgr)


def stats_payload() -> dict[str, Any]:
    positive = sum(1 for event in EVENTS if event.rating == "positive")
    negative = sum(1 for event in EVENTS if event.rating == "negative")
    by_gesture = {
        "thumbs_up": sum(1 for event in EVENTS if event.gesture == "thumbs_up"),
        "thumbs_down": sum(1 for event in EVENTS if event.gesture == "thumbs_down"),
        "smile": sum(1 for event in EVENTS if event.gesture == "smile"),
        "negative_face": sum(1 for event in EVENTS if event.gesture == "negative_face"),
    }

    return {
        "total": len(EVENTS),
        "positive": positive,
        "negative": negative,
        "by_gesture": by_gesture,
        "last_10": [event.model_dump() for event in EVENTS[-10:]],
    }


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/camera/frame-info", response_model=CameraFrameInfo)
def camera_frame_info() -> CameraFrameInfo:
    return fetch_camera_frame()


@app.get("/camera/stream")
def camera_stream() -> StreamingResponse:
    def stream_camera() -> Any:
        with urlopen(CAMERA_STREAM_URL, timeout=10) as response:
            while True:
                chunk = response.read(4096)
                if not chunk:
                    break
                yield chunk

    return StreamingResponse(
        stream_camera(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/camera/annotated.jpg")
def camera_annotated_jpg() -> Response:
    return Response(
        content=annotated_camera_jpeg(),
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/camera/annotated-stream")
def camera_annotated_stream() -> StreamingResponse:
    def stream_annotated_camera() -> Any:
        while True:
            frame = annotated_camera_jpeg()
            yield b"--frame\r\n"
            yield b"Content-Type: image/jpeg\r\n"
            yield f"Content-Length: {len(frame)}\r\n\r\n".encode("ascii")
            yield frame
            yield b"\r\n"
            time.sleep(0.2)

    return StreamingResponse(
        stream_annotated_camera(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/coupon/qr.svg")
def coupon_qr_svg() -> Response:
    qr = qrcode.QRCode(
        version=2,
        error_correction=qrcode.constants.ERROR_CORRECT_M,
        box_size=10,
        border=4,
    )
    qr.add_data(COUPON_QR_PAYLOAD)
    qr.make(fit=True)
    image = qr.make_image(image_factory=qrcode.image.svg.SvgPathImage)
    return Response(
        content=image.to_string(),
        media_type="image/svg+xml",
        headers={"Cache-Control": "public, max-age=3600"},
    )


@app.post("/detect", response_model=DetectResponse)
async def detect(
    request: Request,
    gesture: str = Query(
        "thumbs_up",
        description="Temporary fake gesture: thumbs_up, thumbs_down, smile, or none.",
    ),
) -> DetectResponse:
    # Phase 2 fake detector: accepts an optional JSON body like {"gesture": "thumbs_down"}
    # or a query param like /detect?gesture=smile. Real image detection comes later.
    body_gesture = None
    content_type = request.headers.get("content-type", "")
    if "application/json" in content_type:
        try:
            payload = await request.json()
            body_gesture = payload.get("gesture")
        except Exception:
            body_gesture = None

    result = classify_fake_gesture(str(body_gesture or gesture))
    record_event(result)
    return result


@app.post("/detect-camera", response_model=CameraDetectResponse)
def detect_camera(
    gesture: str = Query(
        "thumbs_up",
        description="Temporary fake gesture applied after fetching a real camera frame.",
    ),
) -> CameraDetectResponse:
    frame = fetch_camera_frame()
    result = classify_fake_gesture(gesture)
    record_event(result)
    return CameraDetectResponse(**result.model_dump(), frame=frame)


@app.post("/detect-real", response_model=CameraDetectResponse)
def detect_real() -> CameraDetectResponse:
    try:
        jpeg, frame = fetch_camera_jpeg()
    except CameraUnavailableError as exc:
        frame = CameraFrameInfo(
            source_url=CAMERA_JPG_URL,
            bytes=0,
            width=None,
            height=None,
            fetch_ms=0,
        )
        result = DetectResponse(detected=False, rating=None, gesture=None, confidence=0.0)
        debug = DetectionDebug(hand_count=0, reason=f"camera unavailable: {exc}")
        return CameraDetectResponse(**result.model_dump(), frame=frame, debug=debug)

    result, debug = detect_gesture_from_jpeg(jpeg)
    record_event(result)
    return CameraDetectResponse(**result.model_dump(), frame=frame, debug=debug)


@app.get("/stats")
def stats() -> JSONResponse:
    return JSONResponse(stats_payload())


@app.post("/reset")
def reset() -> dict[str, str]:
    global _last_recorded_at, _last_recorded_gesture

    EVENTS.clear()
    _last_recorded_at = 0.0
    _last_recorded_gesture = None
    return {"status": "reset"}


@app.get("/admin/detection-settings")
def get_admin_detection_settings() -> dict[str, Any]:
    return detection_settings_payload()


@app.put("/admin/detection-settings")
def put_admin_detection_settings(settings: DetectionSettings) -> dict[str, Any]:
    set_detection_settings(settings)
    payload = detection_settings_payload()
    payload["status"] = "saved"
    return payload


@app.post("/admin/detection-settings/reset")
def reset_admin_detection_settings() -> dict[str, Any]:
    set_detection_settings(DetectionSettings())
    payload = detection_settings_payload()
    payload["status"] = "reset"
    return payload


@app.get("/kiosk", response_class=HTMLResponse)
def kiosk() -> str:
    return """
<!doctype html>
<html>
  <head>
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>GestureCX</title>
    <style>
      :root {
        color-scheme: dark;
        --bg: #07130f;
        --panel: rgba(255, 255, 255, 0.1);
        --panel-strong: rgba(255, 255, 255, 0.18);
        --text: #fffaf1;
        --muted: rgba(255, 250, 241, 0.72);
        --accent: #75f0a2;
        --accent-2: #f6d365;
        --kiosk-pad: clamp(18px, 2.2vw, 36px);
        --kiosk-pad-top: clamp(32px, 4vh, 56px);
        --kiosk-gap: clamp(10px, 1.4vh, 18px);
      }

      * { box-sizing: border-box; }

      body {
        margin: 0;
        min-height: 100vh;
        overflow: hidden;
        font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        background:
          radial-gradient(circle at 15% 15%, rgba(117, 240, 162, 0.24), transparent 34%),
          radial-gradient(circle at 85% 20%, rgba(246, 211, 101, 0.22), transparent 30%),
          linear-gradient(135deg, #07130f 0%, #10151f 48%, #1f1409 100%);
        color: var(--text);
      }

      .shell {
        position: relative;
        height: 100vh;
        height: 100dvh;
        max-height: 100dvh;
        display: grid;
        grid-template-rows: auto minmax(0, 1fr) auto;
        gap: var(--kiosk-gap);
        align-items: center;
        justify-items: center;
        padding: var(--kiosk-pad-top) var(--kiosk-pad) var(--kiosk-pad);
        overflow: hidden;
      }

      .brand {
        display: none;
        align-items: center;
        gap: 14px;
        margin-bottom: 42px;
        padding: 12px 18px;
        border: 1px solid rgba(255, 255, 255, 0.16);
        border-radius: 999px;
        background: rgba(0, 0, 0, 0.22);
        color: var(--muted);
        font-size: clamp(18px, 1.5vw, 24px);
        letter-spacing: 0.02em;
      }

      .brand-mark {
        width: 16px;
        height: 16px;
        border-radius: 999px;
        background: var(--accent);
        box-shadow: 0 0 28px rgba(117, 240, 162, 0.85);
      }

      .kiosk-logo {
        position: absolute;
        top: var(--kiosk-pad-top);
        left: var(--kiosk-pad);
        z-index: 2;
        display: block;
        width: clamp(72px, 6vw, 108px);
        height: auto;
        margin: 0;
        opacity: 0.95;
      }

      .hero {
        width: min(88vw, 760px);
        text-align: center;
      }

      h1 {
        margin: 0;
        text-align: center;
        max-width: 760px;
        font-size: clamp(33px, 3.52vw, 57px);
        line-height: 1.02;
        letter-spacing: -0.04em;
      }

      .highlight {
        color: var(--accent);
        text-shadow: 0 0 40px rgba(117, 240, 162, 0.22);
      }

      .subtitle {
        max-width: 680px;
        margin: 10px auto 0;
        color: var(--muted);
        font-size: clamp(15px, 1.49vw, 23px);
        line-height: 1.25;
        text-align: center;
      }

      .status-row {
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 10px;
        margin-top: 12px;
        color: var(--muted);
        font-size: clamp(13px, 1.16vw, 17px);
      }

      .pulse {
        width: 11px;
        height: 11px;
        border-radius: 999px;
        background: var(--accent);
        box-shadow: 0 0 0 rgba(117, 240, 162, 0.7);
        animation: pulse 1.8s infinite;
      }

      @keyframes pulse {
        0% { box-shadow: 0 0 0 0 rgba(117, 240, 162, 0.7); }
        70% { box-shadow: 0 0 0 14px rgba(117, 240, 162, 0); }
        100% { box-shadow: 0 0 0 0 rgba(117, 240, 162, 0); }
      }

      .camera-card {
        position: relative;
        width: min(52vw, 640px);
        max-width: 100%;
        min-height: 0;
        border-radius: 22px;
        padding: 12px;
        background: linear-gradient(180deg, var(--panel-strong), rgba(255, 255, 255, 0.06));
        border: 1px solid rgba(255, 255, 255, 0.18);
        box-shadow: 0 18px 70px rgba(0, 0, 0, 0.38);
      }

      .camera-viewport {
        width: 100%;
        aspect-ratio: 4 / 3;
        border-radius: 14px;
        overflow: hidden;
        background: #030504;
      }

      .camera-frame {
        width: 100%;
        height: 100%;
        object-fit: cover;
        display: block;
        filter: saturate(1.05) contrast(1.04);
      }

      .camera-caption {
        display: none;
        justify-content: center;
        align-items: center;
        gap: 18px;
        margin-top: 20px;
        color: var(--muted);
        font-size: clamp(16px, 1.4vw, 22px);
      }

      .privacy {
        padding: 10px 14px;
        border-radius: 999px;
        background: rgba(0, 0, 0, 0.28);
        white-space: nowrap;
      }

      .footer-note {
        color: var(--muted);
        font-size: clamp(12px, 1.05vw, 15px);
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
      }

      .thanks {
        position: fixed;
        inset: 0;
        display: grid;
        place-items: center;
        padding: 60px;
        background:
          radial-gradient(circle at 50% 35%, rgba(117, 240, 162, 0.35), transparent 35%),
          linear-gradient(135deg, #052114 0%, #0a1611 100%);
        opacity: 0;
        pointer-events: none;
        transform: scale(1.04);
        transition: opacity 420ms ease, transform 420ms ease;
      }

      .thanks.visible {
        opacity: 1;
        transform: scale(1);
      }

      .thanks.negative {
        background:
          radial-gradient(circle at 50% 28%, rgba(246, 211, 101, 0.28), transparent 36%),
          linear-gradient(135deg, #251006 0%, #160f0c 100%);
      }

      .thanks-card {
        max-width: 1100px;
        text-align: center;
      }

      .thanks h2 {
        margin: 0;
        font-size: clamp(42px, 5.5vw, 90px);
        line-height: 0.95;
        letter-spacing: -0.08em;
      }

      .thanks p {
        margin: 20px auto 0;
        max-width: 560px;
        color: var(--muted);
        font-size: clamp(16px, 1.8vw, 26px);
        line-height: 1.2;
      }

      .coupon {
        display: none;
        grid-template-columns: 1fr auto;
        gap: 34px;
        align-items: center;
        max-width: 760px;
        margin: 44px auto 0;
        padding: 28px;
        border-radius: 28px;
        background: #fffaf1;
        color: #17120d;
        box-shadow: 0 28px 100px rgba(0, 0, 0, 0.28);
        text-align: left;
      }

      .thanks.negative .coupon {
        display: grid;
      }

      .coupon-label {
        color: #8a5b1c;
        font-size: clamp(16px, 1.5vw, 22px);
        font-weight: 800;
        letter-spacing: 0.16em;
        text-transform: uppercase;
      }

      .coupon-value {
        margin-top: 8px;
        font-size: clamp(46px, 6vw, 82px);
        line-height: 0.95;
        font-weight: 950;
        letter-spacing: -0.06em;
      }

      .coupon-code {
        margin-top: 14px;
        color: rgba(23, 18, 13, 0.68);
        font-size: clamp(16px, 1.4vw, 22px);
        font-weight: 700;
      }

      .qr {
        width: clamp(150px, 14vw, 210px);
        aspect-ratio: 1;
        display: block;
        padding: 12px;
        border-radius: 16px;
        background: #fff;
        box-shadow: 0 10px 34px rgba(0, 0, 0, 0.16);
      }

      @media (max-width: 980px) {
        body { overflow: auto; }
        .shell {
          height: auto;
          max-height: none;
          grid-template-rows: auto auto auto;
          gap: 20px;
          min-height: 100dvh;
          overflow: auto;
        }
        .kiosk-logo {
          position: static;
          width: clamp(64px, 18vw, 96px);
          margin: 0 0 8px;
        }
        .hero {
          display: flex;
          flex-direction: column;
          align-items: flex-start;
          text-align: left;
        }
        h1,
        .subtitle,
        .status-row {
          text-align: left;
        }
        .status-row {
          justify-content: flex-start;
        }
        .camera-card { width: min(92vw, 520px); }
        .camera-viewport { aspect-ratio: 4 / 3; }
      }
    </style>
  </head>
  <body>
    <main class="shell" aria-live="polite">
      <img class="kiosk-logo" src="/static/GestureCX-logo.svg" alt="GestureCX logo">
      <section class="hero">
        <div class="brand"><span class="brand-mark"></span> GestureCX</div>
        <h1>Express your <span class="highlight">Experience</span></h1>
        <p class="subtitle">Smile, 👍 or 👎 to share your feedback</p>
        <div class="status-row">
          <span class="pulse" aria-hidden="true"></span>
          <span id="status">Looking for your feedback...</span>
        </div>
      </section>

      <aside class="camera-card">
        <div class="camera-viewport">
          <img class="camera-frame" src="/camera/stream" alt="Live camera preview">
        </div>
        <div class="camera-caption">
          <span>Stand in front of the camera</span>
          <span class="privacy">Processed locally</span>
        </div>
      </aside>

      <div class="footer-note">No touch needed</div>
    </main>

    <section id="thanks" class="thanks" aria-hidden="true">
      <div class="thanks-card">
        <h2>Thank you!</h2>
        <p id="thanks-message">We appreciate your feedback. Have a wonderful day.</p>
        <div id="coupon" class="coupon">
          <div>
            <div class="coupon-label">Make it right offer</div>
            <div class="coupon-value">$10 off</div>
            <div class="coupon-code">Coupon code: WAVEBACK10</div>
          </div>
          <img class="qr" src="/coupon/qr.svg" alt="QR code for GestureCX $10 coupon">
        </div>
      </div>
    </section>

    <script>
      const statusEl = document.getElementById('status');
      const thanksEl = document.getElementById('thanks');
      const thanksMessageEl = document.getElementById('thanks-message');
      const couponEl = document.getElementById('coupon');

      let detectInFlight = false;
      let thankYouUntil = 0;

      function showFeedback(result) {
        const gesture = result.gesture || 'gesture';
        const isNegative = result.rating === 'negative';

        thanksEl.classList.toggle('negative', isNegative);
        couponEl.style.display = isNegative ? 'grid' : '';
        document.querySelector('.thanks h2').textContent = isNegative ? "We're sorry." : 'Thank you!';

        thanksMessageEl.textContent = isNegative
          ? "Thanks for letting us know. Please accept this $10 discount for your next visit."
          : (gesture === 'smile'
              ? 'Thanks for sharing your smile with us.'
              : 'Thanks for sharing your feedback with us.');
        thanksEl.classList.add('visible');
        thanksEl.setAttribute('aria-hidden', 'false');
        statusEl.textContent = isNegative ? 'Feedback received. Showing coupon.' : 'Feedback received. Thank you.';
        thankYouUntil = Date.now() + (isNegative ? 10000 : 6500);

        setTimeout(() => {
          if (Date.now() >= thankYouUntil) {
            thanksEl.classList.remove('visible');
            thanksEl.classList.remove('negative');
            thanksEl.setAttribute('aria-hidden', 'true');
            statusEl.textContent = 'Looking for your feedback...';
          }
        }, isNegative ? 10000 : 6500);
      }

      async function detectGesture() {
        if (detectInFlight || Date.now() < thankYouUntil) return;
        detectInFlight = true;
        try {
          const res = await fetch('/detect-real', { method: 'POST' });
          const result = await res.json();

          if (result.detected && (result.rating === 'positive' || result.rating === 'negative')) {
            showFeedback(result);
          } else if (result.debug?.reason?.includes('camera unavailable')) {
            statusEl.textContent = 'Camera is reconnecting...';
          } else {
            statusEl.textContent = 'Looking for your feedback...';
          }
        } catch (_) {
          statusEl.textContent = 'Camera is reconnecting...';
        } finally {
          detectInFlight = false;
        }
      }

      detectGesture();
      setInterval(detectGesture, 1800);
    </script>
  </body>
</html>
"""


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard() -> str:
    return """
<!doctype html>
<html>
  <head>
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>GestureCX Admin Panel</title>
    <style>
      :root { color-scheme: dark; }
      body { margin: 0; font-family: system-ui, sans-serif; background: #101114; color: #f7f7f7; }
      main { max-width: 1100px; margin: 0 auto; padding: 32px 20px; }
      h1 { margin: 0 0 8px; font-size: 40px; }
      h2 { margin: 0 0 8px; font-size: 24px; }
      h3 { margin: 0 0 6px; font-size: 17px; }
      .muted { color: #a8adb7; }
      .cards { display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; margin: 24px 0; }
      .card { background: #1b1d23; border: 1px solid #2c3038; border-radius: 16px; padding: 20px; }
      .label { color: #a8adb7; font-size: 14px; }
      .value { font-size: 42px; font-weight: 800; margin-top: 8px; }
      .camera-panel { display: grid; grid-template-columns: minmax(260px, 360px) 1fr; gap: 20px; align-items: start; margin: 24px 0; }
      .camera-preview { width: 100%; border-radius: 16px; border: 1px solid #2c3038; background: #050506; image-rendering: auto; }
      .actions { display: flex; gap: 12px; flex-wrap: wrap; margin: 24px 0; }
      button { border: 0; border-radius: 999px; padding: 12px 18px; font-weight: 700; cursor: pointer; }
      button.positive { background: #22c55e; color: #07130b; }
      button.negative { background: #ef4444; color: #200606; }
      button.neutral { background: #313743; color: #f7f7f7; }
      table { width: 100%; border-collapse: collapse; overflow: hidden; border-radius: 12px; }
      th, td { padding: 12px; border-bottom: 1px solid #2c3038; text-align: left; }
      th { color: #a8adb7; font-size: 13px; }
      .settings-panel { margin: 28px 0; padding: 22px; border: 1px solid #2c3038; border-radius: 16px; background: #15171c; }
      .settings-toolbar { display: flex; gap: 12px; flex-wrap: wrap; align-items: center; margin-bottom: 18px; }
      .settings-status { color: #75f0a2; font-size: 14px; min-height: 20px; }
      .settings-groups { display: grid; gap: 18px; }
      .settings-group { padding: 16px; border-radius: 12px; border: 1px solid #2c3038; background: #1b1d23; }
      .settings-fields { display: grid; grid-template-columns: repeat(auto-fill, minmax(240px, 1fr)); gap: 14px; margin-top: 12px; }
      .setting-label-row { display: flex; align-items: center; gap: 8px; margin-bottom: 4px; }
      .setting-field label { font-size: 13px; font-weight: 700; }
      .setting-field input { width: 100%; padding: 10px 12px; border-radius: 10px; border: 1px solid #3a404d; background: #0f1116; color: #f7f7f7; font-size: 15px; }
      .setting-summary { margin-bottom: 6px; color: #8f96a3; font-size: 12px; line-height: 1.35; }
      .help-icon {
        width: 22px;
        height: 22px;
        flex: 0 0 22px;
        border-radius: 999px;
        border: 1px solid #4a5160;
        background: #252a33;
        color: #d5dae3;
        font-size: 13px;
        font-weight: 800;
        line-height: 1;
        cursor: pointer;
      }
      .help-icon:hover { background: #313743; border-color: #6b7280; }
      .setting-help-detail {
        display: none;
        margin-top: 8px;
        padding: 10px 12px;
        border-radius: 10px;
        background: #0f1116;
        border: 1px solid #2c3038;
        color: #c5cad3;
        font-size: 12px;
        line-height: 1.45;
        white-space: pre-line;
      }
      .setting-field.help-open .setting-help-detail { display: block; }
      @media (max-width: 700px) { .cards, .camera-panel, .settings-fields { grid-template-columns: 1fr; } }
    </style>
  </head>
  <body>
    <main>
      <h1>GestureCX Admin Panel</h1>
      <p class="muted">Live camera detection runs automatically. Each detected gesture adds to the count.</p>

      <section class="cards">
        <div class="card"><div class="label">Total</div><div id="total" class="value">0</div></div>
        <div class="card"><div class="label">Positive</div><div id="positive" class="value">0</div></div>
        <div class="card"><div class="label">Negative</div><div id="negative" class="value">0</div></div>
      </section>

      <section class="camera-panel">
        <div>
          <img class="camera-preview" src="/camera/annotated-stream" alt="Live annotated ESP32 camera preview">
          <p id="camera-status" class="muted">Camera frame status: annotated preview loaded from ESP32 USB bridge.</p>
        </div>
        <div>
          <h2>Live Gesture Detection</h2>
          <p class="muted">The dashboard polls the ESP32 camera and records real thumbs up, thumbs down, and smile gestures.</p>
          <section class="actions">
            <button class="neutral" onclick="realDetect()">Detect Now</button>
            <button class="neutral" onclick="resetStats()">Reset</button>
          </section>
        </div>
      </section>

      <section class="settings-panel">
        <h2>Detection sensitivity</h2>
        <p class="muted">Tune positive and negative thresholds. Saved settings apply to the next camera frame immediately — no server restart.</p>
        <div class="settings-toolbar">
          <button class="neutral" type="button" onclick="saveDetectionSettings()">Save now</button>
          <button class="neutral" type="button" onclick="resetDetectionSettings()">Reset to defaults</button>
          <span id="settings-status" class="settings-status"></span>
        </div>
        <div id="settings-form" class="settings-groups"></div>
      </section>

      <h2>Recent Events</h2>
      <table>
        <thead>
          <tr><th>Time</th><th>Rating</th><th>Gesture</th><th>Confidence</th></tr>
        </thead>
        <tbody id="events"></tbody>
      </table>
    </main>

    <script>
      let settingsDebounce = null;
      let detectionSettingsMeta = null;

      function escapeHtml(value) {
        return String(value)
          .replaceAll('&', '&amp;')
          .replaceAll('<', '&lt;')
          .replaceAll('>', '&gt;')
          .replaceAll('"', '&quot;');
      }

      function toggleSettingHelp(button) {
        const field = button.closest('.setting-field');
        const isOpen = field.classList.toggle('help-open');
        button.setAttribute('aria-expanded', isOpen ? 'true' : 'false');
      }

      function renderSettingsForm(data) {
        detectionSettingsMeta = data;
        const root = document.getElementById('settings-form');
        root.innerHTML = data.groups.map((group) => `
          <section class="settings-group">
            <h3>${escapeHtml(group.title)}</h3>
            <p class="muted">${escapeHtml(group.description)}</p>
            <div class="settings-fields">
              ${group.fields.map((field) => `
                <div class="setting-field">
                  <div class="setting-label-row">
                    <label for="setting-${field.key}">${escapeHtml(field.label)}</label>
                    <button
                      type="button"
                      class="help-icon"
                      aria-label="Help for ${escapeHtml(field.label)}"
                      aria-expanded="false"
                      title="Show tuning tips"
                      onclick="toggleSettingHelp(this)"
                    >?</button>
                  </div>
                  <div class="setting-summary">${escapeHtml(field.summary)}</div>
                  <input
                    id="setting-${field.key}"
                    data-key="${field.key}"
                    type="number"
                    step="${field.step}"
                    min="${field.minimum ?? ''}"
                    max="${field.maximum ?? ''}"
                    value="${data.settings[field.key]}"
                  >
                  <div class="setting-help-detail">${escapeHtml(field.help)}</div>
                </div>
              `).join('')}
            </div>
          </section>
        `).join('');

        root.querySelectorAll('input[data-key]').forEach((input) => {
          input.addEventListener('input', () => {
            clearTimeout(settingsDebounce);
            settingsDebounce = setTimeout(saveDetectionSettings, 450);
          });
        });
      }

      function collectDetectionSettings() {
        const payload = {};
        document.querySelectorAll('#settings-form input[data-key]').forEach((input) => {
          payload[input.dataset.key] = Number(input.value);
        });
        return payload;
      }

      async function loadDetectionSettings() {
        const res = await fetch('/admin/detection-settings');
        const data = await res.json();
        renderSettingsForm(data);
      }

      async function saveDetectionSettings() {
        const payload = collectDetectionSettings();
        const res = await fetch('/admin/detection-settings', {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload),
        });
        const data = await res.json();
        renderSettingsForm(data);
        document.getElementById('settings-status').textContent =
          'Saved — live detection is using these values now.';
      }

      async function resetDetectionSettings() {
        const res = await fetch('/admin/detection-settings/reset', { method: 'POST' });
        const data = await res.json();
        renderSettingsForm(data);
        document.getElementById('settings-status').textContent =
          'Reset to defaults — live detection updated.';
      }

      async function refreshStats() {
        const res = await fetch('/stats');
        const stats = await res.json();
        document.getElementById('total').textContent = stats.total;
        document.getElementById('positive').textContent = stats.positive;
        document.getElementById('negative').textContent = stats.negative;

        const rows = stats.last_10.slice().reverse().map((event) => `
          <tr>
            <td>${new Date(event.timestamp).toLocaleTimeString()}</td>
            <td>${event.rating}</td>
            <td>${event.gesture}</td>
            <td>${Math.round(event.confidence * 100)}%</td>
          </tr>
        `).join('');
        document.getElementById('events').innerHTML = rows || '<tr><td colspan="4" class="muted">No events yet.</td></tr>';
      }

      let realDetectInFlight = false;

      async function realDetect() {
        if (realDetectInFlight) return;
        realDetectInFlight = true;
        try {
          const res = await fetch('/detect-real', { method: 'POST' });
          const result = await res.json();
          const detected = result.detected ? `${result.gesture} (${result.rating})` : 'no gesture';
          const debug = result.debug
            ? `; ${result.debug.reason}; hands=${result.debug.hand_count}; face=${result.debug.face_detected}; smile=${result.debug.smile_score ?? '-'}; neg=${result.debug.negative_score ?? '-'}; mw=${result.debug.mouth_width ?? '-'}; mr=${result.debug.mouth_ratio ?? '-'}; up=${result.debug.up_score ?? '-'}; down=${result.debug.down_score ?? '-'}`
            : '';
          if (result.frame) {
            document.getElementById('camera-status').textContent =
              `Real detect: ${detected}${debug}; frame ${result.frame.width}x${result.frame.height}, ${result.frame.bytes} bytes, ${result.frame.fetch_ms}ms`;
          }
          await refreshStats();
        } finally {
          realDetectInFlight = false;
        }
      }

      async function resetStats() {
        await fetch('/reset', { method: 'POST' });
        await refreshStats();
      }

      loadDetectionSettings();
      refreshStats();
      realDetect();
      setInterval(realDetect, 3000);
      setInterval(refreshStats, 1000);
    </script>
  </body>
</html>
"""
