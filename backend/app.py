from datetime import datetime, timezone
import threading
import time
from typing import Any, Literal, Optional
from urllib.request import urlopen
from uuid import uuid4

import cv2
from fastapi import FastAPI, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
import mediapipe as mp
import numpy as np
from pydantic import BaseModel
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


app = FastAPI(title="WaveBack Local Backend", version="0.1.0")

EVENTS: list[FeedbackEvent] = []
GESTURE_COOLDOWN_SEC = 4.0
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

    now = time.perf_counter()
    if (
        result.gesture == _last_recorded_gesture
        and (now - _last_recorded_at) < GESTURE_COOLDOWN_SEC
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

    if up_score >= 3 and up_score >= down_score:
        confidence = min(0.95, 0.55 + up_score * 0.08)
        debug.reason = "classified thumbs_up"
        return DetectResponse(detected=True, rating="positive", gesture="thumbs_up", confidence=confidence), debug

    if down_score >= 3:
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

    # Require a clearer smile; neutral faces were still over-counting.
    is_smile = (
        (mouth_ratio >= 0.38 and mouth_width >= 0.115 and smile_score >= 14.0)
        or (mouth_width >= 0.135 and smile_score >= 16.0)
        or (corner_lift > 0.012 and mouth_ratio >= 0.34 and mouth_width >= 0.105)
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
    compressed_mouth = mouth_open < 0.018

    negative_score = round(
        downturn * 150
        + brow_tension * 70
        + (0.8 if compressed_mouth else 0.0)
        + max(0.0, 0.105 - (mouth_width or 0.0)) * 10,
        2,
    )

    # Avoid confusing a wide open/laughing mouth for a negative expression.
    compact_mouth = (mouth_width or 0.0) <= 0.118 and (mouth_ratio or 0.0) <= 0.32
    is_negative_face = (
        (downturn >= 0.032 and compact_mouth and negative_score >= 5.4)
        or (downturn >= 0.024 and brow_tension >= 0.018 and compact_mouth and negative_score >= 5.8)
        or (brow_tension >= 0.025 and compressed_mouth and (mouth_ratio or 0.0) <= 0.28 and negative_score >= 5.8)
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


@app.get("/kiosk", response_class=HTMLResponse)
def kiosk() -> str:
    return """
<!doctype html>
<html>
  <head>
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>WaveBack</title>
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
        min-height: 100vh;
        display: grid;
        grid-template-rows: auto minmax(0, 1fr) auto;
        gap: clamp(22px, 3vw, 44px);
        align-items: center;
        justify-items: center;
        padding: clamp(28px, 4vw, 64px);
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

      h1 {
        margin: 0;
        text-align: center;
        max-width: 1200px;
        font-size: clamp(58px, 7vw, 124px);
        line-height: 0.96;
        letter-spacing: -0.06em;
      }

      .highlight {
        color: var(--accent);
        text-shadow: 0 0 40px rgba(117, 240, 162, 0.22);
      }

      .subtitle {
        max-width: 1100px;
        margin: 22px auto 0;
        color: var(--muted);
        font-size: clamp(26px, 3vw, 46px);
        line-height: 1.2;
        text-align: center;
      }

      .status-row {
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 18px;
        margin-top: 26px;
        color: var(--muted);
        font-size: clamp(18px, 1.7vw, 26px);
      }

      .pulse {
        width: 18px;
        height: 18px;
        border-radius: 999px;
        background: var(--accent);
        box-shadow: 0 0 0 rgba(117, 240, 162, 0.7);
        animation: pulse 1.8s infinite;
      }

      @keyframes pulse {
        0% { box-shadow: 0 0 0 0 rgba(117, 240, 162, 0.7); }
        70% { box-shadow: 0 0 0 24px rgba(117, 240, 162, 0); }
        100% { box-shadow: 0 0 0 0 rgba(117, 240, 162, 0); }
      }

      .camera-card {
        position: relative;
        width: min(84vw, 1180px);
        border-radius: 40px;
        padding: clamp(14px, 1.6vw, 22px);
        background: linear-gradient(180deg, var(--panel-strong), rgba(255, 255, 255, 0.06));
        border: 1px solid rgba(255, 255, 255, 0.18);
        box-shadow: 0 30px 120px rgba(0, 0, 0, 0.38);
      }

      .camera-frame {
        width: 100%;
        height: min(60vh, 680px);
        object-fit: cover;
        display: block;
        border-radius: 28px;
        background: #030504;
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
        font-size: clamp(20px, 2vw, 32px);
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
        font-size: clamp(84px, 11vw, 180px);
        line-height: 0.95;
        letter-spacing: -0.08em;
      }

      .thanks p {
        margin: 34px auto 0;
        max-width: 760px;
        color: var(--muted);
        font-size: clamp(26px, 3vw, 46px);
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
          grid-template-rows: auto auto auto;
          gap: 36px;
          min-height: auto;
        }
        .camera-card { width: 100%; }
        .camera-frame { height: auto; aspect-ratio: 4 / 3; }
      }
    </style>
  </head>
  <body>
    <main class="shell" aria-live="polite">
      <section>
        <div class="brand"><span class="brand-mark"></span> WaveBack Feedback</div>
        <h1>Express your <span class="highlight">Experience</span></h1>
        <p class="subtitle">Smile, 👍 or 👎 to share your feedback</p>
        <div class="status-row">
          <span class="pulse" aria-hidden="true"></span>
          <span id="status">Looking for your feedback...</span>
        </div>
      </section>

      <aside class="camera-card">
        <img class="camera-frame" src="/camera/annotated-stream" alt="Live camera preview">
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
          <img class="qr" src="/coupon/qr.svg" alt="QR code for WaveBack $10 coupon">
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
    <title>WaveBack Dashboard</title>
    <style>
      :root { color-scheme: dark; }
      body { margin: 0; font-family: system-ui, sans-serif; background: #101114; color: #f7f7f7; }
      main { max-width: 960px; margin: 0 auto; padding: 32px 20px; }
      h1 { margin: 0 0 8px; font-size: 40px; }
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
      @media (max-width: 700px) { .cards, .camera-panel { grid-template-columns: 1fr; } }
    </style>
  </head>
  <body>
    <main>
      <h1>WaveBack Dashboard</h1>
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

      <h2>Recent Events</h2>
      <table>
        <thead>
          <tr><th>Time</th><th>Rating</th><th>Gesture</th><th>Confidence</th></tr>
        </thead>
        <tbody id="events"></tbody>
      </table>
    </main>

    <script>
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

      refreshStats();
      realDetect();
      setInterval(realDetect, 3000);
      setInterval(refreshStats, 1000);
    </script>
  </body>
</html>
"""
