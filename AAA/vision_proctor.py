"""OpenCV-based Camera Gaze & Presence Proctor for Soft-Skill & Mock Interview Monitoring."""

from __future__ import annotations

import base64
from typing import Any

import cv2
import numpy as np

_FACE_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def analyze_frame_base64(image_b64: str) -> dict[str, Any]:
    """Decode base64 JPEG/PNG frame and detect whether candidate is facing the screen."""
    try:
        if "," in image_b64:
            image_b64 = image_b64.split(",", 1)[1]
        raw = base64.b64decode(image_b64)
        arr = np.frombuffer(raw, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            return {"face_detected": False, "looking_away": True, "reason": "Invalid camera frame"}

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = _FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(50, 50))
        if len(faces) == 0:
            return {"face_detected": False, "looking_away": True, "reason": "No face detected — please look at the screen."}

        # Check largest face center vs frame center
        h, w = gray.shape
        x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
        cx = (x + fw / 2.0) / w
        cy = (y + fh / 2.0) / h
        off_center = abs(cx - 0.5) > 0.24 or abs(cy - 0.5) > 0.26
        return {
            "face_detected": True,
            "looking_away": off_center,
            "offset_x": round(cx - 0.5, 3),
            "offset_y": round(cy - 0.5, 3),
            "reason": "Looking away from center detected!" if off_center else "Focused on screen",
        }
    except Exception as exc:
        return {"face_detected": False, "looking_away": False, "reason": str(exc)}
