import os
import time
import urllib.request
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.core.base_options import BaseOptions

from app.config import settings

# MediaPipe 468/478 Face Mesh landmark indices
LEFT_EYE_INDICES = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_INDICES = [33, 160, 158, 133, 153, 144]

# Standard 5-point reference coordinates for 112x112 ArcFace / SFace alignment
ARCFACE_REF_5PTS = np.array(
    [
        [38.2946, 51.6963],  # Right eye (viewer's left)
        [73.5318, 51.5014],  # Left eye (viewer's right)
        [56.0252, 71.7366],  # Nose tip
        [41.5493, 92.3655],  # Right mouth corner (viewer's left)
        [70.7299, 92.2041],  # Left mouth corner (viewer's right)
    ],
    dtype=np.float32,
)

LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
SFACE_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_recognition_sface/face_recognition_sface_2021dec.onnx"
)
YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)


def _download_if_missing(url: str, path: Path, label: str) -> None:
    if path.exists() and path.stat().st_size > 0:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {label} (first run only)...")
    urllib.request.urlretrieve(url, str(path))
    print(f"{label} downloaded to {path}.")


def compute_ear(eye_points: np.ndarray) -> float:
    """
    Computes the Eye Aspect Ratio (EAR) from 6 (x, y) eye landmarks.
    EAR = (||p1 - p5|| + ||p2 - p4||) / (2 * ||p0 - p3||)
    """
    v1 = float(np.linalg.norm(eye_points[1] - eye_points[5]))
    v2 = float(np.linalg.norm(eye_points[2] - eye_points[4]))
    h = float(np.linalg.norm(eye_points[0] - eye_points[3]))
    if h == 0.0:
        return 0.0
    return (v1 + v2) / (2.0 * h)


def extract_5pt_landmarks(landmarks, image_w: int, image_h: int) -> np.ndarray:
    """Extracts 5 canonical facial landmarks (right eye, left eye, nose, mouth corners)."""
    pts = np.array([[lm.x * image_w, lm.y * image_h] for lm in landmarks], dtype=np.float32)
    right_eye = pts[[33, 133]].mean(axis=0)
    left_eye = pts[[362, 263]].mean(axis=0)
    nose_tip = pts[1]
    right_mouth = pts[61]
    left_mouth = pts[291]
    return np.array([right_eye, left_eye, nose_tip, right_mouth, left_mouth], dtype=np.float32)


def align_face_5pt(
    image_bgr: np.ndarray, landmarks_5pt: np.ndarray, output_size: Tuple[int, int] = (112, 112)
) -> np.ndarray:
    """Applies similarity transform (scale, translation, in-plane rotation) to 112x112."""
    matrix, _ = cv2.estimateAffinePartial2D(landmarks_5pt, ARCFACE_REF_5PTS, method=cv2.LMEDS)
    if matrix is None:
        return cv2.resize(image_bgr, output_size)
    return cv2.warpAffine(image_bgr, matrix, output_size, borderMode=cv2.BORDER_REPLICATE)


@dataclass
class LivenessResult:
    is_live: bool
    status: str  # "VERIFIED", "BLINK_REQUIRED", "EYES_CLOSED"
    avg_ear: float
    left_ear: float
    right_ear: float
    blink_count: int


@dataclass
class DetectedFace:
    embedding: np.ndarray
    bbox: Tuple[int, int, int, int]
    avg_ear: float
    left_ear: float
    right_ear: float
    nose_xy: Tuple[float, float]


class TemporalLivenessDetector:
    """
    Sliding-window temporal liveness detector.
    Requires an observed blink cycle (EAR dip below blink_threshold followed by
    recovery above open_threshold) within the configured time window, preventing
    static printed/screen photo spoofing while avoiding false alerts during blinks.
    """

    def __init__(
        self,
        blink_threshold: float = settings.ear_blink_threshold,
        open_threshold: float = settings.ear_open_threshold,
        window_seconds: float = settings.liveness_window_seconds,
    ):
        self.blink_threshold = blink_threshold
        self.open_threshold = open_threshold
        self.window_seconds = window_seconds
        self._history: Dict[str, Deque[Tuple[float, float, Tuple[float, float]]]] = {}
        self._blink_timestamps: Dict[str, Deque[float]] = {}
        self._was_closed: Dict[str, bool] = {}

    def update(
        self,
        track_id: str,
        avg_ear: float,
        left_ear: float,
        right_ear: float,
        nose_xy: Tuple[float, float],
        now: Optional[float] = None,
    ) -> LivenessResult:
        ts = time.monotonic() if now is None else now
        hist = self._history.setdefault(track_id, deque())
        blinks = self._blink_timestamps.setdefault(track_id, deque())

        hist.append((ts, avg_ear, nose_xy))
        cutoff = ts - self.window_seconds
        while hist and hist[0][0] < cutoff:
            hist.popleft()
        while blinks and blinks[0] < cutoff:
            blinks.popleft()

        was_closed = self._was_closed.get(track_id, False)
        if avg_ear < self.blink_threshold:
            self._was_closed[track_id] = True
        elif was_closed and avg_ear >= self.open_threshold:
            self._was_closed[track_id] = False
            blinks.append(ts)

        blink_count = len(blinks)
        if avg_ear < self.blink_threshold:
            status = "EYES_CLOSED"
            is_live = False
        elif blink_count >= 1:
            status = "VERIFIED"
            is_live = True
        else:
            status = "BLINK_REQUIRED"
            is_live = False

        return LivenessResult(
            is_live=is_live,
            status=status,
            avg_ear=avg_ear,
            left_ear=left_ear,
            right_ear=right_ear,
            blink_count=blink_count,
        )

    def reset(self, track_id: Optional[str] = None) -> None:
        if track_id is None:
            self._history.clear()
            self._blink_timestamps.clear()
            self._was_closed.clear()
        else:
            self._history.pop(track_id, None)
            self._blink_timestamps.pop(track_id, None)
            self._was_closed.pop(track_id, None)


class FaceEncoder:
    """
    Face detection, 5-point affine alignment, and 128D deep CNN embedding extraction
    using MediaPipe FaceLandmarker + OpenCV SFace (ONNX), with automatic fallback to
    OpenCV YuNet (FaceDetectorYN) on headless cloud environments.
    """

    def __init__(
        self,
        video_mode: bool = False,
        landmarker_path: Path = settings.landmarker_model_path,
        sface_path: Path = settings.sface_model_path,
        yunet_path: Path = settings.yunet_model_path,
        prefer_yunet: bool = False,
    ):
        _download_if_missing(SFACE_URL, sface_path, "OpenCV SFace ONNX model")
        self.recognizer = cv2.FaceRecognizerSF.create(str(sface_path), "")
        self.video_mode = video_mode
        self._last_timestamp_ms = 0
        self.landmarker = None
        self.yunet = None
        self.backend = "mediapipe"

        if not prefer_yunet:
            try:
                _download_if_missing(LANDMARKER_URL, landmarker_path, "MediaPipe FaceLandmarker")
                running_mode = (
                    mp_vision.RunningMode.VIDEO if video_mode else mp_vision.RunningMode.IMAGE
                )
                options = mp_vision.FaceLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=str(landmarker_path)),
                    running_mode=running_mode,
                    num_faces=settings.max_faces,
                    min_face_detection_confidence=settings.min_detection_confidence,
                    min_tracking_confidence=settings.min_detection_confidence,
                )
                self.landmarker = mp_vision.FaceLandmarker.create_from_options(options)
            except (OSError, ImportError, RuntimeError) as exc:
                print(f"[warn] MediaPipe unavailable ({exc}); falling back to OpenCV YuNet.")
                self.landmarker = None

        if self.landmarker is None:
            _download_if_missing(YUNET_URL, yunet_path, "OpenCV YuNet ONNX model")
            self.yunet = cv2.FaceDetectorYN.create(
                str(yunet_path),
                "",
                (320, 320),
                score_threshold=settings.min_detection_confidence,
                nms_threshold=0.3,
                top_k=settings.max_faces,
            )
            self.backend = "yunet"

    def _detect(self, image_bgr: np.ndarray, timestamp_ms: Optional[int] = None):
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        if self.video_mode:
            if timestamp_ms is None:
                timestamp_ms = int(time.monotonic() * 1000)
            if timestamp_ms <= self._last_timestamp_ms:
                timestamp_ms = self._last_timestamp_ms + 1
            self._last_timestamp_ms = timestamp_ms
            return self.landmarker.detect_for_video(mp_image, timestamp_ms)
        return self.landmarker.detect(mp_image)

    def _detect_yunet(self, image_bgr: np.ndarray) -> List[np.ndarray]:
        h, w = image_bgr.shape[:2]
        self.yunet.setInputSize((w, h))
        _, faces = self.yunet.detect(image_bgr)
        if faces is None:
            return []
        return [row for row in faces]

    def _extract_embedding_from_5pt(self, image_bgr: np.ndarray, pts5: np.ndarray) -> np.ndarray:
        aligned = align_face_5pt(image_bgr, pts5, output_size=(112, 112))
        feat = self.recognizer.feature(aligned).flatten().astype(np.float32)
        norm = float(np.linalg.norm(feat))
        if norm > 0.0:
            feat = feat / norm
        return feat

    def _extract_embedding(self, image_bgr: np.ndarray, landmarks) -> np.ndarray:
        h, w = image_bgr.shape[:2]
        pts5 = extract_5pt_landmarks(landmarks, w, h)
        return self._extract_embedding_from_5pt(image_bgr, pts5)

    def encode_image(self, image_bgr: np.ndarray) -> Optional[np.ndarray]:
        """Extracts a 128D L2-normalized SFace embedding for the primary face."""
        if image_bgr is None or image_bgr.size == 0:
            return None
        if self.backend == "yunet":
            yunet_faces = self._detect_yunet(image_bgr)
            if not yunet_faces:
                return None
            pts5 = yunet_faces[0][4:14].reshape(5, 2).astype(np.float32)
            return self._extract_embedding_from_5pt(image_bgr, pts5)

        result = self._detect(image_bgr)
        if not result.face_landmarks:
            return None
        return self._extract_embedding(image_bgr, result.face_landmarks[0])

    def encode_frame_all_faces(
        self, image_bgr: np.ndarray, timestamp_ms: Optional[int] = None
    ) -> List[DetectedFace]:
        """Detects all faces and returns embeddings, bounding boxes, and EAR metrics."""
        if image_bgr is None or image_bgr.size == 0:
            return []
        h, w = image_bgr.shape[:2]

        if self.backend == "yunet":
            faces: List[DetectedFace] = []
            for row in self._detect_yunet(image_bgr):
                x, y, bw, bh = row[:4]
                pts5 = row[4:14].reshape(5, 2).astype(np.float32)
                embedding = self._extract_embedding_from_5pt(image_bgr, pts5)
                bbox = (
                    max(0, int(x)),
                    max(0, int(y)),
                    min(w, int(x + bw)),
                    min(h, int(y + bh)),
                )
                nose_xy = (float(pts5[2][0]), float(pts5[2][1]))
                faces.append(
                    DetectedFace(
                        embedding=embedding,
                        bbox=bbox,
                        avg_ear=0.28,
                        left_ear=0.28,
                        right_ear=0.28,
                        nose_xy=nose_xy,
                    )
                )
            return faces

        result = self._detect(image_bgr, timestamp_ms=timestamp_ms)
        if not result.face_landmarks:
            return []

        faces = []
        for landmarks in result.face_landmarks:
            embedding = self._extract_embedding(image_bgr, landmarks)
            pts = np.array([[lm.x * w, lm.y * h] for lm in landmarks], dtype=np.float32)
            left_ear = compute_ear(pts[LEFT_EYE_INDICES])
            right_ear = compute_ear(pts[RIGHT_EYE_INDICES])
            avg_ear = (left_ear + right_ear) / 2.0

            xs = pts[:, 0]
            ys = pts[:, 1]
            bbox = (
                max(0, int(np.min(xs))),
                max(0, int(np.min(ys))),
                min(w, int(np.max(xs))),
                min(h, int(np.max(ys))),
            )
            nose_xy = (float(pts[1][0]), float(pts[1][1]))
            faces.append(
                DetectedFace(
                    embedding=embedding,
                    bbox=bbox,
                    avg_ear=avg_ear,
                    left_ear=left_ear,
                    right_ear=right_ear,
                    nose_xy=nose_xy,
                )
            )
        return faces
