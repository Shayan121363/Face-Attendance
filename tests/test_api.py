import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.api import create_app
from app.database import AttendanceDB
from app.face_encoder import DetectedFace


class StubEncoder:
    """Deterministic stub encoder for fast, isolated API integration tests."""

    def encode_image(self, image_bgr: np.ndarray) -> np.ndarray:
        vec = np.zeros(128, dtype=np.float32)
        vec[0] = 1.0
        return vec

    def encode_frame_all_faces(self, image_bgr: np.ndarray):
        vec = np.zeros(128, dtype=np.float32)
        vec[0] = 1.0
        return [
            DetectedFace(
                embedding=vec,
                bbox=(10, 10, 100, 100),
                avg_ear=0.28,
                left_ear=0.28,
                right_ear=0.28,
                nose_xy=(55.0, 55.0),
            )
        ]


def _dummy_jpeg_bytes() -> bytes:
    img = np.zeros((120, 120, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def test_api_enroll_recognize_and_export(tmp_path):
    db = AttendanceDB(tmp_path / "api_test.db")
    app = create_app(db=db, encoder=StubEncoder())
    client = TestClient(app)

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    jpg = _dummy_jpeg_bytes()

    # Enroll
    enroll_res = client.post(
        "/api/enroll",
        data={"name": "Shayan", "role": "ML Engineer"},
        files={"file": ("shayan.jpg", jpg, "image/jpeg")},
    )
    assert enroll_res.status_code == 200
    assert enroll_res.json()["name"] == "Shayan"

    # Recognize & log attendance
    rec_res = client.post(
        "/api/recognize",
        data={"log_attendance": "true"},
        files={"file": ("frame.jpg", jpg, "image/jpeg")},
    )
    assert rec_res.status_code == 200
    body = rec_res.json()
    assert body["faces_detected"] == 1
    assert body["results"][0]["matched"] is True
    assert body["results"][0]["name"] == "Shayan"
    assert body["results"][0]["attendance_logged"] is True

    # Export CSV
    csv_res = client.get("/api/attendance/export")
    assert csv_res.status_code == 200
    assert "Shayan" in csv_res.text
