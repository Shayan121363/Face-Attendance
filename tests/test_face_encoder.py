from pathlib import Path
import cv2
import numpy as np

from app.face_encoder import FaceEncoder, TemporalLivenessDetector, compute_ear


def test_compute_ear_open_vs_closed():
    open_eye = np.array(
        [[0, 0], [1, 2], [2, 2], [3, 0], [2, -2], [1, -2]], dtype=np.float32
    )
    closed_eye = np.array(
        [[0, 0], [1, 0.1], [2, 0.1], [3, 0], [2, -0.1], [1, -0.1]], dtype=np.float32
    )
    assert compute_ear(open_eye) > 0.5
    assert compute_ear(closed_eye) < 0.1


def test_temporal_liveness_requires_blink_cycle():
    detector = TemporalLivenessDetector(
        blink_threshold=0.20, open_threshold=0.22, window_seconds=4.0
    )

    # Static open eyes (e.g., printed photo) -> not verified yet
    r1 = detector.update("p1", avg_ear=0.30, left_ear=0.30, right_ear=0.30, nose_xy=(100.0, 100.0), now=1.0)
    assert not r1.is_live
    assert r1.status == "BLINK_REQUIRED"

    # Eyes close
    r2 = detector.update("p1", avg_ear=0.14, left_ear=0.14, right_ear=0.14, nose_xy=(100.0, 100.0), now=1.2)
    assert not r2.is_live
    assert r2.status == "EYES_CLOSED"

    # Eyes reopen -> blink completed -> LIVE
    r3 = detector.update("p1", avg_ear=0.29, left_ear=0.29, right_ear=0.29, nose_xy=(100.0, 100.0), now=1.4)
    assert r3.is_live
    assert r3.status == "VERIFIED"
    assert r3.blink_count == 1


def test_sface_embedding_extraction_on_sample_image():
    sample = Path("known_faces/shayan.jpg")
    if not sample.exists():
        return
    img = cv2.imread(str(sample))
    encoder = FaceEncoder(video_mode=False)
    emb = encoder.encode_image(img)
    assert emb is not None
    assert emb.shape == (128,)
    assert np.isclose(np.linalg.norm(emb), 1.0, atol=1e-4)


def test_yunet_fallback_embedding_extraction():
    sample = Path("known_faces/shayan.jpg")
    if not sample.exists():
        return
    img = cv2.imread(str(sample))
    encoder = FaceEncoder(video_mode=False, prefer_yunet=True)
    assert encoder.backend == "yunet"
    emb = encoder.encode_image(img)
    assert emb is not None
    assert emb.shape == (128,)
    assert np.isclose(np.linalg.norm(emb), 1.0, atol=1e-4)
    faces = encoder.encode_frame_all_faces(img)
    assert len(faces) >= 1
