import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    """Centralized application configuration with environment variable overrides."""

    base_dir: Path = BASE_DIR
    models_dir: Path = Path(os.getenv("FACE_MODELS_DIR", BASE_DIR / "models"))
    known_faces_dir: Path = Path(os.getenv("KNOWN_FACES_DIR", BASE_DIR / "known_faces"))
    db_path: Path = Path(os.getenv("ATTENDANCE_DB_PATH", BASE_DIR / "attendance.db"))
    legacy_csv_path: Path = Path(os.getenv("ATTENDANCE_CSV_PATH", BASE_DIR / "attendance.csv"))

    # Model files
    landmarker_model_path: Path = Path(
        os.getenv("LANDMARKER_MODEL_PATH", BASE_DIR / "face_landmarker.task")
    )
    sface_model_path: Path = Path(
        os.getenv("SFACE_MODEL_PATH", BASE_DIR / "models" / "face_recognition_sface_2021dec.onnx")
    )
    yunet_model_path: Path = Path(
        os.getenv("YUNET_MODEL_PATH", BASE_DIR / "models" / "face_detection_yunet_2023mar.onnx")
    )

    # Recognition & Liveness thresholds
    # SFace cosine similarity >= 0.363 is OpenCV's recommended match threshold
    cosine_match_threshold: float = float(os.getenv("COSINE_MATCH_THRESHOLD", "0.40"))
    ear_blink_threshold: float = float(os.getenv("EAR_BLINK_THRESHOLD", "0.20"))
    ear_open_threshold: float = float(os.getenv("EAR_OPEN_THRESHOLD", "0.22"))
    liveness_window_seconds: float = float(os.getenv("LIVENESS_WINDOW_SECONDS", "4.0"))
    min_detection_confidence: float = float(os.getenv("MIN_DETECTION_CONFIDENCE", "0.6"))
    max_faces: int = int(os.getenv("MAX_FACES", "5"))

    # Attendance cooldown (seconds) for repeated check-in prevention within same day
    attendance_once_per_day: bool = os.getenv("ATTENDANCE_ONCE_PER_DAY", "true").lower() == "true"


settings = Settings()
