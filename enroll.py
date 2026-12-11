import argparse
import os
from pathlib import Path

import cv2

from app.config import settings
from app.database import AttendanceDB
from app.face_encoder import FaceEncoder


def batch_enroll(
    known_faces_dir: Path = settings.known_faces_dir,
    db_path: Path = settings.db_path,
) -> int:
    """
    Scans known_faces_dir for images (e.g. shayan_1.jpg, ali.png),
    extracts 128D SFace embeddings, and stores them in SQLite.
    """
    known_faces_dir = Path(known_faces_dir)
    if not known_faces_dir.exists():
        known_faces_dir.mkdir(parents=True, exist_ok=True)
        print(f"Created directory: {known_faces_dir}")
        return 0

    encoder = FaceEncoder(video_mode=False)
    db = AttendanceDB(db_path)

    enrolled_count = 0
    for filename in sorted(os.listdir(known_faces_dir)):
        if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        base_name = os.path.splitext(filename)[0]
        person_name = base_name.split("_")[0].split("-")[0].capitalize()
        img_path = known_faces_dir / filename
        image = cv2.imread(str(img_path))

        if image is None:
            print(f"[warn] Could not read {img_path}, skipping.")
            continue

        embedding = encoder.encode_image(image)
        if embedding is None:
            print(f"[warn] No face detected in {img_path}, skipping.")
            continue

        db.add_embedding(name=person_name, embedding=embedding, source_label=filename)
        enrolled_count += 1
        print(f"[ok] Enrolled {person_name} from {filename}")

    stats = db.get_stats()
    print(
        f"Done: {enrolled_count} image(s) processed. "
        f"Database now has {stats['total_enrolled']} person(s) and {stats['total_embeddings']} embedding(s)."
    )
    return enrolled_count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch-enroll faces from known_faces/ into SQLite.")
    parser.add_argument("--dir", type=Path, default=settings.known_faces_dir, help="Directory of known face images")
    parser.add_argument("--db", type=Path, default=settings.db_path, help="SQLite database path")
    args = parser.parse_args()
    batch_enroll(known_faces_dir=args.dir, db_path=args.db)
