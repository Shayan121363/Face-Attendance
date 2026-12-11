import time
import cv2

from app.config import settings
from app.database import AttendanceDB
from app.face_encoder import FaceEncoder, TemporalLivenessDetector
from app.vector_store import VectorFaceIndex


def main() -> None:
    db = AttendanceDB(settings.db_path)
    embeddings = db.get_all_embeddings()
    if not embeddings:
        print("No enrolled faces found in database. Add photos to known_faces/ and run `python enroll.py` first.")
        return

    index = VectorFaceIndex(threshold=settings.cosine_match_threshold)
    index.build(embeddings)

    encoder = FaceEncoder(video_mode=True)
    liveness_detector = TemporalLivenessDetector()

    print(f"Loaded {len(embeddings)} person(s), {index.size} embedding(s).")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not access webcam.")
        return

    prev_time = time.perf_counter()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            ts_ms = int(time.monotonic() * 1000)
            faces = encoder.encode_frame_all_faces(frame, timestamp_ms=ts_ms)

            for idx, face in enumerate(faces):
                x1, y1, x2, y2 = face.bbox
                match = index.search(face.embedding)
                track_id = match.name if match.matched and match.name else f"unknown_{idx}"
                liveness = liveness_detector.update(
                    track_id=track_id,
                    avg_ear=face.avg_ear,
                    left_ear=face.left_ear,
                    right_ear=face.right_ear,
                    nose_xy=face.nose_xy,
                )

                if liveness.status == "EYES_CLOSED":
                    label = f"EYES CLOSED (EAR: {liveness.avg_ear:.2f})"
                    color = (0, 0, 255)
                elif match.matched and match.name:
                    if liveness.is_live:
                        label = f"{match.name} ({match.confidence:.0f}% | LIVE)"
                        color = (0, 200, 80)
                        logged, _ = db.log_attendance(
                            name=match.name,
                            confidence=match.confidence,
                            liveness_status=liveness.status,
                            source="webcam_cli",
                        )
                        if logged:
                            print(f"[Attendance Logged] {match.name} ({match.confidence:.1f}%) at {time.strftime('%H:%M:%S')}")
                    else:
                        label = f"{match.name} - BLINK TO VERIFY"
                        color = (0, 215, 255)
                else:
                    label = f"Unknown (sim: {match.similarity:.2f})"
                    color = (0, 140, 255)

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.rectangle(frame, (x1, max(0, y1 - 26)), (x2, y1), color, -1)
                cv2.putText(
                    frame, label, (x1 + 5, max(18, y1 - 7)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2,
                )
                sub = f"EAR: {liveness.avg_ear:.2f} | Blinks: {liveness.blink_count}"
                cv2.putText(
                    frame, sub, (x1, y2 + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1,
                )

            now = time.perf_counter()
            fps = 1.0 / max(1e-6, now - prev_time)
            prev_time = now
            cv2.putText(
                frame, f"FPS: {int(fps)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 0), 2,
            )

            cv2.imshow("AI Face Attendance v2.0 (Press 'q' to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
