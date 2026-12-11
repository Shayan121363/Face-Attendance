from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from app.config import settings
from app.database import AttendanceDB
from app.face_encoder import FaceEncoder
from app.vector_store import VectorFaceIndex

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


def _decode_image_bytes(raw_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid or corrupted image file.")
    return img


def create_app(
    db: Optional[AttendanceDB] = None,
    encoder: Optional[FaceEncoder] = None,
) -> FastAPI:
    app = FastAPI(
        title="AI Face Attendance & Anti-Spoofing API",
        version="2.0.0",
        description="Real-time face recognition, liveness verification, and attendance management.",
    )

    state = {
        "db": db or AttendanceDB(settings.db_path),
        "encoder": encoder,  # Lazy-loaded on first inference if None
        "index": VectorFaceIndex(threshold=settings.cosine_match_threshold),
    }
    state["index"].build(state["db"].get_all_embeddings())

    def get_encoder() -> FaceEncoder:
        if state["encoder"] is None:
            state["encoder"] = FaceEncoder(video_mode=False)
        return state["encoder"]

    def rebuild_index() -> None:
        state["index"].build(state["db"].get_all_embeddings())

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def root():
        index_file = STATIC_DIR / "index.html"
        if not index_file.exists():
            return {"message": "AI Face Attendance API v2.0. Visit /docs for Swagger UI."}
        return FileResponse(str(index_file))

    @app.get("/api/health")
    def health():
        return {
            "status": "ok",
            "enrolled_embeddings": state["index"].size,
            "model": "SFace-128D + MediaPipe-FaceLandmarker",
        }

    @app.get("/api/stats")
    def stats(date: Optional[str] = Query(default=None)):
        return state["db"].get_stats(date=date)

    @app.get("/api/persons")
    def list_persons():
        return {"persons": state["db"].list_persons()}

    @app.delete("/api/persons/{name}")
    def delete_person(name: str):
        deleted = state["db"].delete_person(name)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Person '{name}' not found.")
        rebuild_index()
        return {"deleted": True, "name": name}

    @app.post("/api/enroll")
    async def enroll_person(
        name: str = Form(...),
        role: str = Form("Member"),
        file: UploadFile = File(...),
    ):
        raw = await file.read()
        img = _decode_image_bytes(raw)
        emb = get_encoder().encode_image(img)
        if emb is None:
            raise HTTPException(
                status_code=422,
                detail="No face detected in the uploaded image. Please use a clear, front-facing photo.",
            )

        emb_id = state["db"].add_embedding(
            name=name,
            embedding=emb,
            source_label=file.filename or "web_upload",
            role=role,
        )
        rebuild_index()
        return {
            "status": "enrolled",
            "embedding_id": emb_id,
            "name": name.strip(),
            "role": role,
            "total_embeddings": state["index"].size,
        }

    @app.post("/api/recognize")
    async def recognize_face(
        file: UploadFile = File(...),
        log_attendance: bool = Form(True),
    ):
        raw = await file.read()
        img = _decode_image_bytes(raw)
        faces = get_encoder().encode_frame_all_faces(img)

        if not faces:
            return {"faces_detected": 0, "results": []}

        results = []
        for face in faces:
            match = state["index"].search(face.embedding)
            eyes_open = face.avg_ear >= settings.ear_blink_threshold
            liveness_status = "EYES_OPEN" if eyes_open else "EYES_CLOSED"

            logged = False
            if log_attendance and match.matched and eyes_open and match.name:
                logged, _ = state["db"].log_attendance(
                    name=match.name,
                    confidence=match.confidence,
                    liveness_status=liveness_status,
                    source="web_api",
                )

            results.append(
                {
                    "bbox": list(face.bbox),
                    "matched": match.matched,
                    "name": match.name,
                    "similarity": round(match.similarity, 4),
                    "confidence": match.confidence,
                    "avg_ear": round(face.avg_ear, 4),
                    "liveness_status": liveness_status,
                    "attendance_logged": logged,
                }
            )

        return {"faces_detected": len(results), "results": results}

    @app.get("/api/attendance")
    def get_attendance(
        date: Optional[str] = Query(default=None),
        name: Optional[str] = Query(default=None),
        limit: int = Query(default=200, ge=1, le=2000),
    ):
        logs = state["db"].get_attendance_logs(date=date, name=name, limit=limit)
        return {"count": len(logs), "logs": logs}

    @app.get("/api/attendance/export")
    def export_attendance(date: Optional[str] = Query(default=None)):
        csv_text = state["db"].export_csv(date=date)
        filename = f"attendance_{date or 'all'}.csv"
        return PlainTextResponse(
            content=csv_text,
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    return app


app = create_app()
