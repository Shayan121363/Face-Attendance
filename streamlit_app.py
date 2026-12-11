import os
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import streamlit as st

from app.config import settings
from app.database import AttendanceDB
from app.face_encoder import FaceEncoder
from app.vector_store import VectorFaceIndex

st.set_page_config(
    page_title="AI Face Attendance & Anti-Spoofing",
    page_icon="🛡️",
    layout="wide",
)


@st.cache_resource
def get_encoder() -> FaceEncoder:
    return FaceEncoder(video_mode=False)


@st.cache_resource
def get_db() -> AttendanceDB:
    db = AttendanceDB(settings.db_path)
    if db.get_stats()["total_embeddings"] == 0 and settings.known_faces_dir.exists():
        encoder = get_encoder()
        for filename in sorted(os.listdir(settings.known_faces_dir)):
            if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            person_name = Path(filename).stem.split("_")[0].split("-")[0].capitalize()
            img = cv2.imread(str(settings.known_faces_dir / filename))
            if img is None:
                continue
            emb = encoder.encode_image(img)
            if emb is not None:
                db.add_embedding(name=person_name, embedding=emb, source_label=filename)
    return db


def decode_uploaded_image(uploaded_file) -> Optional[np.ndarray]:
    if uploaded_file is None:
        return None
    raw = np.frombuffer(uploaded_file.getvalue(), dtype=np.uint8)
    return cv2.imdecode(raw, cv2.IMREAD_COLOR)


def build_index(db: AttendanceDB, threshold: float) -> VectorFaceIndex:
    idx = VectorFaceIndex(threshold=threshold)
    idx.build(db.get_all_embeddings())
    return idx


def main() -> None:
    db = get_db()
    encoder = get_encoder()

    with st.sidebar:
        st.title("⚙️ Engine Settings")
        st.caption("SFace 128D Deep CNN + MediaPipe 5-Point Alignment")
        threshold = st.slider(
            "Cosine Similarity Threshold",
            min_value=0.25,
            max_value=0.70,
            value=float(settings.cosine_match_threshold),
            step=0.01,
            help="Higher values require stricter facial match.",
        )
        once_per_day = st.toggle(
            "Once-Per-Day Attendance",
            value=settings.attendance_once_per_day,
            help="Prevents duplicate check-ins on the same calendar date.",
        )
        st.divider()
        st.markdown("**Architecture**")
        st.markdown("- Detector: MediaPipe FaceLandmarker\n- Alignment: 5-pt Similarity Transform\n- Embedding: SFace 128D (L2-norm)\n- Storage: SQLite + Vectorized BLAS")

    index = build_index(db, threshold)
    stats = db.get_stats()

    st.title("🛡️ AI Face Attendance & Anti-Spoofing System")
    st.caption("Real-time facial verification, EAR liveness checks, and SQLite attendance analytics.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Enrolled People", stats["total_enrolled"])
    c2.metric("Stored Embeddings", stats["total_embeddings"])
    c3.metric("Present Today", stats["present_today"])
    c4.metric("Total Check-Ins", stats["total_logs"])

    tab_verify, tab_enroll, tab_logs = st.tabs(
        ["📷 Live Check-In", "👤 Enroll & Directory", "📊 Attendance Logs"]
    )

    with tab_verify:
        col_in, col_out = st.columns([1, 1])
        with col_in:
            source_mode = st.radio(
                "Input Source", ["Upload Image", "Webcam Snapshot"], horizontal=True
            )
            img_file = (
                st.camera_input("Capture frame for verification")
                if source_mode == "Webcam Snapshot"
                else st.file_uploader("Upload a photo to verify", type=["jpg", "jpeg", "png"], key="verify_upload")
            )
            auto_log = st.checkbox("Automatically log attendance on verified match", value=True)

        with col_out:
            if img_file is not None:
                frame = decode_uploaded_image(img_file)
                if frame is None:
                    st.error("Could not decode image.")
                else:
                    faces = encoder.encode_frame_all_faces(frame)
                    annotated = frame.copy()
                    if not faces:
                        st.warning("No face detected in the image.")
                    else:
                        for face in faces:
                            x1, y1, x2, y2 = face.bbox
                            match = index.search(face.embedding)
                            eyes_open = face.avg_ear >= settings.ear_blink_threshold
                            liveness_status = "EYES_OPEN" if eyes_open else "EYES_CLOSED"

                            if not eyes_open:
                                color = (0, 0, 255)
                                label = f"EYES CLOSED (EAR {face.avg_ear:.2f})"
                            elif match.matched and match.name:
                                color = (16, 185, 129)
                                label = f"{match.name} ({match.confidence:.1f}%)"
                                if auto_log:
                                    logged, _ = db.log_attendance(
                                        name=match.name,
                                        confidence=match.confidence,
                                        liveness_status=liveness_status,
                                        source="streamlit",
                                        once_per_day=once_per_day,
                                    )
                                    if logged:
                                        st.success(f"✅ Attendance logged for **{match.name}** ({match.confidence:.1f}% match).")
                                    else:
                                        st.info(f"ℹ️ **{match.name}** recognized ({match.confidence:.1f}%). Already checked in today.")
                            else:
                                color = (245, 158, 11)
                                label = f"Unknown (sim {match.similarity:.2f})"

                            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                            cv2.putText(
                                annotated,
                                label,
                                (x1, max(20, y1 - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.65,
                                color,
                                2,
                            )

                        st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)
            else:
                st.info("Provide a webcam snapshot or upload an image to run recognition.")

    with tab_enroll:
        col_form, col_dir = st.columns([1, 1])
        with col_form:
            st.subheader("Enroll New Person / Sample")
            name = st.text_input("Full Name", placeholder="e.g. Shayan")
            role = st.text_input("Role", value="Member")
            enroll_src = st.radio(
                "Enrollment Source", ["Upload Photo", "Webcam Capture"], horizontal=True
            )
            enroll_file = (
                st.camera_input("Capture enrollment photo", key="enroll_cam")
                if enroll_src == "Webcam Capture"
                else st.file_uploader("Upload clear front-facing photo", type=["jpg", "jpeg", "png"], key="enroll_upload")
            )

            if st.button("Enroll Face", type="primary"):
                if not name.strip():
                    st.error("Please enter a name.")
                elif enroll_file is None:
                    st.error("Please provide a photo.")
                else:
                    img = decode_uploaded_image(enroll_file)
                    emb = encoder.encode_image(img) if img is not None else None
                    if emb is None:
                        st.error("No face detected. Please use a clear, front-facing photo.")
                    else:
                        db.add_embedding(
                            name=name.strip(),
                            embedding=emb,
                            source_label=getattr(enroll_file, "name", "streamlit_cam"),
                            role=role.strip() or "Member",
                        )
                        st.success(f"Enrolled **{name.strip()}** successfully!")
                        st.rerun()

        with col_dir:
            st.subheader("Enrolled Directory")
            persons = db.list_persons()
            if not persons:
                st.info("No enrolled individuals yet.")
            else:
                for p in persons:
                    row_c1, row_c2, row_c3 = st.columns([3, 2, 1])
                    row_c1.markdown(f"**{p['name']}** ({p['role']})")
                    row_c2.caption(f"{p['sample_count']} sample(s)")
                    if row_c3.button("Delete", key=f"del_{p['id']}"):
                        db.delete_person(p["name"])
                        st.rerun()

    with tab_logs:
        f_col1, f_col2, f_col3 = st.columns([1, 1, 1])
        filter_date = f_col1.text_input("Filter by Date (YYYY-MM-DD)", value="")
        filter_name = f_col2.text_input("Filter by Name", value="")
        logs = db.get_attendance_logs(
            date=filter_date.strip() or None,
            name=filter_name.strip() or None,
            limit=500,
        )
        csv_data = db.export_csv(date=filter_date.strip() or None)
        f_col3.download_button(
            "⬇️ Export CSV",
            data=csv_data,
            file_name=f"attendance_{filter_date.strip() or datetime.now().strftime('%Y-%m-%d')}.csv",
            mime="text/csv",
        )
        if logs:
            st.dataframe(logs, use_container_width=True, hide_index=True)
        else:
            st.info("No attendance records match the current filter.")


if __name__ == "__main__":
    main()
