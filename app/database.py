import csv
import io
import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from app.config import settings


class AttendanceDB:
    """
    SQLite-backed persistence layer for enrolled persons, 128D face embeddings,
    and daily attendance logs with confidence scores and liveness metadata.
    """

    def __init__(self, db_path: Path = settings.db_path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS persons (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL UNIQUE,
                    role TEXT DEFAULT 'Member',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS face_embeddings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    person_id INTEGER NOT NULL,
                    embedding_json TEXT NOT NULL,
                    source_label TEXT DEFAULT 'upload',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (person_id) REFERENCES persons(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS attendance_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    person_id INTEGER NOT NULL,
                    person_name TEXT NOT NULL,
                    date TEXT NOT NULL,
                    time TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    liveness_status TEXT NOT NULL,
                    source TEXT DEFAULT 'webcam',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (person_id) REFERENCES persons(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_attendance_date_person
                ON attendance_logs(date, person_id);
                """
            )

    def upsert_person(self, name: str, role: str = "Member") -> int:
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Person name cannot be empty.")
        now = datetime.now().isoformat(timespec="seconds")
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id FROM persons WHERE LOWER(name) = LOWER(?)", (clean_name,)
            ).fetchone()
            if row:
                return int(row["id"])
            cur = conn.execute(
                "INSERT INTO persons (name, role, created_at) VALUES (?, ?, ?)",
                (clean_name, role, now),
            )
            return int(cur.lastrowid)

    def add_embedding(
        self, name: str, embedding: np.ndarray, source_label: str = "upload", role: str = "Member"
    ) -> int:
        person_id = self.upsert_person(name, role=role)
        now = datetime.now().isoformat(timespec="seconds")
        emb_json = json.dumps(embedding.astype(float).tolist())
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO face_embeddings (person_id, embedding_json, source_label, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (person_id, emb_json, source_label, now),
            )
            return int(cur.lastrowid)

    def delete_person(self, name: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM persons WHERE LOWER(name) = LOWER(?)", (name.strip(),))
            return cur.rowcount > 0

    def get_all_embeddings(self) -> Dict[str, List[np.ndarray]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT p.name, f.embedding_json
                FROM face_embeddings f
                JOIN persons p ON p.id = f.person_id
                ORDER BY p.name ASC, f.id ASC
                """
            ).fetchall()

        db: Dict[str, List[np.ndarray]] = {}
        for row in rows:
            vec = np.array(json.loads(row["embedding_json"]), dtype=np.float32)
            db.setdefault(row["name"], []).append(vec)
        return db

    def list_persons(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT p.id, p.name, p.role, p.created_at, COUNT(f.id) AS sample_count
                FROM persons p
                LEFT JOIN face_embeddings f ON f.person_id = p.id
                GROUP BY p.id
                ORDER BY p.name ASC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def log_attendance(
        self,
        name: str,
        confidence: float,
        liveness_status: str = "VERIFIED",
        source: str = "webcam",
        once_per_day: bool = settings.attendance_once_per_day,
        now: Optional[datetime] = None,
    ) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """
        Logs attendance for an enrolled person.
        Queries SQLite directly for today's date so midnight rollovers work seamlessly.
        Returns (logged: bool, record: dict | None).
        """
        ts = now or datetime.now()
        date_str = ts.strftime("%Y-%m-%d")
        time_str = ts.strftime("%H:%M:%S")
        iso_str = ts.isoformat(timespec="seconds")

        with self._connect() as conn:
            person = conn.execute(
                "SELECT id, name FROM persons WHERE LOWER(name) = LOWER(?)", (name.strip(),)
            ).fetchone()
            if not person:
                return False, None

            person_id = int(person["id"])
            canonical_name = str(person["name"])

            if once_per_day:
                existing = conn.execute(
                    "SELECT id FROM attendance_logs WHERE person_id = ? AND date = ?",
                    (person_id, date_str),
                ).fetchone()
                if existing:
                    return False, None

            cur = conn.execute(
                """
                INSERT INTO attendance_logs
                    (person_id, person_name, date, time, confidence, liveness_status, source, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    person_id,
                    canonical_name,
                    date_str,
                    time_str,
                    round(float(confidence), 4),
                    liveness_status,
                    source,
                    iso_str,
                ),
            )
            record = {
                "id": int(cur.lastrowid),
                "person_name": canonical_name,
                "date": date_str,
                "time": time_str,
                "confidence": round(float(confidence), 4),
                "liveness_status": liveness_status,
                "source": source,
            }
            return True, record

    def get_attendance_logs(
        self, date: Optional[str] = None, name: Optional[str] = None, limit: int = 200
    ) -> List[Dict[str, Any]]:
        query = "SELECT id, person_name, date, time, confidence, liveness_status, source FROM attendance_logs WHERE 1=1"
        params: List[Any] = []
        if date:
            query += " AND date = ?"
            params.append(date)
        if name:
            query += " AND LOWER(person_name) LIKE LOWER(?)"
            params.append(f"%{name.strip()}%")
        query += " ORDER BY date DESC, time DESC, id DESC LIMIT ?"
        params.append(limit)

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]

    def get_stats(self, date: Optional[str] = None) -> Dict[str, Any]:
        target_date = date or datetime.now().strftime("%Y-%m-%d")
        with self._connect() as conn:
            total_persons = conn.execute("SELECT COUNT(*) FROM persons").fetchone()[0]
            total_embeddings = conn.execute("SELECT COUNT(*) FROM face_embeddings").fetchone()[0]
            present_today = conn.execute(
                "SELECT COUNT(DISTINCT person_id) FROM attendance_logs WHERE date = ?",
                (target_date,),
            ).fetchone()[0]
            total_logs = conn.execute("SELECT COUNT(*) FROM attendance_logs").fetchone()[0]
        return {
            "date": target_date,
            "total_enrolled": int(total_persons),
            "total_embeddings": int(total_embeddings),
            "present_today": int(present_today),
            "total_logs": int(total_logs),
        }

    def export_csv(self, date: Optional[str] = None) -> str:
        logs = self.get_attendance_logs(date=date, limit=10000)
        buf = io.StringIO()
        writer = csv.DictWriter(
            buf,
            fieldnames=["id", "person_name", "date", "time", "confidence", "liveness_status", "source"],
        )
        writer.writeheader()
        writer.writerows(logs)
        return buf.getvalue()
