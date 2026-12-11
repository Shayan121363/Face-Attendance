from datetime import datetime
import numpy as np

from app.database import AttendanceDB


def test_attendance_duplicate_prevention_and_midnight_rollover(tmp_path):
    db = AttendanceDB(tmp_path / "test.db")
    vec = np.ones(128, dtype=np.float32)
    db.add_embedding("Alice", vec, role="Engineer")

    day1 = datetime(2026, 12, 5, 9, 0, 0)
    day1_later = datetime(2026, 12, 5, 14, 0, 0)
    day2 = datetime(2026, 12, 6, 9, 0, 0)

    logged1, rec1 = db.log_attendance("Alice", confidence=92.5, now=day1)
    assert logged1 is True
    assert rec1["person_name"] == "Alice"

    # Same day duplicate blocked
    logged2, rec2 = db.log_attendance("Alice", confidence=93.0, now=day1_later)
    assert logged2 is False
    assert rec2 is None

    # Next day allowed (midnight rollover)
    logged3, rec3 = db.log_attendance("Alice", confidence=91.0, now=day2)
    assert logged3 is True
    assert rec3["date"] == "2026-12-06"

    csv_out = db.export_csv()
    assert "Alice" in csv_out
    assert "2026-12-05" in csv_out
    assert "2026-12-06" in csv_out


def test_delete_person_cascades_embeddings(tmp_path):
    db = AttendanceDB(tmp_path / "test.db")
    db.add_embedding("Bob", np.ones(128, dtype=np.float32))
    assert len(db.list_persons()) == 1
    assert db.delete_person("Bob") is True
    assert len(db.list_persons()) == 0
    assert db.get_all_embeddings() == {}
