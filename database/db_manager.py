"""
SQLite Database Manager for Face Mask Detection System
"""
import sqlite3
import os
import json
import datetime
import threading
from config import DB_PATH

_lock = threading.Lock()


def get_connection():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with _lock:
        conn = get_connection()
        c = conn.cursor()

        # ── Persons table (known faces) ──────────────────────────────────────
        c.execute("""
            CREATE TABLE IF NOT EXISTS persons (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                name        TEXT NOT NULL,
                image_path  TEXT,
                encoding    TEXT,          -- JSON list of floats
                created_at  DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # ── Detection events ─────────────────────────────────────────────────
        c.execute("""
            CREATE TABLE IF NOT EXISTS detection_events (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id      TEXT,
                track_id        INTEGER,
                person_id       INTEGER,        -- NULL = unknown
                person_name     TEXT,
                source_type     TEXT,           -- 'camera' | 'image' | 'video'
                source_name     TEXT,
                mask_status     TEXT,           -- 'with_mask' | 'without_mask' | 'mask_incorrect'
                compliance_pct  REAL,
                bbox_x1         INTEGER,
                bbox_y1         INTEGER,
                bbox_x2         INTEGER,
                bbox_y2         INTEGER,
                frame_number    INTEGER,
                timestamp       DATETIME DEFAULT CURRENT_TIMESTAMP,
                extra           TEXT            -- JSON extras
            )
        """)

        # ── Compliance sessions ───────────────────────────────────────────────
        c.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                id          TEXT PRIMARY KEY,
                source_type TEXT,
                source_name TEXT,
                started_at  DATETIME DEFAULT CURRENT_TIMESTAMP,
                ended_at    DATETIME,
                total_detections INTEGER DEFAULT 0,
                violations  INTEGER DEFAULT 0
            )
        """)

        # ── Alerts log ───────────────────────────────────────────────────────
        c.execute("""
            CREATE TABLE IF NOT EXISTS alerts (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id      TEXT,
                track_id        INTEGER,
                person_name     TEXT,
                compliance_pct  REAL,
                alert_type      TEXT,
                timestamp       DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)

        conn.commit()
        conn.close()


# ── Person CRUD ──────────────────────────────────────────────────────────────

def add_person(name: str, image_path: str, encoding: list) -> int:
    with _lock:
        conn = get_connection()
        c = conn.cursor()
        c.execute(
            "INSERT INTO persons (name, image_path, encoding) VALUES (?,?,?)",
            (name, image_path, json.dumps(encoding))
        )
        pid = c.lastrowid
        conn.commit()
        conn.close()
    return pid


def get_all_persons():
    conn = get_connection()
    c = conn.cursor()
    c.execute("SELECT * FROM persons")
    rows = [dict(r) for r in c.fetchall()]
    conn.close()
    for r in rows:
        if r.get("encoding"):
            r["encoding"] = json.loads(r["encoding"])
    return rows


def delete_person(pid: int):
    with _lock:
        conn = get_connection()
        conn.execute("DELETE FROM persons WHERE id=?", (pid,))
        conn.commit()
        conn.close()


# ── Detection Event CRUD ─────────────────────────────────────────────────────

def log_detection(session_id, track_id, person_name, source_type, source_name,
                  mask_status, compliance_pct, bbox, frame_number=0, person_id=None, extra=None):
    with _lock:
        conn = get_connection()
        x1, y1, x2, y2 = bbox
        conn.execute("""
            INSERT INTO detection_events
                (session_id, track_id, person_id, person_name, source_type, source_name,
                 mask_status, compliance_pct, bbox_x1, bbox_y1, bbox_x2, bbox_y2,
                 frame_number, extra)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, (session_id, track_id, person_id, person_name, source_type, source_name,
              mask_status, compliance_pct, x1, y1, x2, y2, frame_number,
              json.dumps(extra or {})))
        conn.commit()
        conn.close()


def log_alert(session_id, track_id, person_name, compliance_pct, alert_type="beep"):
    with _lock:
        conn = get_connection()
        conn.execute("""
            INSERT INTO alerts (session_id, track_id, person_name, compliance_pct, alert_type)
            VALUES (?,?,?,?,?)
        """, (session_id, track_id, person_name, compliance_pct, alert_type))
        conn.commit()
        conn.close()


def get_detections(limit=200, session_id=None, source_type=None):
    conn = get_connection()
    q = "SELECT * FROM detection_events"
    params = []
    filters = []
    if session_id:
        filters.append("session_id=?"); params.append(session_id)
    if source_type:
        filters.append("source_type=?"); params.append(source_type)
    if filters:
        q += " WHERE " + " AND ".join(filters)
    q += " ORDER BY timestamp DESC LIMIT ?"
    params.append(limit)
    rows = [dict(r) for r in conn.execute(q, params).fetchall()]
    conn.close()
    return rows


def get_alerts(limit=100):
    conn = get_connection()
    rows = [dict(r) for r in conn.execute(
        "SELECT * FROM alerts ORDER BY timestamp DESC LIMIT ?", (limit,)).fetchall()]
    conn.close()
    return rows


def get_compliance_stats(session_id=None):
    conn = get_connection()
    base = "FROM detection_events"
    where = ""
    params = []
    if session_id:
        where = " WHERE session_id=?"; params.append(session_id)

    total = conn.execute(f"SELECT COUNT(*) {base}{where}", params).fetchone()[0]
    compliant = conn.execute(
        f"SELECT COUNT(*) {base}{where + (' AND' if where else ' WHERE')} compliance_pct>=50",
        params + []  # copy
    ).fetchone()[0]
    violations = conn.execute(
        f"SELECT COUNT(*) {base}{where + (' AND' if where else ' WHERE')} compliance_pct<50",
        params
    ).fetchone()[0]
    avg = conn.execute(
        f"SELECT AVG(compliance_pct) {base}{where}", params).fetchone()[0] or 0
    conn.close()
    return {
        "total": total,
        "compliant": compliant,
        "violations": violations,
        "compliance_rate": round(compliant / total * 100, 1) if total else 0,
        "avg_compliance": round(avg, 1)
    }


# ── Session CRUD ─────────────────────────────────────────────────────────────

def create_session(session_id, source_type, source_name):
    with _lock:
        conn = get_connection()
        conn.execute("""
            INSERT OR REPLACE INTO sessions (id, source_type, source_name)
            VALUES (?,?,?)
        """, (session_id, source_type, source_name))
        conn.commit()
        conn.close()


def close_session(session_id):
    with _lock:
        conn = get_connection()
        stats = get_compliance_stats(session_id)
        conn.execute("""
            UPDATE sessions SET ended_at=CURRENT_TIMESTAMP,
                total_detections=?, violations=?
            WHERE id=?
        """, (stats["total"], stats["violations"], session_id))
        conn.commit()
        conn.close()


# Initialize on import
init_db()
