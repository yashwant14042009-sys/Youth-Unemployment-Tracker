"""SQLite database layer for Youth Unemployment Analyzer & Career Support System."""

from __future__ import annotations

import csv
import base64
import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import time
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
_db_path = Path(os.environ.get("YCP_DB_PATH", "ycp_platform.db")).expanduser()
DB_PATH = _db_path if _db_path.is_absolute() else BASE_DIR / _db_path
DB_PATH.parent.mkdir(parents=True, exist_ok=True)
DATA_DIR = BASE_DIR / "data"


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def hash_password(password: str) -> str:
    """Hash a password with a unique salt using the standard library."""
    iterations = 310_000
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return "pbkdf2_sha256${}${}${}".format(
        iterations,
        base64.urlsafe_b64encode(salt).decode("ascii"),
        base64.urlsafe_b64encode(digest).decode("ascii"),
    )


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify current PBKDF2 hashes and legacy SHA-256 demo hashes."""
    if stored_hash.startswith("pbkdf2_sha256$"):
        try:
            _, rounds, salt_text, digest_text = stored_hash.split("$", 3)
            iterations = int(rounds)
            if not 100_000 <= iterations <= 1_000_000:
                return False
            salt = base64.urlsafe_b64decode(salt_text.encode("ascii"))
            expected = base64.urlsafe_b64decode(digest_text.encode("ascii"))
            actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
            return hmac.compare_digest(actual, expected)
        except (ValueError, TypeError):
            return False
    # Upgrade path for accounts created by the previous demo version.
    return hmac.compare_digest(hashlib.sha256(password.encode("utf-8")).hexdigest(), stored_hash)


def init_db() -> None:
    """Create tables if they do not exist and seed from CSV datasets."""
    with get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'student',
                college_or_company TEXT DEFAULT '',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS student_profiles (
                user_id TEXT PRIMARY KEY,
                target_role TEXT DEFAULT '',
                dream_company TEXT DEFAULT '',
                skills_json TEXT DEFAULT '[]',
                verified_json TEXT DEFAULT '{}',
                soft_scores_json TEXT DEFAULT 'null',
                mock_scores_json TEXT DEFAULT '{}',
                courses_json TEXT DEFAULT '{}',
                links_json TEXT DEFAULT '{"linkedin":"","github":"","leetcode":"","site":""}',
                resume_name TEXT DEFAULT '',
                resume_text TEXT DEFAULT '',
                projects_json TEXT DEFAULT '[]',
                certs_json TEXT DEFAULT '[]',
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS jobs (
                job_id TEXT PRIMARY KEY,
                company TEXT NOT NULL,
                role TEXT NOT NULL,
                job_type TEXT NOT NULL,
                location TEXT NOT NULL,
                interview_date TEXT DEFAULT '',
                deadline TEXT DEFAULT '',
                eligibility TEXT DEFAULT '',
                required_skills TEXT NOT NULL,
                salary_lpa REAL DEFAULT 5.0,
                demand_index INTEGER DEFAULT 80,
                created_by TEXT DEFAULT 'system'
            );

            CREATE TABLE IF NOT EXISTS courses (
                course_id TEXT PRIMARY KEY,
                skill TEXT NOT NULL,
                course_type TEXT NOT NULL,
                title TEXT NOT NULL,
                provider TEXT NOT NULL,
                level TEXT NOT NULL,
                duration TEXT NOT NULL,
                certification TEXT NOT NULL,
                rating REAL DEFAULT 4.5,
                price_inr INTEGER DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS applications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                job_id TEXT NOT NULL,
                stage TEXT NOT NULL DEFAULT 'Saved',
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(user_id, job_id)
            );

            CREATE TABLE IF NOT EXISTS proctor_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                session_type TEXT NOT NULL,
                event_type TEXT NOT NULL,
                details TEXT DEFAULT '',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS mentor_requests (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL,
                mentor_id TEXT NOT NULL,
                topic TEXT NOT NULL,
                message TEXT DEFAULT '',
                reply TEXT DEFAULT '',
                status TEXT DEFAULT 'Pending',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS user_app_state (
                user_id TEXT PRIMARY KEY,
                state_json TEXT NOT NULL,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS auth_sessions (
                token_hash TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                expires_at INTEGER NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
            );
            """
        )

        # Seed jobs from CSV if table is empty
        job_count = conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
        jobs_csv = DATA_DIR / "jobs_dataset.csv"
        if job_count == 0 and jobs_csv.exists():
            with jobs_csv.open("r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    conn.execute(
                        """INSERT OR IGNORE INTO jobs
                        (job_id, company, role, job_type, location, interview_date, deadline, eligibility, required_skills, salary_lpa, demand_index)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            row["job_id"],
                            row["company"],
                            row["role"],
                            row["job_type"],
                            row["location"],
                            row["interview_date"],
                            row["deadline"],
                            row["eligibility"],
                            json.dumps(row["required_skills"].split("|")),
                            float(row["salary_lpa"]),
                            int(row["demand_index"]),
                        ),
                    )

        # Seed courses from CSV if table is empty
        course_count = conn.execute("SELECT COUNT(*) FROM courses").fetchone()[0]
        courses_csv = DATA_DIR / "courses_dataset.csv"
        if course_count == 0 and courses_csv.exists():
            with courses_csv.open("r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    conn.execute(
                        """INSERT OR IGNORE INTO courses
                        (course_id, skill, course_type, title, provider, level, duration, certification, rating, price_inr)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            row["course_id"],
                            row["skill"],
                            row["course_type"],
                            row["title"],
                            row["provider"],
                            row["level"],
                            row["duration"],
                            row["certification"],
                            float(row["rating"]),
                            int(row["price_inr"]),
                        ),
                    )
        conn.commit()


SESSION_TTL_SECONDS = 60 * 60 * 24 * 30


def create_session(user_id: str) -> str:
    """Issue a random opaque session token and store only its SHA-256 hash."""
    token = secrets.token_urlsafe(32)
    token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
    now = int(time.time())
    with get_conn() as conn:
        conn.execute("DELETE FROM auth_sessions WHERE expires_at <= ?", (now,))
        conn.execute(
            "INSERT INTO auth_sessions (token_hash, user_id, expires_at) VALUES (?, ?, ?)",
            (token_hash, user_id, now + SESSION_TTL_SECONDS),
        )
        conn.commit()
    return token


def get_session_user(token: str) -> str | None:
    if not token or len(token) > 200:
        return None
    token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
    with get_conn() as conn:
        row = conn.execute(
            "SELECT user_id FROM auth_sessions WHERE token_hash = ? AND expires_at > ?",
            (token_hash, int(time.time())),
        ).fetchone()
    return str(row["user_id"]) if row else None


def revoke_session(token: str) -> None:
    if not token:
        return
    token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
    with get_conn() as conn:
        conn.execute("DELETE FROM auth_sessions WHERE token_hash = ?", (token_hash,))
        conn.commit()


def get_user_app_state(user_id: str) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT state_json FROM user_app_state WHERE user_id = ?", (user_id,)
        ).fetchone()
    if not row:
        return None
    try:
        state = json.loads(row["state_json"])
    except (TypeError, json.JSONDecodeError):
        return None
    return state if isinstance(state, dict) else None


def save_user_app_state(user_id: str, state: dict[str, Any]) -> None:
    state_json = json.dumps(state, ensure_ascii=False, separators=(",", ":"))
    with get_conn() as conn:
        conn.execute(
            """INSERT INTO user_app_state (user_id, state_json, updated_at)
               VALUES (?, ?, CURRENT_TIMESTAMP)
               ON CONFLICT(user_id) DO UPDATE SET
                 state_json = excluded.state_json,
                 updated_at = CURRENT_TIMESTAMP""",
            (user_id, state_json),
        )
        conn.commit()


def list_jobs() -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM jobs ORDER BY demand_index DESC").fetchall()
        result = []
        for r in rows:
            d = dict(r)
            try:
                d["skills"] = json.loads(d["required_skills"])
            except Exception:
                d["skills"] = d["required_skills"].split("|")
            result.append(d)
        return result


def add_job(job: dict[str, Any]) -> dict[str, Any]:
    with get_conn() as conn:
        conn.execute(
            """INSERT INTO jobs
            (job_id, company, role, job_type, location, interview_date, deadline, eligibility, required_skills, salary_lpa, demand_index, created_by)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                job["job_id"],
                job["company"],
                job["role"],
                job["job_type"],
                job["location"],
                job.get("interview_date", "2026-11-25"),
                job.get("deadline", "2026-11-20"),
                job.get("eligibility", "Set by employer"),
                json.dumps(job["skills"]),
                float(job.get("salary_lpa", 6.0)),
                int(job.get("demand_index", 85)),
                job.get("created_by", "employer"),
            ),
        )
        conn.commit()
    return job


def log_proctor_event(user_id: str, session_type: str, event_type: str, details: str = "") -> None:
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO proctor_logs (user_id, session_type, event_type, details) VALUES (?, ?, ?, ?)",
            (user_id, session_type, event_type, details),
        )
        conn.commit()
