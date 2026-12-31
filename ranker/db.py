"""SQLite storage for resumes, skill requirements and ranking results."""

import hashlib
import json
import sqlite3
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

from .documents import Requirement, extract_text
from .entities import extract_entities
from .scoring import Result

SCHEMA = """
CREATE TABLE IF NOT EXISTS resumes (
    id INTEGER PRIMARY KEY,
    sha256 TEXT NOT NULL UNIQUE,
    filename TEXT NOT NULL,
    text TEXT NOT NULL,
    name TEXT NOT NULL,
    email TEXT NOT NULL,
    phone TEXT NOT NULL,
    organisations TEXT NOT NULL,
    degrees TEXT NOT NULL,
    years REAL NOT NULL,
    uploaded_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY,
    title TEXT NOT NULL,
    text TEXT NOT NULL,
    skills TEXT NOT NULL,
    min_years REAL NOT NULL,
    degree TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS results (
    job_id INTEGER NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    resume_id INTEGER NOT NULL REFERENCES resumes(id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    score REAL NOT NULL,
    detail TEXT NOT NULL,
    PRIMARY KEY (job_id, resume_id)
);
"""


class Database:
    def __init__(self, path: str | Path):
        self.path = str(path)
        with self._connect() as connection:
            connection.executescript(SCHEMA)
            if "degree" not in {row["name"] for row in connection.execute("PRAGMA table_info(jobs)")}:
                connection.execute("ALTER TABLE jobs ADD COLUMN degree TEXT NOT NULL DEFAULT '{}'")

    @contextmanager
    def _connect(self):
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def add_resume(self, data: bytes, filename: str, name: str = "", email: str = "") -> tuple[dict, bool]:
        """Store a resume. Returns it and whether it was new (same file twice is not)."""
        digest = hashlib.sha256(data).hexdigest()
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM resumes WHERE sha256 = ?", (digest,)).fetchone()
        if row:
            return self._resume(row), False

        text = extract_text(data, filename)
        found = extract_entities(text, filename)
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO resumes (sha256, filename, text, name, email, phone, organisations, degrees, years)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (digest, filename, text, name.strip() or found.name, email.strip() or found.email, found.phone,
                 json.dumps(found.organisations), json.dumps(found.degrees), found.years),
            )
            row = connection.execute("SELECT * FROM resumes WHERE sha256 = ?", (digest,)).fetchone()
        return self._resume(row), True

    def resumes(self) -> list[dict]:
        with self._connect() as connection:
            return [self._resume(row) for row in connection.execute("SELECT * FROM resumes ORDER BY id")]

    def save_ranking(self, requirement: Requirement, results: list[Result]) -> int:
        skills = json.dumps([asdict(skill) for skill in requirement.skills])
        with self._connect() as connection:
            job_id = connection.execute(
                "INSERT INTO jobs (title, text, skills, min_years, degree) VALUES (?, ?, ?, ?, ?)",
                (requirement.title, requirement.text, skills, requirement.min_years,
                 json.dumps({"level": requirement.min_degree, "fields": requirement.fields})),
            ).lastrowid
            connection.executemany(
                "INSERT INTO results (job_id, resume_id, position, score, detail) VALUES (?, ?, ?, ?, ?)",
                [(job_id, r.resume_id, i, r.score, json.dumps(asdict(r))) for i, r in enumerate(results, start=1)],
            )
        return job_id

    def ranking(self, job_id: int) -> list[Result]:
        with self._connect() as connection:
            rows = connection.execute("SELECT detail FROM results WHERE job_id = ? ORDER BY position", (job_id,))
            return [Result(**json.loads(row["detail"])) for row in rows]

    @staticmethod
    def _resume(row: sqlite3.Row) -> dict:
        resume = dict(row)
        resume["organisations"] = json.loads(resume["organisations"])
        resume["degrees"] = json.loads(resume["degrees"])
        return resume
