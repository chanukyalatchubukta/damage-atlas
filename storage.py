import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path

from engine import ROOT


class Database:
    def __init__(self):
        self.url = os.environ.get("DATABASE_URL")
        self.directory = Path(os.environ.get("ATLAS_DATA", ROOT / "data"))
        if not self.url:
            self.directory.mkdir(parents=True, exist_ok=True)
        identifier = "BIGSERIAL PRIMARY KEY" if self.url else "INTEGER PRIMARY KEY"
        binary = "BYTEA" if self.url else "BLOB"
        with self.session() as conn:
            if self.url:
                conn.execute("SELECT pg_advisory_xact_lock(874201)")
            else:
                conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(f"""CREATE TABLE IF NOT EXISTS assessments (
                id {identifier}, filename TEXT, incident TEXT, created TEXT,
                prediction TEXT, score DOUBLE PRECISION, scores TEXT, model TEXT,
                preview {binary}, status TEXT, reviewed_label TEXT, note TEXT)""")
            conn.execute(f"""CREATE TABLE IF NOT EXISTS revisions (
                id {identifier}, assessment BIGINT, changed TEXT, label TEXT, note TEXT)""")

            conn.execute(
                f"CREATE TABLE IF NOT EXISTS image_pairs (assessment BIGINT PRIMARY KEY REFERENCES assessments(id), preview {binary} NOT NULL)"
            )

            if self.url:
                conn.execute(
                    "ALTER TABLE assessments ADD COLUMN IF NOT EXISTS hazard TEXT DEFAULT 'Unknown'"
                )
            elif "hazard" not in {
                r["name"] for r in conn.execute("PRAGMA table_info(assessments)")
            }:
                conn.execute(
                    "ALTER TABLE assessments ADD COLUMN hazard TEXT DEFAULT 'Unknown'"
                )

            conn.execute(
                f"CREATE TABLE IF NOT EXISTS scene_regions (assessment BIGINT PRIMARY KEY REFERENCES assessments(id), preview {binary} NOT NULL, box TEXT NOT NULL)"
            )

    @contextmanager
    def session(self):
        if self.url:
            import psycopg
            from psycopg.rows import dict_row

            conn = psycopg.connect(self.url, row_factory=dict_row, connect_timeout=10)
        else:
            conn = sqlite3.connect(self.directory / "assessments.db", timeout=15)
            conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()

    def execute(self, conn, sql, params=()):
        return conn.execute(sql.replace("?", "%s") if self.url else sql, params)
