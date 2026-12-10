"""Persistent storage of human judgements (SQLite, standard library).

Tables
    presentations  every pair SHOWN to a participant, with the left/right order that was used
    judgments      the answer to a presentation: left | right | equal | unsure

A judgement always refers to a presentation issued by the server, so the order of the videos is known
even if the participant reloads the page. Participants are anonymous random ids made by the browser.
`synthetic` marks rows created only to test the pipeline; they never count as human feedback.
"""

from __future__ import annotations

import csv
import io
import json
import random
import sqlite3
import time
from contextlib import closing
from pathlib import Path

CHOICES = ("left", "right", "equal", "unsure")
PROFILES = ("independent", "companion")

SCHEMA = """
CREATE TABLE IF NOT EXISTS presentations (
    id INTEGER PRIMARY KEY AUTOINCREMENT, set_name TEXT NOT NULL, participant TEXT NOT NULL, profile TEXT NOT NULL,
    pair_id TEXT NOT NULL, left_trajectory TEXT NOT NULL, right_trajectory TEXT NOT NULL, issued_at REAL NOT NULL,
    synthetic INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS judgments (
    id INTEGER PRIMARY KEY AUTOINCREMENT, presentation_id INTEGER NOT NULL UNIQUE REFERENCES presentations(id),
    choice TEXT NOT NULL CHECK (choice IN ('left','right','equal','unsure')),
    preferred_trajectory TEXT, response_ms INTEGER, watched_fully INTEGER NOT NULL, answered_at REAL NOT NULL);
CREATE INDEX IF NOT EXISTS idx_pres_participant ON presentations(participant, profile);
"""


class Store:
    def __init__(self, path: Path = Path("data/rlhf/judgments.sqlite")):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db:
            db.executescript(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        return db

    # -- serving pairs ----------------------------------------------------- #
    def next_presentation(self, set_name: str, participant: str, profile: str, pairs: list[dict],
                          synthetic: bool = False) -> dict | None:
        """Pick an unanswered pair for this participant+profile (least answered first), random A/B order."""
        if profile not in PROFILES:
            raise ValueError(f"profile must be one of {PROFILES}")
        with closing(self._connect()) as db:
            done = {r["pair_id"] for r in db.execute(
                "SELECT p.pair_id FROM presentations p JOIN judgments j ON j.presentation_id = p.id "
                "WHERE p.participant=? AND p.profile=? AND p.set_name=?", (participant, profile, set_name))}
            counts = {r["pair_id"]: r["n"] for r in db.execute(
                "SELECT p.pair_id, COUNT(*) n FROM presentations p JOIN judgments j ON j.presentation_id = p.id "
                "WHERE p.profile=? AND p.set_name=? GROUP BY p.pair_id", (profile, set_name))}
            pending = db.execute(
                "SELECT id, pair_id, left_trajectory, right_trajectory FROM presentations WHERE participant=? AND profile=? "
                "AND set_name=? AND id NOT IN (SELECT presentation_id FROM judgments) ORDER BY id DESC LIMIT 1",
                (participant, profile, set_name)).fetchone()
            if pending:   # the participant reloaded the page: show the same pair in the same order
                return {"presentation_id": pending["id"], "pair_id": pending["pair_id"],
                        "left": pending["left_trajectory"], "right": pending["right_trajectory"],
                        "answered": len(done), "total": len(pairs)}
            available = [p for p in pairs if p["pair_id"] not in done]
            if not available:
                return None
            fewest = min(counts.get(p["pair_id"], 0) for p in available)
            pair = random.choice([p for p in available if counts.get(p["pair_id"], 0) == fewest])
            left, right = (pair["trajectory_a"], pair["trajectory_b"])
            if random.random() < 0.5:
                left, right = right, left
            cursor = db.execute(
                "INSERT INTO presentations (set_name, participant, profile, pair_id, left_trajectory, right_trajectory, "
                "issued_at, synthetic) VALUES (?,?,?,?,?,?,?,?)",
                (set_name, participant, profile, pair["pair_id"], left, right, time.time(), int(synthetic)))
            db.commit()
            return {"presentation_id": cursor.lastrowid, "pair_id": pair["pair_id"], "left": left, "right": right,
                    "answered": len(done), "total": len(pairs)}

    def answer(self, presentation_id: int, participant: str, choice: str, response_ms: int | None,
               watched_fully: bool) -> None:
        if choice not in CHOICES:
            raise ValueError(f"choice must be one of {CHOICES}")
        with closing(self._connect()) as db:
            row = db.execute("SELECT * FROM presentations WHERE id=? AND participant=?",
                             (presentation_id, participant)).fetchone()
            if row is None:
                raise ValueError("unknown presentation")
            preferred = {"left": row["left_trajectory"], "right": row["right_trajectory"]}.get(choice)
            db.execute("INSERT OR IGNORE INTO judgments (presentation_id, choice, preferred_trajectory, response_ms, "
                       "watched_fully, answered_at) VALUES (?,?,?,?,?,?)",
                       (presentation_id, choice, preferred, response_ms, int(watched_fully), time.time()))
            db.commit()

    # -- reading ------------------------------------------------------------ #
    def judgments(self, include_synthetic: bool = False) -> list[dict]:
        sql = ("SELECT j.id judgment_id, p.id presentation_id, p.set_name, p.participant, p.profile, p.pair_id, "
               "p.left_trajectory, p.right_trajectory, j.choice, j.preferred_trajectory, j.response_ms, "
               "j.watched_fully, j.answered_at, p.synthetic FROM judgments j JOIN presentations p "
               "ON p.id = j.presentation_id")
        if not include_synthetic:
            sql += " WHERE p.synthetic = 0"
        with closing(self._connect()) as db:
            return [dict(r) for r in db.execute(sql + " ORDER BY j.answered_at")]

    def to_csv(self, include_synthetic: bool = False) -> str:
        rows = self.judgments(include_synthetic)
        out = io.StringIO()
        if rows:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        return out.getvalue()
