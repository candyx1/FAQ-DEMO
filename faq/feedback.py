from contextlib import closing
from math import exp
from pathlib import Path
import sqlite3

from faq.config import LEARNING_RATE, MAX_BIAS


def ordered_pair(candidates):
    return tuple(sorted(candidates[:2], key=lambda item: item.id))


def adjusted_scores(candidates, margin):
    left, right = ordered_pair(candidates)
    return {left.id: left.score + margin / 2, right.id: right.score - margin / 2}


def update_margin(candidates, chosen_id, margin):
    left, right = ordered_pair(candidates)
    if chosen_id not in (left.id, right.id):
        raise ValueError("Feedback must select one of the two displayed candidates.")
    label = int(chosen_id == left.id)
    predicted = 1 / (1 + exp(-(left.score - right.score + margin)))
    revised = margin + 2 * LEARNING_RATE * (label - predicted)
    return max(-MAX_BIAS, min(MAX_BIAS, revised))


class FeedbackStore:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS preference (
                    first_id TEXT NOT NULL,
                    second_id TEXT NOT NULL,
                    margin REAL NOT NULL,
                    PRIMARY KEY (first_id, second_id)
                );
                CREATE TABLE IF NOT EXISTS feedback (
                    round_id TEXT PRIMARY KEY,
                    first_id TEXT NOT NULL,
                    second_id TEXT NOT NULL,
                    chosen_id TEXT NOT NULL,
                    previous_margin REAL NOT NULL,
                    updated_margin REAL NOT NULL
                );
            """)

    @staticmethod
    def _read_margin(connection, left_id, right_id):
        row = connection.execute(
            "SELECT margin FROM preference WHERE first_id = ? AND second_id = ?",
            (left_id, right_id),
        ).fetchone()
        return row[0] if row else 0.0

    def margin(self, candidates):
        left, right = ordered_pair(candidates)
        with closing(sqlite3.connect(self.path)) as connection:
            return self._read_margin(connection, left.id, right.id)

    def record_choice(self, round_id, candidates, chosen_id):
        left, right = ordered_pair(candidates)
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                "SELECT previous_margin, updated_margin FROM feedback WHERE round_id = ?",
                (round_id,),
            ).fetchone()
            if existing:
                return existing
            before = self._read_margin(connection, left.id, right.id)
            after = update_margin(candidates, chosen_id, before)
            connection.execute("INSERT INTO feedback VALUES (?, ?, ?, ?, ?, ?)",
                               (round_id, left.id, right.id, chosen_id, before, after))
            connection.execute("""
                INSERT INTO preference VALUES (?, ?, ?)
                ON CONFLICT(first_id, second_id) DO UPDATE SET margin = excluded.margin
            """, (left.id, right.id, after))
        return before, after
