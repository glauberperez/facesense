"""SQLite storage for registered people, their face embeddings and sighting events.

Biometric data stays on this machine. Deleting a person removes their embeddings,
thumbnails and events (ON DELETE CASCADE).
"""

from __future__ import annotations

import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from . import cpf as cpf_utils

SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS people (
    id         INTEGER PRIMARY KEY,
    name       TEXT NOT NULL,
    cpf        TEXT UNIQUE,
    notes      TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS faces (
    id         INTEGER PRIMARY KEY,
    person_id  INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
    embedding  BLOB NOT NULL,
    thumbnail  BLOB,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
    id        INTEGER PRIMARY KEY,
    ts        TEXT NOT NULL,
    person_id INTEGER REFERENCES people(id) ON DELETE CASCADE,
    emotion   TEXT,
    age       INTEGER,
    gender    TEXT,
    similarity REAL
);
CREATE INDEX IF NOT EXISTS faces_person ON faces(person_id);
CREATE INDEX IF NOT EXISTS events_ts ON events(ts);
"""


@dataclass
class Person:
    id: int
    name: str
    cpf: str | None
    notes: str
    created_at: str
    samples: int = 0

    def public(self, reveal_cpf: bool = False) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "cpf": cpf_utils.format_cpf(self.cpf) if (reveal_cpf and self.cpf) else None,
            "cpf_masked": cpf_utils.mask(self.cpf),
            "notes": self.notes,
            "created_at": self.created_at,
            "samples": self.samples,
        }


@dataclass
class Match:
    person: Person
    similarity: float


class Store:
    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(db_path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        with self._lock:
            self._db.executescript(SCHEMA)
        # In-memory gallery for fast matching: one row per stored embedding.
        self._gallery = np.zeros((0, 512), dtype=np.float32)
        self._gallery_ids = np.zeros((0,), dtype=np.int64)
        self._people: dict[int, Person] = {}
        self.version = 0  # bumped on every change to people/faces
        self._reload()

    # ---- people -------------------------------------------------------------

    def validate_person(self, name: str, cpf: str | None) -> tuple[str, str | None]:
        """Check fields before any capture work. Returns (clean name, CPF digits or None)."""
        name = (name or "").strip()
        if not name:
            raise ValueError("Nome é obrigatório")
        digits = cpf_utils.normalize(cpf or "") or None
        if digits and not cpf_utils.is_valid(digits):
            raise ValueError("CPF inválido")
        if digits and any(p.cpf == digits for p in self._people.values()):
            raise ValueError("Já existe uma pessoa com esse CPF")
        return name, digits

    def add_person(self, name: str, cpf: str | None = None, notes: str = "") -> Person:
        name, digits = self.validate_person(name, cpf)
        with self._lock:
            try:
                cur = self._db.execute(
                    "INSERT INTO people (name, cpf, notes, created_at) VALUES (?, ?, ?, ?)",
                    (name, digits, notes.strip(), _now()),
                )
            except sqlite3.IntegrityError:
                raise ValueError("Já existe uma pessoa com esse CPF") from None
            self._db.commit()
            self._reload()
            return self._people[cur.lastrowid]

    def delete_person(self, person_id: int) -> bool:
        with self._lock:
            cur = self._db.execute("DELETE FROM people WHERE id = ?", (person_id,))
            self._db.commit()
            self._reload()
            return cur.rowcount > 0

    def get_person(self, person_id: int) -> Person | None:
        return self._people.get(person_id)

    def list_people(self) -> list[Person]:
        return sorted(self._people.values(), key=lambda p: p.name.lower())

    # ---- faces --------------------------------------------------------------

    def add_faces(self, person_id: int, samples: list[tuple[np.ndarray, bytes | None]]) -> int:
        if person_id not in self._people:
            raise KeyError(person_id)
        with self._lock:
            self._db.executemany(
                "INSERT INTO faces (person_id, embedding, thumbnail, created_at) VALUES (?, ?, ?, ?)",
                [(person_id, emb.astype(np.float32).tobytes(), thumb, _now()) for emb, thumb in samples],
            )
            self._db.commit()
            self._reload()
        return len(samples)

    def thumbnail(self, person_id: int) -> bytes | None:
        with self._lock:
            row = self._db.execute(
                "SELECT thumbnail FROM faces WHERE person_id = ? AND thumbnail IS NOT NULL "
                "ORDER BY id LIMIT 1",
                (person_id,),
            ).fetchone()
        return row["thumbnail"] if row else None

    def match(self, embedding: np.ndarray, threshold: float) -> tuple[Match | None, float]:
        """Best registered person for an embedding. Returns (match or None, best similarity)."""
        gallery, ids = self._gallery, self._gallery_ids  # snapshot, safe across reloads
        if len(ids) == 0:
            return None, 0.0
        sims = gallery @ embedding
        best = int(np.argmax(sims))
        sim = float(sims[best])
        person = self._people.get(int(ids[best]))
        if person is None or sim < threshold:
            return None, sim
        return Match(person, sim), sim

    def similarity_to(self, person_id: int, embedding: np.ndarray) -> float:
        """Best similarity between an embedding and one person's stored samples."""
        gallery, ids = self._gallery, self._gallery_ids
        mask = ids == person_id
        return float((gallery[mask] @ embedding).max()) if mask.any() else 0.0

    # ---- events -------------------------------------------------------------

    def log_event(
        self,
        person_id: int | None,
        emotion: str | None,
        age: int | None,
        gender: str | None,
        similarity: float | None,
    ) -> None:
        with self._lock:
            self._db.execute(
                "INSERT INTO events (ts, person_id, emotion, age, gender, similarity) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (_now(), person_id, emotion, age, gender, similarity),
            )
            self._db.commit()

    def recent_events(self, limit: int = 50) -> list[dict]:
        with self._lock:
            rows = self._db.execute(
                "SELECT e.*, p.name, p.cpf FROM events e LEFT JOIN people p ON p.id = e.person_id "
                "ORDER BY e.id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {
                "id": r["id"],
                "ts": r["ts"],
                "person_id": r["person_id"],
                "name": r["name"],
                "cpf_masked": cpf_utils.mask(r["cpf"]),
                "emotion": r["emotion"],
                "age": r["age"],
                "gender": r["gender"],
                "similarity": r["similarity"],
            }
            for r in rows
        ]

    # ---- internals ----------------------------------------------------------

    def _reload(self) -> None:
        with self._lock:
            people = {
                r["id"]: Person(r["id"], r["name"], r["cpf"], r["notes"], r["created_at"])
                for r in self._db.execute("SELECT * FROM people")
            }
            rows = self._db.execute("SELECT person_id, embedding FROM faces").fetchall()
            for r in rows:
                people[r["person_id"]].samples += 1
            if rows:
                gallery = np.stack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
                ids = np.array([r["person_id"] for r in rows], dtype=np.int64)
            else:
                gallery = np.zeros((0, 512), dtype=np.float32)
                ids = np.zeros((0,), dtype=np.int64)
            self._people, self._gallery, self._gallery_ids = people, gallery, ids
            self.version += 1


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")
