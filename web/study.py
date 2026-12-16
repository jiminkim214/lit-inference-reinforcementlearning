"""Local study records. Keep study codes separate from the course credit roster."""
import json
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path

QUESTIONS = {
    "asks": "My teammates made reasonable requests.",
    "memory": "My teammates seemed to remember earlier requests.",
    "claims": "My teammates claimed sets at appropriate times.",
    "cooperation": "My teammates helped our team make progress.",
    "trust": "I trusted my teammates’ decisions.",
    "enjoyment": "I enjoyed playing with these teammates.",
}
EXPERIENCE = ("First time", "Played a few times", "Regular player")
CONDITIONS = ("greedy", "ismcts-guided")
DEFAULT_DB = Path(__file__).resolve().parent / "data" / "litbot.sqlite3"


@contextmanager
def database(path):
    Path(path).parent.mkdir(exist_ok=True, parents=True)
    with closing(sqlite3.connect(path, timeout=10)) as db, db:
        db.execute(
            """CREATE TABLE IF NOT EXISTS sessions (
            token TEXT PRIMARY KEY, revision INTEGER NOT NULL, body TEXT NOT NULL)"""
        )
        db.execute(
            """CREATE TABLE IF NOT EXISTS assignments (
            id INTEGER PRIMARY KEY AUTOINCREMENT, token TEXT UNIQUE NOT NULL)"""
        )
        yield db


def assign(db, token):
    number = (
        db.execute("INSERT INTO assignments(token) VALUES (?)", (token,)).lastrowid - 1
    )
    # Adjacent participants get the same two deals, with policies reversed.
    return [
        (CONDITIONS[(number + i) % 2], 100000 + (number // 2) * 2 + i) for i in range(2)
    ]


def load(db, token):
    row = db.execute(
        "SELECT revision,body FROM sessions WHERE token=?", (token,)
    ).fetchone()
    if row is None:
        return None
    return row[0], json.loads(row[1])


def save(db, token, revision, data):
    updated = db.execute(
        "UPDATE sessions SET revision=revision+1,body=? WHERE token=? AND revision=?",
        (json.dumps(data), token, revision),
    )
    return updated.rowcount == 1


def read_studies(path):
    if not Path(path).is_file():
        raise FileNotFoundError(path)
    with closing(
        sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        for (body,) in db.execute("SELECT body FROM sessions"):
            record = json.loads(body)
            if record["mode"] == "study":
                yield record
