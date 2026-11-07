"""Atomic local files and serialized SQLite transactions."""
import os
import sqlite3
import tempfile
import fcntl
from contextlib import contextmanager
from pathlib import Path


def atomic_write(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    name = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
            name = Path(f.name)
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, path)
    finally:
        if name:
            name.unlink(missing_ok=True)


@contextmanager
def database(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=30)
    db.row_factory = sqlite3.Row
    try:
        # The first WAL transition ignores SQLite's busy timeout on some builds.
        # Serialize initialization across threads/processes before BEGIN IMMEDIATE.
        with path.with_suffix(path.suffix + ".init.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if db.execute("PRAGMA journal_mode").fetchone()[0] != "wal":
                db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA synchronous=FULL")
        db.execute("BEGIN IMMEDIATE")
        yield db
        db.commit()
    except BaseException:
        db.rollback()
        raise
    finally:
        db.close()
