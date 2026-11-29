"""The on-disk index (reference app: `IndexStore`).

SQLite holds files, segments (one vector each, as a float16 blob) and an FTS5 table for keyword search. It is the
source of truth; `VectorIndex` (searcher.py) loads the vectors from here into RAM at startup and after changes.
Original uploads live in DATA_DIR/files/<id><ext>; thumbnails of video frames and scanned pages in DATA_DIR/thumbs.

A file moves queued -> indexing -> ready (or error). Its segments are written as they are embedded, in batches.
"""
import sqlite3
import threading
import time
from pathlib import Path

import numpy as np

from embedder import DIMENSION

SCHEMA = """
CREATE TABLE IF NOT EXISTS files(
  id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL, kind TEXT NOT NULL, ext TEXT NOT NULL, size INTEGER,
  added REAL, status TEXT NOT NULL, error TEXT, segments INTEGER DEFAULT 0, info TEXT,
  sample INTEGER NOT NULL DEFAULT 0);   -- 1: a bundled demo file (backend/samples); protected from deletion
CREATE TABLE IF NOT EXISTS segments(
  id INTEGER PRIMARY KEY, file INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
  kind TEXT NOT NULL,        -- name | chunk | page | page_image | image | frame | audio
  modality TEXT NOT NULL,    -- text | image | audio | none  (what produced the vector)
  loc REAL, loc_end REAL,    -- page number, or seconds into audio/video, or chunk number
  excerpt TEXT, text TEXT, vec BLOB);
CREATE INDEX IF NOT EXISTS segments_file ON segments(file);
CREATE VIRTUAL TABLE IF NOT EXISTS fts USING fts5(name, body, tokenize='porter unicode61');
"""


class Store:
    def __init__(self, data_dir: Path):
        self.files_dir = data_dir / "files"
        self.thumbs_dir = data_dir / "thumbs"
        self.files_dir.mkdir(parents=True, exist_ok=True)
        self.thumbs_dir.mkdir(parents=True, exist_ok=True)
        self.path = str(data_dir / "index_v2.sqlite")
        self.db = sqlite3.connect(self.path, check_same_thread=False)  # the writer: always used under self.lock
        self.db.execute("PRAGMA journal_mode=WAL")  # readers don't block the indexing thread, or the other way round
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript(SCHEMA)
        cols = {r[1] for r in self.db.execute("PRAGMA table_info(files)")}
        if "sample" not in cols:  # an index made before samples were protected
            with self.db:
                self.db.execute("ALTER TABLE files ADD COLUMN sample INTEGER NOT NULL DEFAULT 0")
        self.lock = threading.RLock()
        self._local = threading.local()

    def read(self) -> sqlite3.Connection:
        """A read-only-by-convention connection for the calling thread (searches, reloads)."""
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = self._local.conn = sqlite3.connect(self.path)
        return conn

    # ---- files -------------------------------------------------------------------------------------------------
    def create_file(self, name: str, kind: str, ext: str, size: int, sample: bool = False) -> int:
        """Register an upload as `queued`. A file with the same name is replaced (never a sample: see `is_sample_name`)."""
        with self.lock, self.db:
            self._remove_by_name(name)
            cur = self.db.execute(
                "INSERT INTO files(name,kind,ext,size,added,status,sample) VALUES(?,?,?,?,?,'queued',?)",
                (name, kind, ext, size, time.time(), int(sample)))
            return cur.lastrowid

    def is_sample_name(self, name: str) -> bool:
        return self.read().execute("SELECT 1 FROM files WHERE name=? AND sample=1", (name,)).fetchone() is not None

    def mark_sample(self, name: str) -> None:
        with self.lock, self.db:
            self.db.execute("UPDATE files SET sample=1 WHERE name=?", (name,))

    def path_of(self, file_id: int, ext: str) -> Path:
        return self.files_dir / f"{file_id}{ext}"

    def get_file(self, file_id: int) -> dict | None:
        row = self.read().execute(
            "SELECT id,name,kind,ext,size,added,status,error,segments,info,sample FROM files WHERE id=?", (file_id,)).fetchone()
        return self._file_dict(row) if row else None

    def files(self) -> list[dict]:
        rows = self.read().execute(
            "SELECT id,name,kind,ext,size,added,status,error,segments,info,sample FROM files ORDER BY added, id").fetchall()
        return [self._file_dict(r) for r in rows]

    @staticmethod
    def _file_dict(r) -> dict:
        return dict(id=r[0], name=r[1], kind=r[2], ext=r[3], size=r[4], added=r[5], status=r[6], error=r[7],
                    segments=r[8], info=r[9], sample=bool(r[10]))

    def set_status(self, file_id: int, status: str, error: str | None = None, info: str | None = None) -> None:
        with self.lock, self.db:
            self.db.execute("UPDATE files SET status=?, error=?, info=COALESCE(?, info) WHERE id=?",
                            (status, error, info, file_id))

    def clear_segments(self, file_id: int) -> None:
        with self.lock, self.db:
            for (sid,) in self.db.execute("SELECT id FROM segments WHERE file=?", (file_id,)).fetchall():
                self.db.execute("DELETE FROM fts WHERE rowid=?", (sid,))
                (self.thumbs_dir / f"{sid}.jpg").unlink(missing_ok=True)
            self.db.execute("DELETE FROM segments WHERE file=?", (file_id,))
            self.db.execute("UPDATE files SET segments=0 WHERE id=?", (file_id,))

    def remove_file(self, file_id: int) -> None:
        f = self.get_file(file_id)
        if not f:
            return
        with self.lock, self.db:
            self.clear_segments(file_id)
            self.db.execute("DELETE FROM files WHERE id=?", (file_id,))
        self.path_of(file_id, f["ext"]).unlink(missing_ok=True)

    def _remove_by_name(self, name: str) -> None:
        row = self.db.execute("SELECT id FROM files WHERE name=?", (name,)).fetchone()
        if row:
            self.remove_file(row[0])

    # ---- segments ----------------------------------------------------------------------------------------------
    def add_segment(self, file_id: int, kind: str, modality: str, loc: float | None, loc_end: float | None,
                    excerpt: str, text: str, vec: np.ndarray | None, fts_name: str = "", fts_body: str = "") -> int:
        """Store one searchable piece. Vectors go in as float16: half the memory, same ranking."""
        blob = None
        if vec is not None:
            assert vec.shape == (DIMENSION,)
            blob = vec.astype(np.float16).tobytes()
        with self.lock, self.db:
            sid = self.db.execute(
                "INSERT INTO segments(file,kind,modality,loc,loc_end,excerpt,text,vec) VALUES(?,?,?,?,?,?,?,?)",
                (file_id, kind, modality, loc, loc_end, excerpt, text, blob)).lastrowid
            if fts_name or fts_body:
                self.db.execute("INSERT INTO fts(rowid,name,body) VALUES(?,?,?)", (sid, fts_name, fts_body))
            self.db.execute("UPDATE files SET segments = segments + 1 WHERE id=?", (file_id,))
            return sid
