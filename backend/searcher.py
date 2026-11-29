"""Hybrid search over an in-RAM vector matrix (reference app: `Searcher`).

No vector database. The whole index is one numpy array of shape (rows, 768), float16, held in RAM. Every row is one
piece of one file: a text chunk, a PDF page, an image, a video frame, a 30-second audio window. A search is:

  1. embed the query (text, or an image/audio file)   -> one 768-d unit vector
  2. scores = matrix @ query                          -> cosine similarity with EVERY row (brute force)
  3. z = (score - modality average) standardized      -> "how much does this row stand out for this query?"
  4. keep each file's best row; files with z >= gate count as meaning matches
  5. FTS5 keyword search finds exact words (codes, names) that vectors can't hold
  6. fuse: meaning_z + word_weight * coverage^1.5 (+1 if the query names the kind: "photo", "video"...)

Brute force is fine here: 100,000 x 768 float16 is ~150 MB and one matrix-vector product takes milliseconds.
"""
import re
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from embedder import DIMENSION
from store import Store

BLOCK_ROWS = 1024  # float16 -> float32 conversion happens one block at a time, so we never hold a second full copy
WORD_WEIGHT = 2.0
# the reference app floors sigma at 0.02 and gates at z=2.0, tuned for thousands of vectors. With a handful of demo chunks a
# nonsense query has a tiny spread, so its best row looks like an outlier; a larger floor keeps "nothing found" honest.
STD_FLOOR = 0.05
MODALITIES = ("text", "image", "audio")
STOPWORDS = {
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "with", "and", "or", "my", "me", "that", "this",
    "these", "those", "from", "about", "where", "what", "which", "who", "when", "is", "was", "are", "were", "be",
    "it", "its", "some", "any", "find", "show", "file", "files", "how", "do", "does",
    # words that name a kind of file describe what to look for, not what's in it
    "photo", "photos", "picture", "pictures", "image", "images", "screenshot", "screenshots", "video", "videos",
    "pdf", "pdfs", "document", "documents", "recording", "recordings", "audio", "clip",
}
# "…in a video", "photo of…": a soft boost for that kind of file, not a filter (reference app: kindHints)
KIND_WORDS = {
    "photo": "image", "photos": "image", "picture": "image", "pictures": "image", "image": "image",
    "images": "image", "screenshot": "image", "screenshots": "image",
    "pdf": "pdf", "pdfs": "pdf", "paper": "pdf", "document": "pdf", "documents": "pdf",
    "note": "text", "notes": "text",
    "video": "video", "videos": "video", "clip": "video", "movie": "video",
    "audio": "audio", "recording": "audio", "recordings": "audio", "song": "audio", "podcast": "audio",
    "voice": "audio", "sound": "audio",
}


def terms(text: str) -> list[str]:
    seen: set[str] = set()
    out = []
    for w in re.findall(r"[^\W_]+", text.lower()):
        if len(w) >= 2 and w not in STOPWORDS and w not in seen:
            seen.add(w)
            out.append(w)
    return out


def kind_hints(text: str) -> set[str]:
    return {KIND_WORDS[w] for w in re.findall(r"[^\W_]+", text.lower()) if w in KIND_WORDS}


@dataclass
class Hit:
    file_id: int
    file: str
    kind: str                # text | pdf | image | audio | video
    segment_id: int
    segment_kind: str        # chunk | page | page_image | image | frame | audio | name
    loc: float | None        # page number, chunk number, or seconds
    loc_end: float | None
    score: float
    cosine: float | None
    z: float | None
    keyword_rank: int | None
    coverage: float
    excerpt: str
    snippet: str | None
    text: str
    has_thumb: bool = field(default=False)


class VectorIndex:
    def __init__(self, store: Store):
        self.store = store
        self.lock = threading.RLock()
        self.matrix = np.zeros((0, DIMENSION), dtype=np.float16)
        self.row_segment: list[int] = []
        self.row_file: list[int] = []
        self.row_modality: list[str] = []
        self.file_info: dict[int, tuple[str, str]] = {}  # id -> (name, kind)
        self.reload()

    def reload(self) -> None:
        """Read every vector from SQLite into one contiguous float16 matrix. Called at startup and as indexing goes."""
        db = self.store.read()
        rows = db.execute(
            "SELECT s.id, s.file, s.modality, s.vec FROM segments s JOIN files f ON f.id = s.file "
            "WHERE s.vec IS NOT NULL ORDER BY s.id").fetchall()
        matrix = np.empty((len(rows), DIMENSION), dtype=np.float16)
        for i, r in enumerate(rows):
            matrix[i] = np.frombuffer(r[3], dtype=np.float16)
        info = {fid: (name, kind) for fid, name, kind in db.execute("SELECT id, name, kind FROM files")}
        with self.lock:  # swap atomically so a search never sees half an index
            self.matrix = matrix
            self.row_segment = [r[0] for r in rows]
            self.row_file = [r[1] for r in rows]
            self.row_modality = [r[2] for r in rows]
            self.file_info = info

    @property
    def memory_bytes(self) -> int:
        return int(self.matrix.nbytes)

    def modality_counts(self) -> dict[str, int]:
        out = {m: 0 for m in MODALITIES}
        for m in self.row_modality:
            out[m] = out.get(m, 0) + 1
        return out

    def score(self, query: np.ndarray) -> np.ndarray:
        """Cosine similarity with every row. Vectors are unit length, so cosine == dot product."""
        rows = self.matrix.shape[0]
        scores = np.empty(rows, dtype=np.float32)
        q = query.astype(np.float32)
        for start in range(0, rows, BLOCK_ROWS):
            block = self.matrix[start:start + BLOCK_ROWS].astype(np.float32)  # (<=1024, 768)
            scores[start:start + BLOCK_ROWS] = block @ q                      # (<=1024, 768) . (768,)
        return scores

    @staticmethod
    def meaning(scores: np.ndarray, modality: list[str]) -> tuple[np.ndarray, dict[str, float], float]:
        """Put a query's raw cosines on one scale: standard deviations above this query's own average.

        Raw cosine isn't comparable across queries (a vague query scores everything ~0.6, a specific one ~0.3), nor
        across modalities: for the same topic, text vectors score higher than image or audio vectors (the reference app measured
        0.75-0.86 vs 0.67-0.78). So each modality's average is subtracted first (a group of fewer than 20 rows uses
        the average of all), then the result is divided by the deviation of everything together. Within a modality
        that's the model's own order. The floor stops a flat distribution from blowing z up (reference app: 0.02; larger
        here, see STD_FLOOR).
        """
        mod = np.array(modality)
        overall = float(scores.mean())
        means: dict[str, float] = {}
        for m in MODALITIES:
            sel = mod == m
            means[m] = float(scores[sel].mean()) if sel.sum() >= 20 else overall
        centered = scores - np.array([means.get(m, overall) for m in modality], dtype=np.float32)
        mean = float(centered.mean())
        std = max(float(centered.std()), STD_FLOOR)
        return (centered - mean) / std, means, std

    def search(self, text: str, query_vec: np.ndarray | None, limit: int = 10, z_gate: float = 2.0,
               mode: str = "hybrid", kinds: set[str] | None = None) -> dict:
        t0 = time.perf_counter()
        use_meaning = mode in ("hybrid", "meaning") and query_vec is not None
        use_words = mode in ("hybrid", "keywords") and bool(text.strip())
        with self.lock:
            matrix_rows = self.matrix.shape[0]
            row_file, row_segment, row_modality, file_info = (
                self.row_file, self.row_segment, self.row_modality, self.file_info)
            allowed = lambda fid: fid in file_info and (not kinds or file_info[fid][1] in kinds)  # noqa: E731

            # --- meaning: brute-force dot product against the whole matrix ---------------------------------------
            best: dict[int, tuple[float, float, int]] = {}  # file -> (z, cosine, row)
            scores = np.empty(0, dtype=np.float32)
            zs = np.empty(0, dtype=np.float32)
            means: dict[str, float] = {}
            std = 0.0
            if use_meaning and matrix_rows:
                scores = self.score(query_vec)
                zs, means, std = self.meaning(scores, row_modality)
                z = zs
                for row in range(matrix_rows):
                    f = row_file[row]
                    if allowed(f) and z[row] > best.get(f, (-np.inf,))[0]:
                        best[f] = (float(z[row]), float(scores[row]), row)
            t_meaning = time.perf_counter()

            # --- words: FTS5, bm25-ranked, plus how many of the query's words each file contains -----------------
            db = self.store.read()
            words: list[tuple[int, int, str | None]] = []  # (file, segment, snippet)
            coverage: dict[int, float] = {}
            q_terms = terms(text) if use_words else []
            if q_terms:
                patterns = [f'"{t}"' for t in q_terms]
                seen: set[int] = set()
                for fid, sid, snip in db.execute(
                    "SELECT s.file, s.id, snippet(fts, 1, '«', '»', '…', 14) FROM fts "
                    "JOIN segments s ON s.id = fts.rowid WHERE fts MATCH ? ORDER BY bm25(fts, 3.0, 1.0) LIMIT 500",
                    (" OR ".join(patterns),),
                ):
                    if fid not in seen and allowed(fid):
                        seen.add(fid)
                        words.append((fid, sid, snip))
                for pattern in patterns:
                    for (fid,) in db.execute(
                        "SELECT DISTINCT s.file FROM fts JOIN segments s ON s.id = fts.rowid WHERE fts MATCH ?",
                        (pattern,),
                    ):
                        if allowed(fid):
                            coverage[fid] = coverage.get(fid, 0.0) + 1 / len(patterns)
            t_words = time.perf_counter()

            # --- fuse ---------------------------------------------------------------------------------------------
            hinted = kind_hints(text)
            candidates = {f for f, (z, _, _) in best.items() if z >= z_gate}
            candidates |= {f for f, share in coverage.items() if share >= 0.5}
            scored = {}
            for f in candidates:
                s = max(best.get(f, (0.0,))[0], 0.0) + WORD_WEIGHT * coverage.get(f, 0.0) ** 1.5
                if file_info[f][1] in hinted:
                    s += 1
                scored[f] = s
            word_rank = {fid: (i + 1, sid, snip) for i, (fid, sid, snip) in enumerate(words)}

            hits: list[Hit] = []
            for f, score in sorted(scored.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]:
                sem, kw = best.get(f), word_rank.get(f)
                # Point at the best meaning segment if it stands out, else at the segment the words matched.
                seg_id = row_segment[sem[2]] if sem and (sem[0] >= z_gate or kw is None) else kw[1]
                kind, loc, loc_end, excerpt, body = db.execute(
                    "SELECT kind, loc, loc_end, excerpt, text FROM segments WHERE id=?", (seg_id,)).fetchone()
                snippet = kw[2] if kw and kw[1] == seg_id and kw[2] and "«" in kw[2] else None
                name, fkind = file_info[f]
                hits.append(Hit(f, name, fkind, seg_id, kind, loc, loc_end, score,
                                sem[1] if sem else None, sem[0] if sem else None,
                                kw[0] if kw else None, coverage.get(f, 0.0), excerpt or "", snippet, body or "",
                                has_thumb=(self.store.thumbs_dir / f"{seg_id}.jpg").exists()))
        t1 = time.perf_counter()
        return {
            "hits": hits,
            "trace": {
                "rows_scanned": matrix_rows,
                "matrix_mb": round(self.matrix.nbytes / 1e6, 3),
                "modality_means": {m: round(v, 4) for m, v in means.items()},
                "std": std, "z_gate": z_gate, "terms": q_terms, "kind_hints": sorted(hinted),
                "meaning_ms": round((t_meaning - t0) * 1000, 2),
                "words_ms": round((t_words - t_meaning) * 1000, 2) if use_words else 0.0,
                "total_ms": round((t1 - t0) * 1000, 2),
                "zs": [round(float(v), 3) for v in zs[:5000]],
                "modalities": [m for m in row_modality[:5000]] if len(scores) else [],
            },
        }
