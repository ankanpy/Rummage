"""Background indexing (reference app: `Indexer`). One worker thread takes queued files one at a time:

    read the file -> cut it into pieces -> embed each batch -> store it -> (every few batches) refresh the RAM matrix

Searching keeps working meanwhile: a file's pieces become searchable as soon as the matrix is refreshed, and the UI
polls `progress` to show how far each file has got.
"""
import json
import logging
import queue
import threading
from pathlib import Path

import extractors as ex
from chunking import chunk_text, excerpt
from embedder import FRAME_BUDGET, PAGE_BUDGET, PHOTO_BUDGET
from searcher import VectorIndex
from store import Store

log = logging.getLogger("indexer")
RELOAD_EVERY = 8  # batches


class Indexer:
    def __init__(self, store: Store, embedder, index: VectorIndex, chunk_size: int, chunk_overlap: int):
        self.store, self.embedder, self.index = store, embedder, index
        self.chunk_size, self.chunk_overlap = chunk_size, chunk_overlap
        self.queue: queue.Queue[int] = queue.Queue()
        self.progress: dict[int, dict] = {}   # file id -> {"done": n, "total": n, "step": str}
        self.current: int | None = None
        self.thread = threading.Thread(target=self._run, daemon=True, name="indexer")

    def start(self) -> None:
        # Anything left over from a previous run (queued, or cut off mid-way) is read again from its stored original.
        for f in self.store.files():
            if f["status"] in ("queued", "indexing"):
                self.store.clear_segments(f["id"])
                self.store.set_status(f["id"], "queued")
                self.queue.put(f["id"])
        self.thread.start()

    def enqueue(self, file_id: int) -> None:
        self.progress[file_id] = {"done": 0, "total": 0, "step": "queued"}
        self.queue.put(file_id)

    @property
    def pending(self) -> int:
        return self.queue.qsize() + (1 if self.current is not None else 0)

    # ---- worker --------------------------------------------------------------------------------------------------
    def _run(self) -> None:
        while True:
            file_id = self.queue.get()
            f = self.store.get_file(file_id)
            if not f:  # deleted while queued
                self.progress.pop(file_id, None)
                continue
            self.current = file_id
            try:
                self.store.set_status(file_id, "indexing")
                self.store.clear_segments(file_id)
                info = self._process(f)
                self.store.set_status(file_id, "ready", info=json.dumps(info))
            except Exception as e:  # one bad file must not stop the queue
                log.exception("indexing %s failed", f["name"])
                self.store.set_status(file_id, "error", error=str(e).replace(str(self.store.files_dir), "…")[:300])
            finally:
                self.index.reload()
                self.progress.pop(file_id, None)
                self.current = None

    def _alive(self, file_id: int) -> bool:
        return self.store.get_file(file_id) is not None

    def _step(self, file_id: int, step: str, total: int | None = None) -> None:
        p = self.progress.setdefault(file_id, {"done": 0, "total": 0, "step": step})
        p["step"] = step
        if total is not None:
            p["total"] = total

    def _tick(self, file_id: int, n: int, batches: int) -> None:
        self.progress[file_id]["done"] += n
        if batches % RELOAD_EVERY == 0:
            self.index.reload()  # what's embedded so far is searchable now

    def _process(self, f: dict) -> dict:
        path = self.store.path_of(f["id"], f["ext"])
        if not path.exists():
            raise ValueError("the uploaded file is missing from disk")
        # The file's name is searchable by keyword: a segment of its own, with no vector (the reference app's "name" segment).
        label = Path(f["name"]).with_suffix("").as_posix().replace("/", " ").replace("_", " ")
        self.store.add_segment(f["id"], "name", "none", None, None, f["name"], "", None, fts_name=label)
        return getattr(self, f"_index_{f['kind']}")(f, path)

    # ---- one method per kind -------------------------------------------------------------------------------------
    def _index_text(self, f, path: Path) -> dict:
        chunks = chunk_text(path.read_text("utf-8", errors="replace"), self.chunk_size, self.chunk_overlap)
        if not chunks:
            raise ValueError("the file has no text")
        self._step(f["id"], "embedding text", len(chunks))
        title = Path(f["name"]).stem.replace("_", " ")
        for b, i in enumerate(range(0, len(chunks), 8), 1):
            batch = chunks[i:i + 8]
            vecs = self.embedder.embed_documents(title, batch)
            for j, (text, vec) in enumerate(zip(batch, vecs)):
                self.store.add_segment(f["id"], "chunk", "text", i + j + 1, None, excerpt(text), text, vec, "", text)
            self._tick(f["id"], len(batch), b)
        return {"chunks": len(chunks)}

    def _index_pdf(self, f, path: Path) -> dict:
        with ex.open_pdf(path) as pages:
            if not pages:
                raise ValueError("the PDF has no pages")
            self._step(f["id"], "embedding pages", len(pages))
            title = Path(f["name"]).stem.replace("_", " ")
            scanned = 0
            for b, i in enumerate(range(0, len(pages), 4), 1):
                batch = pages[i:i + 4]
                texts = [(n, t) for n, t, _ in batch if len(t) >= ex.MIN_PAGE_TEXT]
                if texts:
                    vecs = self.embedder.embed_documents(title, [t[:4000] for _, t in texts])
                    for (n, t), vec in zip(texts, vecs):
                        self.store.add_segment(f["id"], "page", "text", n, None, excerpt(t), t, vec, "", t)
                pics = [(n, render()) for n, t, render in batch if len(t) < ex.MIN_PAGE_TEXT]
                if pics:  # a scan, a slide, a page of figures: embed what it looks like
                    vecs = self.embedder.embed_images([im for _, im in pics], PAGE_BUDGET)
                    for (n, im), vec in zip(pics, vecs):
                        sid = self.store.add_segment(f["id"], "page_image", "image", n, None,
                                                     f"Page {n} (as an image)", "", vec)
                        ex.save_thumb(im, self.store.thumbs_dir / f"{sid}.jpg")
                        scanned += 1
                self._tick(f["id"], len(batch), b)
            return {"pages": len(pages), "scanned_pages": scanned}

    def _index_image(self, f, path: Path) -> dict:
        self._step(f["id"], "embedding image", 1)
        im = ex.load_image(path)
        vec = self.embedder.embed_images([im], PHOTO_BUDGET)[0]
        self.store.add_segment(f["id"], "image", "image", None, None, "", "", vec)
        self._tick(f["id"], 1, 1)
        return {"width": im.width, "height": im.height}

    def _audio_segments(self, f, samples, kind: str = "audio") -> int:
        windows = ex.audio_windows(samples)
        self._step(f["id"], "embedding audio")
        self.progress[f["id"]]["total"] += len(windows)
        for b, i in enumerate(range(0, len(windows), 2), 1):
            batch = windows[i:i + 2]
            vecs = self.embedder.embed_audio([w[2] for w in batch])
            for (start, end, _), vec in zip(batch, vecs):
                self.store.add_segment(f["id"], kind, "audio", start, end, f"{ex.clock(start)}–{ex.clock(end)}", "", vec)
            self._tick(f["id"], len(batch), b)
        return len(windows)

    def _index_audio(self, f, path: Path) -> dict:
        self._step(f["id"], "decoding audio", 0)
        samples = ex.decode_audio(path)
        if samples is None:
            raise ValueError("no audio could be decoded from this file")
        n = self._audio_segments(f, samples)
        return {"duration": round(len(samples) / ex.AUDIO_RATE, 1), "windows": n}

    def _index_video(self, f, path: Path) -> dict:
        self._step(f["id"], "extracting frames", 0)
        with ex.temp_workdir() as tmp:
            frames = ex.video_frames(path, Path(tmp))
            if not frames:
                raise ValueError("no frames could be read from this video")
            self._step(f["id"], "embedding frames", len(frames))
            for b, i in enumerate(range(0, len(frames), 4), 1):
                batch = frames[i:i + 4]
                vecs = self.embedder.embed_images([im for _, im in batch], FRAME_BUDGET)
                for (t, im), vec in zip(batch, vecs):
                    sid = self.store.add_segment(f["id"], "frame", "image", t, None, f"Frame at {ex.clock(t)}", "", vec)
                    ex.save_thumb(im, self.store.thumbs_dir / f"{sid}.jpg")
                self._tick(f["id"], len(batch), b)
        self._step(f["id"], "decoding soundtrack")
        samples = ex.decode_audio(path)  # None: a silent video
        windows = self._audio_segments(f, samples) if samples is not None else 0
        return {"frames": len(frames), "audio_windows": windows,
                "duration": round(len(samples) / ex.AUDIO_RATE, 1) if samples is not None else None}
