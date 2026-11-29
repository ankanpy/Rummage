"""FastAPI app: upload files of any kind, index them in the background, search them by words, meaning, or another file.

Everything a search needs lives in RAM (see searcher.py); SQLite is only where the vectors are kept between runs.
"""
import mimetypes
import os
import shutil
import tempfile
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import extractors as ex
from embedder import DIMENSION, FRAME_BUDGET, PAGE_BUDGET, PHOTO_BUDGET, load_embedder
from indexer import Indexer
from searcher import VectorIndex
from store import Store

DATA_DIR = Path(os.environ.get("DATA_DIR", "./data"))
SAMPLES_DIR = Path(__file__).parent / "samples"
CHUNK_SIZE = int(os.environ.get("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.environ.get("CHUNK_OVERLAP", "100"))
MAX_UPLOAD = int(os.environ.get("MAX_UPLOAD_MB", "300")) * 1_000_000
MAX_ZIP_TOTAL = int(os.environ.get("MAX_ZIP_MB", "1000")) * 1_000_000   # uncompressed, all members together
MAX_ZIP_FILES = int(os.environ.get("MAX_ZIP_FILES", "500"))
MAX_QUERY_FILE = 50_000_000

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    state["embedder"] = load_embedder()            # slow the first time: downloads the model
    state["store"] = Store(DATA_DIR)
    state["index"] = VectorIndex(state["store"])   # SQLite -> RAM
    state["indexer"] = Indexer(state["store"], state["embedder"], state["index"], CHUNK_SIZE, CHUNK_OVERLAP)
    state["indexer"].start()                       # picks up anything an earlier run didn't finish
    sync_samples()                                 # the demo files in backend/samples are always in the library
    yield


app = FastAPI(title="Rummage", lifespan=lifespan)


# ---- helpers ------------------------------------------------------------------------------------------------------
def clean_name(raw: str, keep_folders: bool) -> str | None:
    """A display name from an uploaded name. Never used as a path on disk (files are stored as <id><ext>)."""
    parts = [p for p in raw.replace("\\", "/").split("/") if p not in ("", ".", "..")]
    if not parts or any(p.startswith(".") or p == "__MACOSX" for p in parts):
        return None  # hidden files, macOS zip debris
    name = "/".join(parts) if keep_folders else parts[-1]
    return name[:200]


async def save_stream(upload: UploadFile, dest: Path, cap: int) -> int:
    size = 0
    try:
        with open(dest, "wb") as out:
            while chunk := await upload.read(1 << 20):
                size += len(chunk)
                if size > cap:
                    raise HTTPException(413, f"{upload.filename}: over the {cap // 1_000_000} MB limit")
                out.write(chunk)
    except BaseException:
        dest.unlink(missing_ok=True)
        raise
    return size


def mktemp(directory: Path | None, suffix: str) -> Path:
    fd, name = tempfile.mkstemp(dir=directory, suffix=suffix)
    os.close(fd)
    return Path(name)


def register(name: str, kind: str, ext: str, src: Path | None = None, size: int = 0) -> int:
    """Create the file's row and put its bytes in place; the caller then enqueues it."""
    store: Store = state["store"]
    file_id = store.create_file(name, kind, ext, size)
    if src is not None:
        shutil.move(str(src), store.path_of(file_id, ext))
    return file_id


def extract_zip(zip_path: Path, queued: list, skipped: list) -> None:
    """Add every supported file in a zip. The zip is untrusted: member names only become display names, sizes are
    counted as bytes are written (not trusted from the header), and the number and total size of members are capped."""
    store: Store = state["store"]
    total, count = 0, 0
    try:
        zf = zipfile.ZipFile(zip_path)
    except zipfile.BadZipFile:
        skipped.append({"name": zip_path.name, "reason": "not a valid zip file"})
        return
    with zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            name = clean_name(info.filename, keep_folders=True)
            kind = ex.kind_of(info.filename) if name else None
            if name and store.is_sample_name(name):
                skipped.append({"name": name, "reason": "a protected sample has this name; rename the file"})
                continue
            if not name or not kind:
                if name:
                    skipped.append({"name": name, "reason": "unsupported type"})
                continue
            if info.flag_bits & 0x1:
                skipped.append({"name": name, "reason": "encrypted"})
                continue
            if count >= MAX_ZIP_FILES:
                skipped.append({"name": name, "reason": f"zip has more than {MAX_ZIP_FILES} usable files"})
                continue
            ext = Path(info.filename).suffix.lower()
            tmp = mktemp(store.files_dir, ".part")
            written, ok = 0, True
            try:
                with zf.open(info) as src, open(tmp, "wb") as dst:
                    while chunk := src.read(1 << 20):
                        written += len(chunk)
                        total += len(chunk)
                        if written > MAX_UPLOAD or total > MAX_ZIP_TOTAL:
                            ok = False
                            break
                        dst.write(chunk)
            except Exception:
                ok = False
            if not ok:
                tmp.unlink(missing_ok=True)
                skipped.append({"name": name, "reason": "too large or unreadable"})
                if total > MAX_ZIP_TOTAL:
                    skipped.append({"name": zip_path.name, "reason": "zip's total size is over the limit; stopped"})
                    return
                continue
            file_id = register(name, kind, ext, tmp, written)
            state["indexer"].enqueue(file_id)
            queued.append({"id": file_id, "name": name, "kind": kind})
            count += 1


def sync_samples() -> list[dict]:
    """Make the library match backend/samples: index any sample that isn't there yet and flag it as a protected demo file;
    drop sample rows whose file was taken out of the folder. Safe to run again: indexed samples are left alone."""
    store: Store = state["store"]
    wanted: dict[str, Path] = {}
    if SAMPLES_DIR.is_dir():
        for p in sorted(SAMPLES_DIR.rglob("*")):
            rel = p.relative_to(SAMPLES_DIR).as_posix()
            if rel.lower() == "readme.md":
                continue  # the folder's own documentation, not a demo file
            if p.is_file() and not any(part.startswith(".") for part in rel.split("/")) and ex.kind_of(p.name):
                wanted[rel] = p
    for f in store.files():
        if f["sample"] and f["name"] not in wanted:
            store.remove_file(f["id"])
    existing = {f["name"] for f in store.files()}
    queued = []
    for name, p in wanted.items():
        if name in existing:
            store.mark_sample(name)  # e.g. indexed by an earlier version that didn't know about samples
            continue
        ext = p.suffix.lower()
        file_id = store.create_file(name, ex.kind_of(p.name), ext, p.stat().st_size, sample=True)
        shutil.copyfile(p, store.path_of(file_id, ext))
        state["indexer"].enqueue(file_id)
        queued.append({"id": file_id, "name": name, "kind": ex.kind_of(p.name)})
    state["index"].reload()
    return queued


# ---- status -------------------------------------------------------------------------------------------------------
@app.get("/api/health")
def health():
    idx: VectorIndex = state["index"]
    return {
        "model": state["embedder"].name, "device": getattr(state["embedder"], "device", "cpu"), "dimension": DIMENSION, "vectors": int(idx.matrix.shape[0]),
        "by_modality": idx.modality_counts(), "matrix_dtype": str(idx.matrix.dtype),
        "matrix_bytes": idx.memory_bytes, "files": len(state["store"].files()), "pending": state["indexer"].pending,
        "ffmpeg": ex.ffmpeg_bin() is not None, "max_upload_mb": MAX_UPLOAD // 1_000_000,
        "chunk_size": CHUNK_SIZE, "chunk_overlap": CHUNK_OVERLAP,
        "extensions": sorted(ex.EXTENSIONS) + [".zip"],
    }


@app.get("/api/files")
def files():
    progress = state["indexer"].progress
    out = []
    for f in state["store"].files():
        f["progress"] = progress.get(f["id"])
        out.append(f)
    return out


# ---- indexing -----------------------------------------------------------------------------------------------------
@app.post("/api/index/samples")
def index_samples():
    """Re-check backend/samples (they are also indexed automatically at startup)."""
    return {"queued": sync_samples()}


@app.post("/api/upload")
async def upload(files: list[UploadFile] = File(...)):
    """Accepts any supported file, or a .zip of them. Returns at once: indexing happens in the background."""
    store: Store = state["store"]
    queued, skipped = [], []
    for f in files:
        raw_name = f.filename or ""
        ext = Path(raw_name).suffix.lower()
        if ext == ".zip":
            tmp = mktemp(store.files_dir, ".zip.part")
            await save_stream(f, tmp, MAX_ZIP_TOTAL)
            try:
                await run_in_threadpool(extract_zip, tmp, queued, skipped)
            finally:
                tmp.unlink(missing_ok=True)
            continue
        name, kind = clean_name(raw_name, keep_folders=True), ex.kind_of(raw_name)
        if not name or not kind:
            skipped.append({"name": raw_name or "(no name)", "reason": "unsupported type"})
            continue
        if store.is_sample_name(name):
            skipped.append({"name": name, "reason": "a protected sample has this name; rename the file"})
            continue
        tmp = mktemp(store.files_dir, ".part")
        size = await save_stream(f, tmp, MAX_UPLOAD)
        file_id = register(name, kind, ext, tmp, size)
        state["indexer"].enqueue(file_id)
        queued.append({"id": file_id, "name": name, "kind": kind})
    return {"queued": queued, "skipped": skipped}


@app.delete("/api/files")
def delete_all_files():
    """Remove every uploaded file: its vectors, thumbnails and stored original. The bundled samples stay."""
    store: Store = state["store"]
    ids = [f["id"] for f in store.files() if not f["sample"]]
    for file_id in ids:
        store.remove_file(file_id)
    state["index"].reload()
    return {"deleted": len(ids)}


@app.delete("/api/files/{file_id}")
def delete_file(file_id: int):
    f = state["store"].get_file(file_id)
    if not f:
        raise HTTPException(404, "no such file")
    if f["sample"]:
        raise HTTPException(403, "sample files are protected and can't be deleted")
    state["store"].remove_file(file_id)
    state["index"].reload()
    return {"deleted": file_id}


# ---- serving originals and thumbnails (for result previews) -------------------------------------------------------
# Browsers need the right Content-Type to play or show a file; guessing from the name is unreliable (odd extensions, a
# truncated display name), so decide from the stored extension.
MEDIA_TYPES = {
    ".txt": "text/plain; charset=utf-8", ".md": "text/plain; charset=utf-8", ".markdown": "text/plain; charset=utf-8",
    ".pdf": "application/pdf",
    ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp", ".gif": "image/gif",
    ".bmp": "image/bmp", ".tif": "image/tiff", ".tiff": "image/tiff",
    ".wav": "audio/wav", ".mp3": "audio/mpeg", ".m4a": "audio/mp4", ".flac": "audio/flac", ".ogg": "audio/ogg", ".aac": "audio/aac",
    ".mp4": "video/mp4", ".m4v": "video/mp4", ".mov": "video/quicktime", ".mkv": "video/x-matroska", ".webm": "video/webm",
    ".avi": "video/x-msvideo", ".ts": "video/mp2t",
}


@app.get("/api/files/{file_id}/raw")
def raw_file(file_id: int, download: bool = False):
    """The stored original, with Range support so audio and video can seek. `?download=1` saves instead of showing."""
    f = state["store"].get_file(file_id)
    path = state["store"].path_of(file_id, f["ext"]).resolve() if f else None
    if not f or not path.is_file():
        raise HTTPException(404, "no such file")
    media = MEDIA_TYPES.get(f["ext"]) or mimetypes.guess_type(f["name"])[0] or "application/octet-stream"
    return FileResponse(path, media_type=media, filename=Path(f["name"]).name,
                        content_disposition_type="attachment" if download else "inline",
                        headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "private, no-cache"})


@app.get("/api/segments/{segment_id}/thumb")
def thumb(segment_id: int):
    path = state["store"].thumbs_dir / f"{segment_id}.jpg"
    if not path.exists():
        raise HTTPException(404, "no thumbnail")
    return FileResponse(path, media_type="image/jpeg")


# ---- search -------------------------------------------------------------------------------------------------------
class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    limit: int = Field(8, ge=1, le=50)
    z_gate: float = Field(2.0, ge=0, le=6)
    mode: str = Field("hybrid", pattern="^(hybrid|meaning|keywords)$")
    kinds: list[str] | None = None


def _payload(result: dict, **extra) -> dict:
    return {"hits": [h.__dict__ for h in result["hits"]], "trace": result["trace"], **extra}


@app.post("/api/search")
def search(req: SearchRequest):
    vec = state["embedder"].embed_query(req.query) if req.mode != "keywords" else None
    kinds = set(req.kinds) if req.kinds else None
    return _payload(state["index"].search(req.query, vec, req.limit, req.z_gate, req.mode, kinds))


def _embed_query_file(path: Path, kind: str):
    """A file as the query: its vector goes against the same matrix as a text query's would."""
    emb = state["embedder"]
    if kind == "image":
        return emb.embed_images([ex.load_image(path)], PHOTO_BUDGET)[0]
    if kind == "audio":
        samples = ex.decode_audio(path)
        windows = ex.audio_windows(samples) if samples is not None else []
        if not windows:
            raise HTTPException(400, "no audio could be read from that file")
        return emb.embed_audio([windows[0][2]])[0]  # the first 30 seconds
    if kind == "video":
        with ex.temp_workdir() as tmp:
            frames = ex.video_frames(path, Path(tmp))
        if not frames:
            raise HTTPException(400, "no frames could be read from that video")
        return emb.embed_images([frames[len(frames) // 2][1]], FRAME_BUDGET)[0]  # the middle keyframe
    if kind == "pdf":
        with ex.open_pdf(path) as pages:
            if not pages:
                raise HTTPException(400, "that PDF has no pages")
            _, text, render = pages[0]
            return emb.embed_query(text[:500]) if len(text) >= ex.MIN_PAGE_TEXT else emb.embed_images([render()], PAGE_BUDGET)[0]
    return emb.embed_query(path.read_text("utf-8", errors="replace")[:500])


@app.post("/api/search/file")
async def search_by_file(file: UploadFile = File(...), limit: int = Form(8), z_gate: float = Form(2.0)):
    """Search with a picture, a sound, a video, a PDF or a text file instead of words."""
    kind = ex.kind_of(file.filename or "")
    if not kind:
        raise HTTPException(400, "unsupported file type")
    limit, z_gate = max(1, min(limit, 50)), max(0.0, min(z_gate, 6.0))
    tmp = mktemp(None, Path(file.filename).suffix.lower())
    try:
        await save_stream(file, tmp, MAX_QUERY_FILE)
        vec = await run_in_threadpool(_embed_query_file, tmp, kind)
    finally:
        tmp.unlink(missing_ok=True)
    result = await run_in_threadpool(state["index"].search, "", vec, limit, z_gate, "meaning", None)
    return _payload(result, query_file={"name": Path(file.filename).name, "kind": kind})
