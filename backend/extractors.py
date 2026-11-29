"""Reads files into what can be embedded (reference app: `Extractors`, `MediaExtractors`).

  text   -> overlapping chunks                       (chunking.py)
  pdf    -> one segment per page: its text, or, if the page has no text layer (a scan), the page rendered as a picture
  image  -> one picture
  audio  -> 30 s windows, 25 s apart (the model ignores audio past ~30 s of one input)
  video  -> a keyframe every few seconds (as pictures) + the soundtrack's audio windows

Decoding audio/video needs ffmpeg on PATH (the Docker image has it).
"""
import os
import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from embedder import AUDIO_RATE

EXTENSIONS: dict[str, str] = {}
for kind, exts in {
    "text": [".txt", ".md", ".markdown"],
    "pdf": [".pdf"],
    "image": [".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tif", ".tiff"],
    "audio": [".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac"],
    "video": [".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi", ".ts"],
}.items():
    for e in exts:
        EXTENSIONS[e] = kind

AUDIO_WINDOW = float(os.environ.get("AUDIO_WINDOW", "30"))
AUDIO_HOP = float(os.environ.get("AUDIO_HOP", "25"))
FRAME_INTERVAL = float(os.environ.get("FRAME_INTERVAL", "3"))
MAX_FRAMES = int(os.environ.get("MAX_FRAMES", "60"))
MAX_AUDIO_SECONDS = int(os.environ.get("MAX_AUDIO_SECONDS", "1800"))
MAX_PDF_PAGES = int(os.environ.get("MAX_PDF_PAGES", "100"))
MIN_PAGE_TEXT = 200  # fewer characters than this: embed the rendered page instead (reference app: minPageText)
FFMPEG_TIMEOUT = 900


def kind_of(filename: str) -> str | None:
    return EXTENSIONS.get(Path(filename).suffix.lower())


def ffmpeg_bin() -> str | None:
    found = os.environ.get("FFMPEG_BIN") or shutil.which("ffmpeg")
    if found:
        return found
    try:  # dev convenience: the imageio-ffmpeg wheel ships a binary
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _run_ffmpeg(args: list[str], capture: bool = False) -> subprocess.CompletedProcess:
    exe = ffmpeg_bin()
    if not exe:
        raise RuntimeError("ffmpeg is not installed, so audio and video can't be read")
    return subprocess.run([exe, "-nostdin", "-v", "error", *args], capture_output=capture, timeout=FFMPEG_TIMEOUT)


def clock(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 60}:{s % 60:02d}"


# ---- images -------------------------------------------------------------------------------------------------------
def load_image(path: Path, max_side: int = 1024) -> Image.Image:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if getattr(im, "n_frames", 1) > 1:
            im.seek(0)  # animated GIF/WebP: first frame
        im = im.convert("RGB")
    im.thumbnail((max_side, max_side))
    return im


def save_thumb(im: Image.Image, dest: Path, max_side: int = 480) -> None:
    t = im.copy()
    t.thumbnail((max_side, max_side))
    t.save(dest, "JPEG", quality=80)


# ---- audio --------------------------------------------------------------------------------------------------------
def decode_audio(path: Path) -> np.ndarray | None:
    """Mono 16 kHz float32, or None if the file has no audio stream."""
    proc = _run_ffmpeg(["-i", str(path), "-vn", "-ac", "1", "-ar", str(AUDIO_RATE), "-t", str(MAX_AUDIO_SECONDS),
                        "-f", "f32le", "-"], capture=True)
    if proc.returncode != 0 or not proc.stdout:
        return None
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def audio_windows(samples: np.ndarray) -> list[tuple[float, float, np.ndarray]]:
    """Windows of AUDIO_WINDOW seconds every AUDIO_HOP seconds, so each sound is whole in at least one window."""
    total = len(samples) / AUDIO_RATE
    out, start = [], 0.0
    while start < total:
        end = min(start + AUDIO_WINDOW, total)
        clip = samples[int(start * AUDIO_RATE):int(end * AUDIO_RATE)]
        # A tail shorter than a second adds nothing; a silent window is a meaningless vector.
        if (end - start >= 1.0 or not out) and float(np.abs(clip).max(initial=0)) > 1e-3:
            out.append((start, end, clip))
        if end >= total:
            break
        start += AUDIO_HOP
    return out


# ---- video --------------------------------------------------------------------------------------------------------
def video_frames(path: Path, workdir: Path) -> list[tuple[float, Image.Image]]:
    """A frame every FRAME_INTERVAL seconds, near-duplicates dropped (the reference app keeps one of a static shot)."""
    _run_ffmpeg(["-i", str(path), "-an", "-vf", f"fps=1/{FRAME_INTERVAL},scale='min(640,iw)':-2",
                 "-frames:v", str(MAX_FRAMES), "-q:v", "4", str(workdir / "%05d.jpg")])
    frames, last = [], None
    for i, f in enumerate(sorted(workdir.glob("*.jpg"))):
        with Image.open(f) as im:
            im = im.convert("RGB")
        small = np.asarray(im.convert("L").resize((16, 16)), dtype=np.float32)
        if last is not None and float(np.abs(small - last).mean()) < 3.0:
            continue
        last = small
        frames.append((i * FRAME_INTERVAL, im))
    return frames


# ---- pdf ----------------------------------------------------------------------------------------------------------
@contextmanager
def open_pdf(path: Path):
    """Yields a list of (page_number, text, render) for the PDF's pages; render() makes a picture of the page, and
    works only inside the `with` block (the document is closed after it)."""
    import pypdf
    import pypdfium2 as pdfium

    reader = pypdf.PdfReader(str(path))
    if reader.is_encrypted:
        raise ValueError("encrypted PDF")
    doc = pdfium.PdfDocument(str(path))
    try:
        pages = []
        for i in range(min(len(reader.pages), MAX_PDF_PAGES)):
            try:
                text = (reader.pages[i].extract_text() or "").strip()
            except Exception:
                text = ""
            pages.append((i + 1, text, lambda i=i: doc[i].render(scale=1.3).to_pil().convert("RGB")))
        yield pages
    finally:
        doc.close()


def temp_workdir() -> tempfile.TemporaryDirectory:
    return tempfile.TemporaryDirectory(prefix="rummage-")
