# Rummage

A small multimodal search web app, for learning how **multimodal embedding search works
without a vector database**. Index text, PDFs, images, audio and video; then find them by describing them, or by
giving another picture or sound.

```
upload (files / folder / .zip)
   └─► background queue ─► read ─► cut into pieces ─► embed (EmbeddingGemma 2) ─► SQLite (float16 blobs + FTS5)
                                                                                      │ loaded into RAM
query (words, or a file) ─► embed ─► matrix @ query (every row) ─► z-score per kind ──┴─► per-file best piece
                                                       └─ FTS5 keyword match (exact words) ─► fused ranking
```

## What gets embedded

| Input | Pieces (one vector each) |
|---|---|
| text / markdown | overlapping 500-character chunks |
| PDF | one per page: its text, or, when the page has no text layer (a scan), the page rendered as a picture |
| image | the picture |
| audio | 30 s windows, 25 s apart |
| video | a keyframe every 3 s (near-duplicates dropped) + the soundtrack's audio windows |

All of them land in the same 768-dimensional space, so "a green hill with a tree" (text) is directly comparable with a
photo, and a voice recording can be found with the words "someone talking".

## Project layout

```
backend/            FastAPI app (Python)
  main.py             HTTP API, uploads, sample sync
  store.py            SQLite index        indexer.py   background worker
  searcher.py         RAM matrix + fusion embedder.py  EmbeddingGemma wrapper
  extractors.py       files -> pieces     chunking.py  text chunking
  samples/            bundled demo files: indexed at startup, protected from deletion
frontend/           React + Vite UI (nginx in Docker)
docker-compose.yml  CPU / GPU backends + frontend
run.sh              Docker launcher       run-mac.sh   native Mac launcher (Apple GPU)
.env.example        copy to .env (USE_GPU=true|false)
data/               your uploads and index (created on first run, git-ignored)
```

## Where each part lives

| Concept | File |
|---|---|
| Embedding (text prefixes, images, audio) | `backend/embedder.py` |
| Reading files into pieces | `backend/chunking.py`, `backend/extractors.py` |
| On-disk index (SQLite + FTS5) | `backend/store.py` |
| Background indexing | `backend/indexer.py` (one worker thread, progress per file) |
| RAM matrix, per-kind scale, fusion | `backend/searcher.py` |
| The UI | `frontend/` (React) |

**Design:** 768-d unit vectors; float16 in RAM scored as float32 block by block; task prefixes for text;
each kind of vector (text / image / audio) has its own average subtracted, then one z-score per query with a gate
(honest "nothing found"); FTS5 words rescue exact codes and names; fusion `max(z,0) + 2·coverage^1.5`; a soft boost
when the query names a kind ("photo", "video"). The embeddings were checked against llama.cpp reference vectors from the open-source DigUp
project (cosine ≥ 0.9998 for text, screenshot and speech).

**Choices worth knowing:**
- A browser can't hand a server a live folder, so "folder indexing" is: pick or drop a folder (or a .zip) and its
  files are uploaded. There's no watching for changes.
- Scale: a standard deviation floor of 0.02 suits thousands of vectors. With a few dozen rows a nonsense query has a tiny
  spread, so the demo floors it at 0.05 (`STD_FLOOR` in `searcher.py`). With a big corpus you can go back to 0.02.
- Image vision budgets: 140 soft tokens for photos, 280 for scanned pages, 70 for video frames (`PHOTO_BUDGET`,
  `PAGE_BUDGET`, `FRAME_BUDGET`; fewer tokens = proportionally faster, which matters on CPU).
- No OCR, no code index, no file-type "weak matches" fold.

## Run it

**Which one should I use?**

| Machine | How | Speed |
|---|---|---|
| Mac (Apple silicon) | `./run-mac.sh` (native, uses the Apple GPU) | fast |
| Mac, in Docker | `USE_GPU=false ./run.sh up --build -d` | slow for images and video: Docker on a Mac can't give containers the Mac's GPU, so the model runs on the CPU |
| Linux + NVIDIA GPU (e.g. AWS g4dn / g5, an RTX box) | set `USE_GPU=true` in `.env`, then `./run.sh up --build -d` | fast |
| Any other machine | `USE_GPU=false` | CPU |

There is no "Mac GPU Docker image": Docker Desktop runs containers in a Linux VM that has no access to Metal. The
Mac option for GPU speed is to run the backend natively (`run-mac.sh`, which sets up a venv, installs everything
including an ffmpeg binary, and starts the backend and the UI at http://localhost:5180).

**Docker**: `cp .env.example .env` and set `USE_GPU=true` or `false` (`run.sh` does the copy for you on first run), then

```bash
./run.sh up --build -d      # open http://localhost:8090
./run.sh logs -f backend-cpu   # (or backend-gpu)
./run.sh down
```

`USE_GPU=false` builds `backend/Dockerfile` (CPU torch); `USE_GPU=true` builds `backend/Dockerfile.gpu` (CUDA torch) and
reserves the NVIDIA GPU for the container. The GPU needs an NVIDIA driver and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
on the host. The top-right of the UI shows which device the model is on (`cuda`, `mps` or `cpu`).
The GPU image has not been run on a GPU machine yet; the CPU image has.

The first start downloads `google/embeddinggemma-2` (several GB, cached in the `models` Docker volume).
Set `EMBED_BACKEND: hash` in `docker-compose.yml` to skip the model (no real meaning; plumbing tests only).

## Where your files are stored

In the **`data/` folder next to `docker-compose.yml`** (created on first run, git-ignored):

```
data/files/      the originals you uploaded, as <id>.<ext>
data/thumbs/     thumbnails of video frames and scanned pages
data/index_v2.sqlite   the index (vectors as float16 blobs + keyword table)
```

Nothing leaves your machine except the one-time model download. The model cache is a Docker volume (`models`).

## Samples, previews and deleting things

- Files in `backend/samples/` are **samples**: indexed automatically at startup, marked 🔒 in the file list, and they
  can't be deleted. To change the demo set, edit that folder and restart (see `backend/samples/README.md`).
- Every result can be opened: click the picture, video frame or PDF page to enlarge it in a viewer (image, video and
  audio players, a PDF reader at the matching page, text), or use **open … ↗** to open the original in a new tab.
  Clicking a file name in the list opens it too.
- The **×** next to one of *your* files removes it: its vectors, thumbnails and the uploaded copy.
- **Delete my files** removes all your uploads and leaves the samples.
- To wipe everything by hand: stop it, delete the `data/` folder (samples are re-indexed on the next start).

## Try it

1. The **sample files** are already indexed (see `backend/samples/README.md`): three photos, three videos (two are
   vertical reels), three audio clips and three PDFs, all public domain or CC0.
2. Try the example searches under the box: *"a tree under a sunny blue sky"*, *"colorful food stalls in shipping
   containers"*, *"a dog swimming"* (photos), *"someone reading a story aloud"* and *"birds singing"* (audio),
   *"surfing a wave"* (a reel), *"telework policy lessons learned"* and *"an old invoice for revolvers"* (PDFs).
3. **Search with a file**: give it one of the photos and see what else in the library looks like it.
4. Toggle **hybrid / meaning / keywords**, filter by kind, move the **z-gate**, and watch the histogram.

## API

| | |
|---|---|
| `GET /api/health` | model, matrix shape/dtype/bytes, rows per kind, ffmpeg, queue length |
| `GET /api/files` | files with status (`queued` / `indexing` / `ready` / `error`) and progress |
| `POST /api/index/samples` | re-sync `backend/samples/*` (also done at startup); samples are flagged `sample: true` |
| `POST /api/upload` | multipart `files`: any supported file, folder paths as filenames, or a `.zip`; returns at once |
| `DELETE /api/files/{id}` | remove an uploaded file, its vectors and its stored copy (`403` for a sample) |
| `DELETE /api/files` | remove all uploads; samples stay |
| `GET /api/files/{id}/raw[?download=1]`, `/api/segments/{id}/thumb` | the original (range requests work) / a frame or scanned page |
| `POST /api/search` | `{query, limit, z_gate, mode, kinds}` → hits + trace (every z-score, timings) |
| `POST /api/search/file` | multipart `file` (image, audio, video, PDF or text) as the query |

Limits (env): `MAX_UPLOAD_MB` 300 per file, `MAX_ZIP_MB` 1000 total and `MAX_ZIP_FILES` 500 per zip, `MAX_PDF_PAGES` 100,
`MAX_AUDIO_SECONDS` 1800, `MAX_FRAMES` 60 per video. Indexing on CPU is slow for long media; the queue keeps working
while you search.

**Demo only:** no auth, one shared index for everyone using the instance, and uploads are visible to all of them.
Don't expose it to the internet as is.

The sample files are public domain or CC0; sources are listed in `backend/samples/README.md`.
