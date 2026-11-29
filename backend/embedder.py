"""Turns text, images and audio into 768-dimensional, L2-normalized vectors in ONE shared space.

Mirrors the reference app's `Prompts` + `LlamaEmbedder`. Text gets task prefixes (queries and documents differ); images and audio
take no prefix. Because every modality lands in the same space, a text query can be dot-producted against image and
audio vectors directly: "a dog on the beach" scores high against a photo of a dog on a beach.

Checked against the reference app's own reference vectors (made by llama.cpp): cosine >= 0.9998 for text, screenshot and speech.

EMBED_BACKEND=hash swaps the model for a meaningless deterministic stand-in so the pipeline can run in CI or offline.
"""
import hashlib
import os
import re
import threading

import numpy as np
from PIL import Image

DIMENSION = 768
AUDIO_RATE = 16_000  # the model wants mono, 16 kHz
# How many "soft tokens" the vision encoder spends on one picture: 70, 140, 280, 560 or 1120. More tokens keep more
# detail but cost proportionally more time (the dominant cost on CPU). the reference app: photos 140, screenshots and pages 280,
# video frames 70. These reproduce the reference app's llama.cpp reference vectors (cosine 0.9997 at 140, 0.9996 at 70).
PHOTO_BUDGET = int(os.environ.get("PHOTO_BUDGET", "140"))
PAGE_BUDGET = int(os.environ.get("PAGE_BUDGET", "280"))
FRAME_BUDGET = int(os.environ.get("FRAME_BUDGET", "70"))


def query_prompt(text: str) -> str:
    return f"task: search result | query: {text}"


def document_prompt(title: str | None, text: str) -> str:
    return f"title: {title or 'none'} | text: {text}"


class ModelEmbedder:
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        # Full multimodal: text + vision + audio encoders. sentence-transformers picks the best device itself:
        # CUDA on an NVIDIA machine, MPS (Apple GPU) on a Mac running this natively, otherwise the CPU.
        self.model = SentenceTransformer(model_name)
        self.device = str(self.model.device).split(":")[0]
        dim = self.model.get_sentence_embedding_dimension()
        assert dim == DIMENSION, f"expected {DIMENSION}-d vectors, model gives {dim}"
        # The model object isn't safe to call from the indexing thread and a search request at once.
        self.lock = threading.Lock()

    def _encode(self, inputs: list, batch_size: int) -> np.ndarray:
        with self.lock:
            out = self.model.encode(inputs, batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True)
        return np.asarray(out, dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode([query_prompt(text)], 1)[0]

    def embed_documents(self, title: str | None, chunks: list[str]) -> np.ndarray:
        return self._encode([document_prompt(title, c) for c in chunks], 8)

    def embed_images(self, images: list[Image.Image], budget: int = PHOTO_BUDGET) -> np.ndarray:
        with self.lock:
            self.model[0].processor.image_processor.max_soft_tokens = budget
        return self._encode([{"image": im} for im in images], 4)

    def embed_audio(self, clips: list[np.ndarray]) -> np.ndarray:
        return self._encode([{"audio": {"array": c, "sampling_rate": AUDIO_RATE}} for c in clips], 2)


class HashEmbedder:
    """No meaning: text matches only shared words; images/audio get arbitrary vectors. Plumbing tests only."""

    def __init__(self):
        self.name = "hash (offline stand-in, no real meaning)"
        self.device = "cpu"

    @staticmethod
    def _seeded(data: bytes) -> np.ndarray:
        rng = np.random.default_rng(int.from_bytes(hashlib.md5(data).digest()[:8], "little"))
        v = rng.standard_normal(DIMENSION).astype(np.float32)
        return v / np.linalg.norm(v)

    @staticmethod
    def _words(text: str) -> np.ndarray:
        v = np.zeros(DIMENSION, dtype=np.float32)
        for word in re.findall(r"\w+", text.lower()):
            h = int(hashlib.md5(word.encode()).hexdigest(), 16)
            v[h % DIMENSION] += 1.0 if (h >> 20) & 1 else -1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_query(self, text):
        return self._words(text)

    def embed_documents(self, title, chunks):
        return np.stack([self._words(c) for c in chunks]) if chunks else np.zeros((0, DIMENSION), np.float32)

    def embed_images(self, images, budget=PHOTO_BUDGET):
        return np.stack([self._seeded(im.resize((8, 8)).tobytes()) for im in images])

    def embed_audio(self, clips):
        return np.stack([self._seeded(np.round(c[::800], 2).tobytes()) for c in clips])


def load_embedder():
    if os.environ.get("EMBED_BACKEND", "model") == "hash":
        return HashEmbedder()
    return ModelEmbedder(os.environ.get("EMBED_MODEL", "google/embeddinggemma-2"))
