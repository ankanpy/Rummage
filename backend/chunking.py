"""Cuts a document into overlapping pieces (reference app: `DocExtractor.chunks`, 1800 chars / 200 overlap).

A file is too long to be one vector, and one vector per file would blur every topic in it together. So each file
becomes several segments; search later keeps each file's best one.
"""
import re


def clean(text: str) -> str:
    text = re.sub(r"[ \t ]+", " ", text)
    text = re.sub(r"\n\s*\n\s*\n+", "\n\n", text)
    return text.strip()


def chunk_text(text: str, size: int = 800, overlap: int = 150, limit: int = 500) -> list[str]:
    text = clean(text)
    chunks: list[str] = []
    start = 0
    while start < len(text) and len(chunks) < limit:
        end = min(start + size, len(text))
        if end < len(text):
            # Prefer to end on whitespace, but only if that keeps more than half the chunk.
            space = max(text.rfind(" ", start, end), text.rfind("\n", start, end))
            if space - start > size // 2:
                end = space
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        nxt = max(end - overlap, start + 1)
        while nxt < end and not text[nxt].isspace():  # restart on a word boundary
            nxt += 1
        start = nxt if nxt < end else end
    return chunks


def excerpt(text: str, limit: int = 240) -> str:
    line = re.sub(r"\s+", " ", text).strip()
    return line if len(line) <= limit else line[:limit] + "…"
