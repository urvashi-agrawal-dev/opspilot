"""Two chunking strategies, compared in eval/run_retrieval_eval.py.

fixed:   sliding window of ~chunk_size characters with overlap, cut at word boundaries.
heading: one chunk per "## " section, prefixed with "Document > Section" so the chunk
         carries its own context; long sections are split with the fixed window.
packed:  heading-aware, but consecutive short sections are packed together up to chunk_size.
"""

import hashlib
import re
from dataclasses import dataclass

from .loaders import Document


@dataclass
class Chunk:
    id: str
    source: str
    title: str
    section: str
    text: str

    @property
    def citation(self) -> str:
        return f"{self.source} › {self.section}" if self.section else self.source


def _chunk_id(source: str, i: int, text: str) -> str:
    return hashlib.md5(f"{source}:{i}:{text}".encode()).hexdigest()


def _window(text: str, size: int, overlap: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    pieces, start = [], 0
    while start < len(words):
        end, length = start, 0
        while end < len(words) and length + len(words[end]) + 1 <= size:
            length += len(words[end]) + 1
            end += 1
        end = max(end, start + 1)
        pieces.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        # step back by roughly `overlap` characters
        back, back_len = end, 0
        while back > start + 1 and back_len < overlap:
            back -= 1
            back_len += len(words[back]) + 1
        start = back
    return pieces


def fixed_chunks(doc: Document, size: int = 800, overlap: int = 120) -> list[Chunk]:
    body = re.sub(r"^#+ ", "", doc.text, flags=re.M)
    return [Chunk(_chunk_id(doc.source, i, t), doc.source, doc.title, "", t)
            for i, t in enumerate(_window(body, size, overlap))]


def heading_chunks(doc: Document, size: int = 800, overlap: int = 120) -> list[Chunk]:
    sections: list[tuple[str, str]] = []
    current, buf = "", []
    for line in doc.text.splitlines():
        if line.startswith("## "):
            if "".join(buf).strip():
                sections.append((current, "\n".join(buf).strip()))
            current, buf = line[3:].strip(), []
        elif not line.startswith("# "):
            buf.append(line)
    if "".join(buf).strip():
        sections.append((current, "\n".join(buf).strip()))

    chunks: list[Chunk] = []
    for section, body in sections:
        prefix = f"{doc.title} > {section}: " if section else f"{doc.title}: "
        for piece in _window(body, size - len(prefix), overlap):
            text = prefix + piece
            chunks.append(Chunk(_chunk_id(doc.source, len(chunks), text), doc.source, doc.title, section, text))
    return chunks


def packed_chunks(doc: Document, size: int = 800, overlap: int = 120) -> list[Chunk]:
    """Heading-aware, but packs consecutive small sections of the same document into one chunk
    (up to `size` characters), so short sections keep their neighbours as context."""
    sections = heading_chunks(doc, size, overlap)
    packed: list[Chunk] = []
    names: list[str] = []
    bodies: list[str] = []

    def flush():
        if bodies:
            text = f"{doc.title} > " + " | ".join(bodies)
            section = "; ".join(dict.fromkeys(n for n in names if n))
            packed.append(Chunk(_chunk_id(doc.source, len(packed), text), doc.source, doc.title, section, text))

    for c in sections:
        body = c.text.split(" > ", 1)[-1]
        if bodies and sum(map(len, bodies)) + len(body) > size:
            flush()
            names, bodies = [], []
        names.append(c.section)
        bodies.append(body)
    flush()
    return packed


def chunk_documents(docs: list[Document], strategy: str = "heading", size: int = 800,
                    overlap: int = 120) -> list[Chunk]:
    fn = {"heading": heading_chunks, "packed": packed_chunks, "fixed": fixed_chunks}[strategy]
    return [c for d in docs for c in fn(d, size, overlap)]
