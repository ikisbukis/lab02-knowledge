"""Розбиття нотатки на фрагменти: один розділ другого рівня (##) — один фрагмент.
Занадто довгий розділ ділиться за межами абзаців до chunk_chars."""
from __future__ import annotations
import hashlib
import re
from dataclasses import dataclass

from kb.vault import Note

H2 = re.compile(r"^##\s+(.+?)\s*$", re.MULTILINE)


@dataclass
class Chunk:
    id: str
    note_path: str
    title: str
    heading: str       # "" для вступу (текст до першого ##)
    text: str          # сам фрагмент
    tags: list[str]
    part: int = 0

    @property
    def embed_text(self) -> str:
        head = f"{self.title} / {self.heading}" if self.heading else self.title
        return f"{head}\n\n{self.text}"

    @property
    def digest(self) -> str:
        h = hashlib.sha256()
        h.update(self.embed_text.encode("utf-8"))
        h.update("|".join(sorted(self.tags)).encode("utf-8"))
        return h.hexdigest()

    @property
    def link(self) -> str:
        return f"[[{self.title}#{self.heading}]]" if self.heading else f"[[{self.title}]]"


def _split_long(text: str, limit: int) -> list[str]:
    if len(text) <= limit:
        return [text]
    parts, cur = [], ""
    for para in re.split(r"\n\s*\n", text):
        if cur and len(cur) + len(para) + 2 > limit:
            parts.append(cur)
            cur = para
        else:
            cur = f"{cur}\n\n{para}" if cur else para
    if cur:
        parts.append(cur)
    # абзац довший за ліміт ріжемо жорстко
    out = []
    for p in parts:
        while len(p) > limit:
            out.append(p[:limit])
            p = p[limit:]
        out.append(p)
    return out


def chunk_note(note: Note, chunk_chars: int = 900) -> list[Chunk]:
    body = note.body
    matches = list(H2.finditer(body))
    sections: list[tuple[str, str]] = []
    intro_end = matches[0].start() if matches else len(body)
    intro = re.sub(r"^#\s+.+$", "", body[:intro_end], count=1, flags=re.MULTILINE).strip()
    if intro:
        sections.append(("", intro))
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
        text = body[m.end():end].strip()
        if text:
            sections.append((m.group(1), text))
    chunks = []
    seen: dict[str, int] = {}
    for heading, text in sections:
        # однакові заголовки в одній нотатці давали однаковий id і фрагмент губився
        seen[heading] = seen.get(heading, 0) + 1
        key = heading if seen[heading] == 1 else f"{heading}~{seen[heading]}"
        for part, piece in enumerate(_split_long(text, chunk_chars)):
            cid = f"{note.path}#{key}#{part}"
            chunks.append(Chunk(cid, note.path, note.title, heading, piece, note.tags, part))
    return chunks
