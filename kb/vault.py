"""Читання сховища Obsidian: нотатки, властивості (YAML), вікі-посилання."""
from __future__ import annotations
import re
from dataclasses import dataclass, field
from pathlib import Path

import frontmatter

# [[Нотатка]], [[Нотатка#Розділ]], [[Нотатка|псевдонім]]
WIKILINK = re.compile(r"\[\[([^\]\|#]+)(?:#([^\]\|]*))?(?:\|[^\]]*)?\]\]")
SKIP_DIRS = {".obsidian", ".trash", "_templates", ".git"}


class PathOutsideVault(ValueError):
    """Шлях виходить за межі сховища."""


@dataclass
class Note:
    path: str                 # відносний POSIX-шлях, напр. "Команди/Rebase.md"
    title: str                # ім'я файлу без .md (так працюють вікі-посилання)
    tags: list[str]
    source: str
    updated: str
    body: str
    links: list[str] = field(default_factory=list)  # імена нотаток, на які є посилання


def parse_note(rel_path: str, raw: str) -> Note:
    post = frontmatter.loads(raw)
    meta = post.metadata
    tags = meta.get("tags") or []
    if isinstance(tags, str):
        tags = [t.strip() for t in re.split(r"[,\s]+", tags) if t.strip()]
    tags = [str(t).lstrip("#") for t in tags]
    body = post.content
    links = sorted({m.group(1).strip() for m in WIKILINK.finditer(body)})
    return Note(
        path=rel_path,
        title=Path(rel_path).stem,
        tags=tags,
        source=str(meta.get("source") or ""),
        updated=str(meta.get("updated") or ""),
        body=body,
        links=links,
    )


def iter_note_files(vault: Path):
    vault = Path(vault)
    for p in sorted(vault.rglob("*.md")):
        rel = p.relative_to(vault)
        if any(part in SKIP_DIRS or part.startswith(".") for part in rel.parts[:-1]):
            continue
        yield p


def read_vault(vault: Path) -> list[Note]:
    vault = Path(vault)
    notes = []
    for p in iter_note_files(vault):
        rel = p.relative_to(vault).as_posix()
        notes.append(parse_note(rel, p.read_text(encoding="utf-8")))
    return notes


def safe_resolve(vault: Path, user_path: str) -> Path:
    """Повертає абсолютний шлях усередині сховища або кидає PathOutsideVault."""
    root = Path(vault).resolve()
    candidate = (root / user_path).resolve()  # абсолютний user_path замінює root, це теж перевіряється нижче
    if not candidate.is_relative_to(root):
        raise PathOutsideVault(f"Шлях поза сховищем: {user_path}")
    return candidate


def find_note(vault: Path, name_or_path: str) -> Path:
    """Шукає нотатку за шляхом ("Папка/Нотатка.md") або за іменем ("Нотатка")."""
    p = safe_resolve(vault, name_or_path)
    if p.is_file():
        return p
    if not name_or_path.endswith(".md"):
        p2 = safe_resolve(vault, name_or_path + ".md")
        if p2.is_file():
            return p2
    stem = Path(name_or_path).stem
    for f in iter_note_files(vault):
        if f.stem == stem:
            return f
    raise FileNotFoundError(f"Нотатку не знайдено: {name_or_path}")


def read_note_text(vault: Path, name_or_path: str) -> tuple[str, str]:
    """(відносний шлях, повний текст). Усі шляхи проходять safe_resolve."""
    f = find_note(vault, name_or_path)
    root = Path(vault).resolve()
    if not f.resolve().is_relative_to(root):  # захист від симлінків назовні
        raise PathOutsideVault(f"Шлях поза сховищем: {name_or_path}")
    return f.resolve().relative_to(root).as_posix(), f.read_text(encoding="utf-8")
