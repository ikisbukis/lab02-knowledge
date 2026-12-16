"""Дії бази знань: search_knowledge і read_note."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any

from kb import search as ksearch
from kb.vault import PathOutsideVault, read_note_text

MAX_NOTE_CHARS = 6000


@dataclass
class KB:
    vault: Any
    collection: Any
    embedder: Any
    top_k: int = 4
    max_distance: float = 0.45


def search_knowledge(kb: KB, query: str, tag: str | None = None) -> str:
    hits = ksearch.search(kb.collection, kb.embedder, query, kb.top_k, tag)
    return ksearch.format_observation(hits, kb.max_distance)


def read_note(kb: KB, path: str) -> str:
    # модель інколи передає посилання як є: [[Нотатка#Розділ|псевдонім]] -> Нотатка
    path = path.strip()
    if path.startswith("[[") and path.endswith("]]"):
        path = path[2:-2]
    path = path.split("|")[0].split("#")[0].strip()
    try:
        rel, text = read_note_text(kb.vault, path)
    except PathOutsideVault:
        return "ERROR: шлях поза сховищем заборонено"
    except FileNotFoundError:
        return f"ERROR: нотатку не знайдено: {path}"
    except OSError:  # недопустимі символи в шляху (на Windows: ":", "?", "*" тощо)
        return f"ERROR: некоректний шлях: {path}"
    if len(text) > MAX_NOTE_CHARS:
        text = text[:MAX_NOTE_CHARS] + "\n[...обрізано]"
    return f'<note path="{rel}">\n{text}\n</note>'


def dispatch(kb: KB, name: str, args: dict) -> str:
    if name == "search_knowledge":
        return search_knowledge(kb, args["query"], args.get("tag"))
    if name == "read_note":
        return read_note(kb, args["path"])
    raise ValueError(f"немає обробника для {name}")
