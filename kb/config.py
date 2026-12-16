"""Налаштування з .env (змінні середовища мають пріоритет)."""
from __future__ import annotations
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Config:
    vault: Path
    chroma_path: str = "./chroma_data"
    chroma_host: str = ""
    collection: str = "obsidian_kb"
    embed_model: str = "gemini-embedding-001"
    embed_dim: int = 768
    top_k: int = 4
    max_distance: float = 0.45
    chunk_chars: int = 900
    max_steps: int = 6
    api_key: str = ""
    llm_model: str = "gemini-3.8-flash"


def utf8_console() -> None:
    """На Windows вивід у файл/канал іде в cp1252 і падає на кирилиці (UnicodeEncodeError)."""
    import sys
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def load_config() -> Config:
    utf8_console()
    load_dotenv()
    g = os.environ.get
    vault = g("OBSIDIAN_VAULT", "")
    if not vault:
        raise SystemExit("Задайте OBSIDIAN_VAULT у .env")
    return Config(
        vault=Path(vault).expanduser(),
        chroma_path=g("CHROMA_PATH", "./chroma_data"),
        chroma_host=g("CHROMA_HOST", ""),
        collection=g("KB_COLLECTION", "obsidian_kb"),
        embed_model=g("EMBED_MODEL", "gemini-embedding-001"),
        embed_dim=int(g("EMBED_DIM", "768")),
        top_k=int(g("KB_TOP_K", "4")),
        max_distance=float(g("KB_MAX_DISTANCE", "0.45")),
        chunk_chars=int(g("KB_CHUNK_CHARS", "900")),
        max_steps=int(g("MAX_STEPS", "6")),
        api_key=g("GEMINI_API_KEY", ""),
        llm_model=g("GEMINI_MODEL", "gemini-3.8-flash"),
    )
