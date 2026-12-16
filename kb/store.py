"""Колекція Chroma: косинусна метрика, перевірка моделі ембедингів у метаданих."""
from __future__ import annotations
import re

import chromadb


class EmbedderMismatch(RuntimeError):
    """Колекція побудована іншою моделлю/розмірністю ембедингів."""


def make_client(cfg):
    if cfg.chroma_host:
        host, _, port = cfg.chroma_host.partition(":")
        return chromadb.HttpClient(host=host or "localhost", port=int(port or 8000))
    return chromadb.PersistentClient(path=cfg.chroma_path)


def tag_key(tag: str) -> str:
    return "tag_" + re.sub(r"\W+", "_", tag.lower()).strip("_")


def get_collection(client, name: str, embed_model: str, embed_dim: int):
    col = client.get_or_create_collection(
        name=name,
        configuration={"hnsw": {"space": "cosine"}},
        metadata={"embed_model": embed_model, "embed_dim": embed_dim},
        embedding_function=None,  # вектори рахуємо самі (task_type)
    )
    meta = col.metadata or {}
    if meta.get("embed_model") != embed_model or int(meta.get("embed_dim", -1)) != embed_dim:
        raise EmbedderMismatch(
            f"Колекція '{name}' побудована моделлю {meta.get('embed_model')}/{meta.get('embed_dim')}, "
            f"а в налаштуваннях {embed_model}/{embed_dim}. Запустіть індексатор з --rebuild."
        )
    return col


def chunk_metadata(chunk) -> dict:
    md = {
        "note": chunk.note_path,
        "title": chunk.title,
        "heading": chunk.heading,
        "part": chunk.part,
        "digest": chunk.digest,
        "tags": ",".join(chunk.tags),
    }
    for t in chunk.tags:
        md[tag_key(t)] = True
    return md


def existing_digests(col) -> dict[str, str]:
    res = col.get(include=["metadatas"])
    return {i: m.get("digest", "") for i, m in zip(res["ids"], res["metadatas"])}


def upsert_chunks(col, chunks, vectors) -> None:
    if not chunks:
        return
    col.upsert(
        ids=[c.id for c in chunks],
        embeddings=vectors,
        documents=[c.text for c in chunks],
        metadatas=[chunk_metadata(c) for c in chunks],
    )


def delete_ids(col, ids: list[str]) -> None:
    if ids:
        col.delete(ids=ids)


def query(col, vector, k: int, tag: str | None = None):
    kwargs = {"query_embeddings": [vector], "n_results": k,
              "include": ["documents", "metadatas", "distances"]}
    if tag:
        kwargs["where"] = {tag_key(tag): True}
    return col.query(**kwargs)
