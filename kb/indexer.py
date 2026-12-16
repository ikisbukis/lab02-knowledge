"""Інкрементна індексація: нові/змінені фрагменти ембедяться, видалені прибираються."""
from __future__ import annotations
import argparse
from dataclasses import dataclass

from kb import store
from kb.chunker import chunk_note
from kb.vault import read_vault


@dataclass
class IndexStats:
    added: int = 0
    updated: int = 0
    deleted: int = 0
    skipped: int = 0
    total: int = 0
    notes: int = 0

    def __str__(self) -> str:
        return (f"нотаток={self.notes} додано={self.added} оновлено={self.updated} "
                f"видалено={self.deleted} пропущено={self.skipped} у колекції={self.total}")


def index_vault(vault, col, embedder, chunk_chars: int = 900) -> IndexStats:
    notes = read_vault(vault)
    chunks = {}
    for n in notes:
        for c in chunk_note(n, chunk_chars):
            chunks[c.id] = c
    old = store.existing_digests(col)

    to_add = [c for i, c in chunks.items() if i not in old]
    to_update = [c for i, c in chunks.items() if i in old and old[i] != c.digest]
    to_delete = [i for i in old if i not in chunks]
    todo = to_add + to_update

    # партіями: якщо запуск перервано (ліміт API), збережене лишається,
    # а повторний запуск доробить решту (інкрементність)
    for i in range(0, len(todo), 40):
        part = todo[i:i + 40]
        store.upsert_chunks(col, part, embedder.embed_documents([c.embed_text for c in part]))
        if len(todo) > 40:
            print(f"  проіндексовано {min(i + 40, len(todo))}/{len(todo)}", flush=True)
    store.delete_ids(col, to_delete)

    return IndexStats(
        added=len(to_add), updated=len(to_update), deleted=len(to_delete),
        skipped=len(chunks) - len(todo), total=col.count(), notes=len(notes),
    )


def main() -> None:
    from kb.config import load_config
    from kb.embedder import make_embedder

    ap = argparse.ArgumentParser(description="Індексація сховища Obsidian в Chroma")
    ap.add_argument("--rebuild", action="store_true", help="видалити колекцію і побудувати з нуля")
    args = ap.parse_args()
    cfg = load_config()
    client = store.make_client(cfg)
    if args.rebuild:
        try:
            client.delete_collection(cfg.collection)
        except Exception:
            pass
    col = store.get_collection(client, cfg.collection, cfg.embed_model, cfg.embed_dim)
    print(index_vault(cfg.vault, col, make_embedder(cfg), cfg.chunk_chars))


if __name__ == "__main__":
    main()
