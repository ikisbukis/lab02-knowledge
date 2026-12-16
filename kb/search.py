"""Семантичний пошук і формат спостережень для агента."""
from __future__ import annotations
import argparse
from dataclasses import dataclass

from kb import store

NOT_FOUND = "NOT_FOUND"


@dataclass
class Hit:
    id: str
    note: str
    title: str
    heading: str
    text: str
    distance: float
    tags: list[str]

    @property
    def link(self) -> str:
        return f"[[{self.title}#{self.heading}]]" if self.heading else f"[[{self.title}]]"


def search(col, embedder, query: str, k: int = 4, tag: str | None = None) -> list[Hit]:
    if col.count() == 0:
        return []
    res = store.query(col, embedder.embed_query(query), k, tag)
    hits = []
    for i, doc, md, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]):
        hits.append(Hit(i, md["note"], md["title"], md["heading"], doc, float(dist),
                        [t for t in md.get("tags", "").split(",") if t]))
    return hits  # відсортовано за зростанням відстані


def accepted(hits: list[Hit], max_distance: float) -> list[Hit]:
    """Поріг: якщо найближчий фрагмент далі за max_distance — нічого не приймаємо."""
    if not hits or hits[0].distance > max_distance:
        return []
    return [h for h in hits if h.distance <= max_distance]


def format_observation(hits: list[Hit], max_distance: float) -> str:
    ok = accepted(hits, max_distance)
    if not ok:
        return NOT_FOUND
    return "\n".join(
        f'<fragment source="{h.link}" distance="{h.distance:.3f}">\n{h.text}\n</fragment>' for h in ok
    )


def main() -> None:
    from kb.config import load_config
    from kb.embedder import make_embedder

    ap = argparse.ArgumentParser(description="Пошук без агента (налагодження)")
    ap.add_argument("query")
    ap.add_argument("--tag")
    ap.add_argument("-k", type=int)
    args = ap.parse_args()
    cfg = load_config()
    col = store.get_collection(store.make_client(cfg), cfg.collection, cfg.embed_model, cfg.embed_dim)
    hits = search(col, make_embedder(cfg), args.query, args.k or cfg.top_k, args.tag)
    for h in hits:
        mark = "ok " if h.distance <= cfg.max_distance else "-- "
        print(f"{mark}{h.distance:.3f}  {h.link}  ({h.note})")
    print("\n" + format_observation(hits, cfg.max_distance))


if __name__ == "__main__":
    main()
