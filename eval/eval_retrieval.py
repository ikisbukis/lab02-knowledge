"""Оцінка пошуку: hit@k, MRR, таблиця калібрування порогу.
Використання: python -m eval.eval_retrieval -k 4"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

from kb import search as ksearch


def rank_of(hits, expected: list[str]) -> int:
    """Позиція (з 1) першого фрагмента з очікуваної нотатки; 0 — немає у видачі."""
    for i, h in enumerate(hits, 1):
        if h.note in expected:
            return i
    return 0


def evaluate(col, embedder, items: list[dict], k: int = 4, thresholds=(0.25, 0.28, 0.30, 0.32, 0.34, 0.35, 0.40, 0.45, 0.50, 0.60)):
    rows, inb, outb = [], [], []
    for it in items:
        hits = ksearch.search(col, embedder, it["query"], k)
        best = hits[0].distance if hits else 1.0
        r = rank_of(hits, it["expected"]) if it["expected"] else None
        rows.append({"query": it["query"], "expected": it["expected"], "rank": r, "best": best})
        (inb if it["expected"] else outb).append(rows[-1])
    hit = sum(1 for r in inb if r["rank"]) / len(inb) if inb else 0.0
    mrr = sum(1 / r["rank"] for r in inb if r["rank"]) / len(inb) if inb else 0.0
    calib = []
    for t in thresholds:
        # хибне відхилення: запит з базою, у якого найближчий фрагмент далі за поріг
        fr = sum(1 for r in inb if r["best"] > t)
        # хибне прийняття: запит поза базою, у якого найближчий фрагмент у межах порогу
        fa = sum(1 for r in outb if r["best"] <= t)
        calib.append({"threshold": t, "false_reject": fr, "false_accept": fa})
    return {"rows": rows, "hit": hit, "mrr": mrr, "n_in": len(inb), "n_out": len(outb), "calibration": calib}


def main() -> None:
    from kb import store
    from kb.config import load_config
    from kb.embedder import make_embedder

    ap = argparse.ArgumentParser()
    ap.add_argument("-k", type=int, default=4)
    ap.add_argument("--set", default="eval/retrieval_set.json")
    args = ap.parse_args()
    cfg = load_config()
    items = json.loads(Path(args.set).read_text(encoding="utf-8"))
    col = store.get_collection(store.make_client(cfg), cfg.collection, cfg.embed_model, cfg.embed_dim)
    res = evaluate(col, make_embedder(cfg), items, args.k)

    print("| № | запит | очікується | ранг | найближча відстань |\n|---|---|---|---|---|")
    for i, r in enumerate(res["rows"], 1):
        rk = "поза базою" if r["rank"] is None else (str(r["rank"]) if r["rank"] else "—")
        print(f"| {i} | {r['query']} | {', '.join(r['expected']) or '—'} | {rk} | {r['best']:.3f} |")
    print(f"\nhit@{args.k} = {res['hit']:.3f}  MRR = {res['mrr']:.3f}  "
          f"(у базі: {res['n_in']}, поза базою: {res['n_out']})")
    print("\n| поріг | хибні відхилення | хибні прийняття |\n|---|---|---|")
    for c in res["calibration"]:
        print(f"| {c['threshold']:.2f} | {c['false_reject']}/{res['n_in']} | {c['false_accept']}/{res['n_out']} |")


if __name__ == "__main__":
    main()
