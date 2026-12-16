"""Експеримент (крок 12): кожен запит у режимах oneshot, rag, agent.
Правильність 0–2 виставляється вручну за відповідями; скрипт рахує решту.
Використання: python -m eval.experiment [--set eval/experiment_set.json]"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

from agent import actions, loop
from eval.citations import check_citations
from kb.vault import read_vault

MODES = ("oneshot", "rag", "agent")


def run_experiment(items, llm, kb, notes, max_steps=6, trace_dir="traces"):
    rows = []
    for it in items:
        for mode in MODES:
            before = getattr(llm, "total_tokens", 0)
            if mode == "oneshot":
                tr = loop.run_oneshot(it["query"], llm)
            elif mode == "rag":
                tr = loop.run_rag(it["query"], llm, kb)
            else:
                tr = loop.run_agent(it["query"], llm, kb, max_steps)
            good, bad = check_citations(tr["answer"] or "", notes)
            path = loop.save_trace(tr, trace_dir)
            rows.append({
                "id": it["id"], "type": it["type"], "mode": mode, "status": tr["status"],
                "steps": len(tr["steps"]), "tokens": getattr(llm, "total_tokens", 0) - before,
                "cites_ok": len(good), "cites_total": len(good) + len(bad),
                "answer": tr["answer"], "trace": str(path),
            })
    return rows


def merge_rows(path: Path, new_rows: list[dict]) -> list[dict]:
    """Дописує нові результати до збережених; рядок (id, режим) замінюється новим."""
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    keys = {(r["id"], r["mode"]) for r in new_rows}
    merged = [r for r in old if (r["id"], r["mode"]) not in keys] + new_rows
    return sorted(merged, key=lambda r: (r["id"], MODES.index(r["mode"])))


def summarize(rows) -> dict:
    out = {}
    for mode in MODES:
        rs = [r for r in rows if r["mode"] == mode and r["cites_total"]]
        ok, tot = sum(r["cites_ok"] for r in rs), sum(r["cites_total"] for r in rs)
        out[mode] = {"grounded": (ok / tot) if tot else None, "answers": len([r for r in rows if r["mode"] == mode])}
    return out


def main() -> None:
    from agent.llm import GeminiLLM
    from kb import store
    from kb.config import load_config
    from kb.embedder import make_embedder

    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="eval/experiment_set.json")
    ap.add_argument("--only", help="id запитів через кому (напр. 1,2): запуск частинами через денний ліміт API")
    args = ap.parse_args()
    items = json.loads(Path(args.set).read_text(encoding="utf-8"))
    if args.only:
        wanted = {int(x) for x in args.only.split(",")}
        items = [it for it in items if it["id"] in wanted]
    if any("ЗАМІНИ" in it["query"] for it in items):
        raise SystemExit("У eval/experiment_set.json лишилися запити-заглушки (ЗАМІНИ). Заповніть їх.")
    cfg = load_config()
    col = store.get_collection(store.make_client(cfg), cfg.collection, cfg.embed_model, cfg.embed_dim)
    kb = actions.KB(cfg.vault, col, make_embedder(cfg), cfg.top_k, cfg.max_distance)
    new_rows = run_experiment(items, GeminiLLM(cfg.api_key, cfg.llm_model), kb, read_vault(cfg.vault), cfg.max_steps)
    rows = merge_rows(Path("traces/experiment_answers.json"), new_rows)

    print("| № | тип | режим | статус | кроків | токенів | посилань дійсних/всього | правильність 0–2 |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['id']} | {r['type']} | {r['mode']} | {r['status']} | {r['steps']} | {r['tokens']} | "
              f"{r['cites_ok']}/{r['cites_total']} | ___ |")
    print("\nЧастка дійсних посилань:")
    for m, s in summarize(rows).items():
        g = "—" if s["grounded"] is None else f"{s['grounded']:.2f}"
        print(f"  {m}: {g}")
    Path("traces").mkdir(exist_ok=True)
    Path("traces/experiment_answers.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nВідповіді для ручної оцінки: traces/experiment_answers.json")


if __name__ == "__main__":
    main()
