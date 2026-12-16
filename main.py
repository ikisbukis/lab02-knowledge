"""Запит до агента: uv run python main.py "питання" [--mode oneshot|rag|agent]"""
import argparse

from agent import actions, loop
from agent.llm import GeminiLLM
from kb import store
from kb.config import load_config
from kb.embedder import make_embedder


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--mode", choices=["oneshot", "rag", "agent"], default="agent")
    args = ap.parse_args()
    cfg = load_config()
    llm = GeminiLLM(cfg.api_key, cfg.llm_model)

    if args.mode == "oneshot":
        trace = loop.run_oneshot(args.question, llm)
    else:
        col = store.get_collection(store.make_client(cfg), cfg.collection, cfg.embed_model, cfg.embed_dim)
        kb = actions.KB(cfg.vault, col, make_embedder(cfg), cfg.top_k, cfg.max_distance)
        trace = (loop.run_rag(args.question, llm, kb) if args.mode == "rag"
                 else loop.run_agent(args.question, llm, kb, cfg.max_steps))

    path = loop.save_trace(trace)
    print(trace["answer"] or f"[без відповіді, статус: {trace['status']}]")
    print(f"\nтрасування: {path}")


if __name__ == "__main__":
    main()
