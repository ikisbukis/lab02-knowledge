"""Режими oneshot / rag / agent і запис трасувань."""
from __future__ import annotations
import json
import time
from pathlib import Path

from agent import actions, prompts, validator


def _new_trace(mode: str, question: str) -> dict:
    return {"mode": mode, "question": question, "steps": [], "answer": None,
            "status": "running", "started": time.strftime("%Y-%m-%dT%H:%M:%S")}


def run_oneshot(question: str, llm) -> dict:
    tr = _new_trace("oneshot", question)
    tr["answer"] = llm.generate(prompts.SYSTEM_ONESHOT, [{"role": "user", "content": question}])
    tr["status"] = "finished"
    tr["tokens"] = getattr(llm, "total_tokens", 0)
    return tr


def run_rag(question: str, llm, kb: actions.KB) -> dict:
    tr = _new_trace("rag", question)
    obs = actions.search_knowledge(kb, question)
    tr["steps"].append({"action": "search_knowledge", "args": {"query": question}, "observation": obs})
    prompt = f"Фрагменти:\n{obs}\n\nПитання: {question}"
    tr["answer"] = llm.generate(prompts.SYSTEM_RAG, [{"role": "user", "content": prompt}])
    tr["status"] = "finished"
    tr["tokens"] = getattr(llm, "total_tokens", 0)
    return tr


def run_agent(question: str, llm, kb: actions.KB, max_steps: int = 6) -> dict:
    tr = _new_trace("agent", question)
    messages = [{"role": "user", "content": question}]
    for step in range(1, max_steps + 1):
        raw = llm.generate(prompts.SYSTEM_AGENT, messages)
        rec = {"step": step, "raw": raw}
        if not raw.strip():
            # порожній хід моделі не можна лишати в історії: з ним усі наступні
            # відповіді теж стають порожніми
            messages.append({"role": "assistant", "content": "(порожня відповідь)"})
            reason = getattr(llm, "last_empty_reason", None)
            action, err = {}, "порожня відповідь моделі" + (f" ({reason})" if reason else "") + \
                ". Поверни один JSON-об'єкт із дією"
        else:
            messages.append({"role": "assistant", "content": raw})
            try:
                action = validator.parse_action(raw)
                err = validator.validate(action)
            except ValueError as e:
                action, err = {}, f"некоректний JSON: {e}"
        if err:
            rec["error"] = err
            rec["observation"] = f"ERROR: {err}"
        else:
            rec.update(thought=action.get("thought", ""), action=action["action"], args=action["args"])
            if action["action"] == "finish":
                tr["steps"].append(rec)
                tr["answer"] = action["args"]["answer"]
                tr["status"] = "finished"
                break
            try:
                rec["observation"] = actions.dispatch(kb, action["action"], action["args"])
            except Exception as e:  # збій дії (мережа, API) не повинен обривати весь запуск
                if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e) or "ліміт" in str(e):
                    raise  # вичерпаний ліміт API: продовжувати немає сенсу
                rec["error"] = f"{type(e).__name__}: {e}"
                rec["observation"] = f"ERROR: дія {action['action']} не виконалась: {e}"
        tr["steps"].append(rec)
        messages.append({"role": "user", "content": f"Спостереження:\n{rec['observation']}"})
    else:
        tr["status"] = "max_steps"
    tr["tokens"] = getattr(llm, "total_tokens", 0)
    return tr


def save_trace(trace: dict, directory: str = "traces") -> Path:
    d = Path(directory)
    d.mkdir(exist_ok=True)
    p = d / f"{time.strftime('%Y%m%d-%H%M%S')}-{trace['mode']}.json"
    p.write_text(json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8")
    return p
