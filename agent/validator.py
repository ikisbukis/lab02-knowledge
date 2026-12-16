"""Простір дій агента і валідація. Усе, чого тут немає, відхиляється."""
from __future__ import annotations
import json
import re

# дія -> {обов'язкові аргументи: тип}, {необов'язкові: тип}
ACTIONS: dict[str, tuple[dict, dict]] = {
    "search_knowledge": ({"query": str}, {"tag": str}),
    "read_note": ({"path": str}, {}),
    "finish": ({"answer": str}, {}),
}


def parse_action(raw: str) -> dict:
    """Дістає перший JSON-об'єкт із відповіді моделі (терпить ```json-огорожі)."""
    text = re.sub(r"```(?:json)?", "", raw).strip()
    start = text.find("{")
    if start < 0:
        raise ValueError("у відповіді немає JSON-об'єкта")
    # strict=False: модель інколи вставляє в рядки «сирі» переноси рядків
    obj, _ = json.JSONDecoder(strict=False).raw_decode(text[start:])
    if not isinstance(obj, dict):
        raise ValueError("очікувався JSON-об'єкт")
    return obj


def validate(action: dict) -> str | None:
    """None — дія коректна; інакше текст помилки для спостереження."""
    name = action.get("action")
    if name not in ACTIONS:
        return f"невідома дія '{name}'. Дозволені: {', '.join(ACTIONS)}"
    args = action.get("args")
    if not isinstance(args, dict):
        return "args має бути об'єктом"
    required, optional = ACTIONS[name]
    for key, typ in required.items():
        if key not in args or not isinstance(args[key], typ) or not args[key].strip():
            return f"для {name} потрібен аргумент '{key}' ({typ.__name__})"
    for key in args:
        if key not in required and key not in optional:
            return f"зайвий аргумент '{key}' для {name}"
    for key, typ in optional.items():
        if key in args and not isinstance(args[key], typ):
            return f"аргумент '{key}' має бути {typ.__name__}"
    return None
