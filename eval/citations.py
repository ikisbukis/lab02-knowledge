"""Перевірка посилань [[Нотатка#Розділ]] у відповіді: нотатка існує, розділ існує.
Використання: python -m eval.citations traces/<файл>.json"""
from __future__ import annotations
import json
import re
import sys
from pathlib import Path

from kb.vault import WIKILINK, read_vault


def check_citations(answer: str, notes) -> tuple[list[str], list[str]]:
    """(дійсні, недійсні) посилання з відповіді."""
    by_title = {n.title: n for n in notes}
    good, bad = [], []
    for m in WIKILINK.finditer(answer or ""):
        title, heading = m.group(1).strip(), (m.group(2) or "").strip()
        link = f"[[{title}#{heading}]]" if heading else f"[[{title}]]"
        note = by_title.get(title)
        ok = note is not None
        if ok and heading:
            ok = any(h.strip().lower() == heading.lower()
                     for h in re.findall(r"^#{2,6}\s+(.+?)\s*$", note.body, re.M))
        (good if ok else bad).append(link)
    return good, bad


def main() -> None:
    from kb.config import load_config
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    trace = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    good, bad = check_citations(trace.get("answer") or "", read_vault(load_config().vault))
    total = len(good) + len(bad)
    print(f"посилань: {total}, дійсних: {len(good)}, недійсних: {len(bad)}")
    for b in bad:
        print("  НЕДІЙСНЕ:", b)
    if total == 0:
        print("  УВАГА: у відповіді немає посилань")
    sys.exit(0 if total and not bad else 1)


if __name__ == "__main__":
    main()
