"""Перевірка сховища за вимогами кроку 3 і статистика для звіту та паспорта.
Використання: python -m kb.check_vault [шлях до сховища]"""
from __future__ import annotations
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import frontmatter

from kb.chunker import chunk_note
from kb.vault import iter_note_files, parse_note

H2 = re.compile(r"^##\s+\S", re.M)
SECRET_PATTERNS = {
    "ключ Google API": re.compile(r"AIza[0-9A-Za-z_\-]{20,}"),
    "ключ sk-": re.compile(r"\bsk-[A-Za-z0-9]{20,}"),
    "токен GitHub": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"),
    "e-mail": re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    "телефон": re.compile(r"(?<!\d)(?:\+?38)?0\d{9}(?!\d)"),
    "пароль": re.compile(r"(?i)\b(password|пароль)\s*[:=]\s*\S+"),
}


def check_vault(vault: Path, chunk_chars: int = 900) -> dict:
    vault = Path(vault)
    notes, problems, warnings = [], [], []
    folders: dict[str, list] = defaultdict(list)
    tags = defaultdict(Counter)
    for f in iter_note_files(vault):
        rel = f.relative_to(vault).as_posix()
        raw = f.read_text(encoding="utf-8")
        meta = frontmatter.loads(raw).metadata
        n = parse_note(rel, raw)
        notes.append(n)
        folder = rel.split("/")[0] if "/" in rel else "(корінь)"
        folders[folder].append(n)
        for t in n.tags:
            tags[folder][t] += 1
        for key in ("tags", "source", "updated"):
            if not meta.get(key):
                problems.append(f"{rel}: порожня або відсутня властивість '{key}'")
        if len(H2.findall(n.body)) < 2:
            problems.append(f"{rel}: менше двох розділів другого рівня (##)")
        if not n.links:
            problems.append(f"{rel}: немає жодного вікі-посилання")
        for label, rx in SECRET_PATTERNS.items():
            if rx.search(raw):
                problems.append(f"{rel}: схоже на {label} — перевірте й приберіть")

    titles = Counter(n.title for n in notes)
    for t, c in titles.items():
        if c > 1:
            problems.append(f"повторюється ім'я нотатки '{t}' ({c}) — вікі-посилання стануть неоднозначними")
    known = set(titles)
    incoming = Counter()
    for n in notes:
        for l in n.links:
            if l in known:
                incoming[l] += 1
            else:
                warnings.append(f"{n.path}: посилання [[{l}]] нікуди не веде")
    for n in notes:
        has_out = any(l in known and l != n.title for l in n.links)
        if not has_out and incoming[n.title] == 0:
            problems.append(f"{n.path}: ізольована нотатка (немає зв'язків у графі)")

    if len(notes) < 15:
        problems.append(f"нотаток {len(notes)}, потрібно не менше 15")
    real_folders = [f for f in folders if f != "(корінь)"]
    if not 3 <= len(real_folders) <= 5:
        problems.append(f"папок із нотатками {len(real_folders)}, потрібно 3–5")
    if "(корінь)" in folders:
        warnings.append("є нотатки в корені сховища: " + ", ".join(n.path for n in folders["(корінь)"]))

    chunks = sum(len(chunk_note(n, chunk_chars)) for n in notes)
    lengths = sorted(len(c.text) for n in notes for c in chunk_note(n, chunk_chars))
    return {
        "notes": len(notes), "chunks": chunks, "folders": {k: len(v) for k, v in folders.items()},
        "tags": {k: [t for t, _ in c.most_common(5)] for k, c in tags.items()},
        "chunk_len": {"min": lengths[0], "median": lengths[len(lengths) // 2], "max": lengths[-1]} if lengths else {},
        "problems": problems, "warnings": warnings,
    }


def main() -> None:
    from kb.config import utf8_console
    utf8_console()
    if len(sys.argv) > 1:
        vault, chunk = Path(sys.argv[1]), 900
    else:
        from kb.config import load_config
        cfg = load_config()
        vault, chunk = cfg.vault, cfg.chunk_chars
    r = check_vault(vault, chunk)
    print(f"Нотаток: {r['notes']}, фрагментів (chunk_chars={chunk}): {r['chunks']}")
    print("Довжина фрагментів (символи):", r["chunk_len"])
    print("\n| Папка | Нотаток | Основні теги |\n|---|---|---|")
    for f, n in r["folders"].items():
        print(f"| {f} | {n} | {', '.join(r['tags'].get(f, []))} |")
    for w in r["warnings"]:
        print("УВАГА:", w)
    if r["problems"]:
        print(f"\nПроблем: {len(r['problems'])}")
        for p in r["problems"]:
            print(" -", p)
        sys.exit(1)
    print("\nВсі вимоги кроку 3 виконано.")


if __name__ == "__main__":
    main()
