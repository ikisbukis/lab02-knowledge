import pytest
import chromadb

from kb.embedder import FakeEmbedder
from kb import store

NOTES = {
    "Команди/Rebase.md": """---
tags: [git, history]
source: "тест"
updated: 2026-01-01
---
# Rebase

Перенесення комітів на нову основу.

## Ключові положення

Rebase переписує історію гілки. Не використовуйте rebase для спільних гілок.

## Пов'язані нотатки

- [[Merge]]
""",
    "Команди/Merge.md": """---
tags: [git]
source: "тест"
updated: 2026-01-02
---
# Merge

Злиття гілок із merge-комітом.

## Ключові положення

Merge зберігає історію без змін. Конфлікти розв'язуються вручну.

## Пов'язані нотатки

- [[Rebase]]
""",
    "Код-рев'ю/Pull Request.md": """---
tags: [review]
source: "тест"
updated: 2026-01-03
---
# Pull Request

Запит на злиття змін для рев'ю колегами.

## Ключові положення

Малі pull request переглядаються швидше. Автор описує мету змін і чекліст перевірки.

## Пов'язані нотатки

- [[Merge]]
""",
}


@pytest.fixture
def vault(tmp_path):
    v = tmp_path / "vault"
    for rel, text in NOTES.items():
        p = v / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    (tmp_path / "secret.txt").write_text("поза сховищем", encoding="utf-8")
    return v


@pytest.fixture
def embedder():
    return FakeEmbedder(dim=64)


@pytest.fixture
def col(tmp_path, embedder):
    client = chromadb.PersistentClient(path=str(tmp_path / "chroma"))
    return store.get_collection(client, "test_kb", embedder.model, embedder.dim)
