# kb-agent (ЛР 2, варіант 10: Git і робочі процеси команди)

База знань Obsidian (kb-vault) → векторний індекс Chroma → агент з діями `search_knowledge` і `read_note`.

## Запуск

```bash
uv sync
cp .env.example .env                     # заповнити OBSIDIAN_VAULT і GEMINI_API_KEY
uv run python -m kb.check_vault          # перевірка сховища, кількість нотаток і фрагментів
uv run python -m kb.indexer              # індексація (--rebuild — з нуля)
uv run python -m kb.search "запит" --tag тег
uv run python -m eval.eval_retrieval -k 4
uv run python -m eval.experiment         # 5 запитів x 3 режими (eval/experiment_set.json)
uv run python main.py "питання" [--mode oneshot|rag|agent]
uv run python -m eval.citations traces/<файл>.json
uv run pytest -v
```

## Склад

- `kb/` — читання сховища, розбиття на фрагменти, ембединги, колекція Chroma, індексатор, пошук
- `agent/` — дії бази знань, валідатор, цикл агента, інструкція
- `eval/` — контрольний набір пошуку, метрики hit@4 і MRR, калібрування порогу, експеримент, перевірка посилань
- `tests/` — модульні тести без звернень до API
- `report/` — трасування агента, звіт і паспорт бази знань

Нотатки сховища `kb-vault` розташовані окремо (окремий ZIP). Ключ API зберігається лише в `.env`, який не потрапляє в Git.
