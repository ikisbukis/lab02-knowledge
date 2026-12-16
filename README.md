# kb-agent (ЛР 2)

База знань Obsidian → Chroma → агент (`search_knowledge`, `read_note`).

```bash
uv sync                                  # або: pip install chromadb python-frontmatter google-genai python-dotenv pytest
cp .env.example .env                     # заповнити OBSIDIAN_VAULT і GEMINI_API_KEY
uv run python -m kb.check_vault          # перевірка сховища за кроком 3 + числа для звіту/паспорта
uv run python -m kb.indexer              # індексація (--rebuild — з нуля)
uv run python -m kb.search "запит" --tag тег
uv run python -m eval.eval_retrieval -k 4
uv run python -m eval.experiment         # крок 12: 5 запитів × 3 режими (eval/experiment_set.json)
uv run python main.py "питання" [--mode oneshot|rag|agent]
uv run python -m eval.citations traces/<файл>.json
uv run chroma browse obsidian_kb --path ./chroma_data
uv run pytest -q
```

Нотатки сховища (`kb-vault`) пишуться власноруч; шаблон — `docs/Нотатка.md`.
`eval/retrieval_set.json` потрібно замінити власним контрольним набором.
