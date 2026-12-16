from agent import actions, loop
from eval.experiment import run_experiment, summarize
from kb.check_vault import check_vault
from kb.indexer import index_vault
from kb.vault import read_vault
from tests.test_kb import ScriptedLLM


def test_check_vault_reports_problems(vault, tmp_path):
    (vault / "Команди/Сирота.md").write_text("---\ntags: []\n---\n# Сирота\n\nтекст\n", encoding="utf-8")
    r = check_vault(vault)
    joined = "\n".join(r["problems"])
    assert "потрібно не менше 15" in joined
    assert "Сирота.md: порожня або відсутня властивість 'tags'" in joined
    assert "ізольована" in joined and "немає жодного вікі-посилання" in joined
    assert r["notes"] == 4 and r["folders"]["Команди"] == 3


def test_check_vault_detects_secret(vault):
    (vault / "Команди/Merge.md").write_text(
        (vault / "Команди/Merge.md").read_text(encoding="utf-8") + "\nключ AIzaSyA1234567890abcdefghijklmnop\n", encoding="utf-8")
    assert any("ключ Google API" in p for p in check_vault(vault)["problems"])


def test_experiment_runner(vault, col, embedder, tmp_path):
    index_vault(vault, col, embedder)
    kb = actions.KB(vault, col, embedder, 4, 0.9)
    llm = ScriptedLLM([
        "відповідь без посилань",                                            # oneshot
        "Rebase переписує історію [[Rebase#Ключові положення]]",              # rag
        '{"action":"search_knowledge","args":{"query":"rebase"}}',            # agent: крок 1
        '{"action":"finish","args":{"answer":"так [[Rebase#Ключові положення]] і [[Немає]]"}}',
    ])
    rows = run_experiment([{"id": 1, "type": "B", "query": "rebase?"}], llm, kb, read_vault(vault), 4, str(tmp_path / "tr"))
    assert [r["mode"] for r in rows] == ["oneshot", "rag", "agent"]
    assert rows[1]["cites_ok"] == 1 and rows[2]["cites_total"] == 2
    s = summarize(rows)
    assert s["rag"]["grounded"] == 1.0 and s["agent"]["grounded"] == 0.5 and s["oneshot"]["grounded"] is None


def test_gemini_embedder_retries_on_429_and_throttles():
    from types import SimpleNamespace
    from kb.embedder import GeminiEmbedder

    calls, sleeps = [], []

    class Models:
        def embed_content(self, model, contents, config):
            calls.append(len(contents))
            if len(calls) == 1:
                raise RuntimeError("429 RESOURCE_EXHAUSTED. Please retry in 5.2s.")
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[3.0, 4.0]) for _ in contents])

    now = [0.0]
    e = object.__new__(GeminiEmbedder)
    e.client, e.model, e.dim = SimpleNamespace(models=Models()), "m", 2
    from collections import deque
    e._sent = deque()
    e._sleep = lambda s: (sleeps.append(s), now.__setitem__(0, now[0] + s))
    e._clock = lambda: now[0]
    vecs = e.embed_documents(["t"] * 50)
    assert len(vecs) == 50 and vecs[0] == [0.6, 0.8]
    assert any(abs(s - 6.2) < 1e-6 for s in sleeps)          # чекали retryDelay + 1
    assert calls[0] == calls[1] == 20                          # перша партія повторена
    # 50 текстів у партіях по 20 вкладаються в ліміт 90/хв без зайвих пауз крім 429
    assert len(sleeps) == 1


def test_indexer_keeps_progress_between_batches(vault, col, embedder):
    class Flaky:
        model, dim = embedder.model, embedder.dim
        n = 0

        def embed_documents(self, texts):
            Flaky.n += 1
            if Flaky.n == 2:
                raise RuntimeError("перервано")
            return embedder.embed_documents(texts)

    import kb.indexer as ix
    for i in range(45):  # 45 нотаток → кілька партій по 40
        (vault / f"Команди/N{i}.md").write_text(f"---\ntags: [x]\nsource: s\nupdated: 1\n---\n# N{i}\n\n## А\n\nтекст {i}\n\n## Б\n\n[[Merge]]\n", encoding="utf-8")
    try:
        ix.index_vault(vault, col, Flaky())
    except RuntimeError:
        pass
    saved = col.count()
    assert saved == 40                                          # перша партія збережена
    s = ix.index_vault(vault, col, embedder)                    # повторний запуск доробляє решту
    assert s.skipped == 40 and s.added > 0


def test_experiment_merge_rows(tmp_path):
    import json
    from eval.experiment import merge_rows
    p = tmp_path / "a.json"
    p.write_text(json.dumps([{"id": 1, "mode": "rag", "x": "old"}, {"id": 2, "mode": "agent", "x": "keep"}]), encoding="utf-8")
    out = merge_rows(p, [{"id": 1, "mode": "rag", "x": "new"}, {"id": 1, "mode": "oneshot", "x": "n"}])
    assert [(r["id"], r["mode"], r["x"]) for r in out] == [(1, "oneshot", "n"), (1, "rag", "new"), (2, "agent", "keep")]


def test_agent_recovers_after_empty_reply(vault, col, embedder):
    index_vault(vault, col, embedder)
    kb = actions.KB(vault, col, embedder, 4, 0.9)
    seen = []

    class LLM(ScriptedLLM):
        def generate(self, system, messages):
            seen.append([m["content"] for m in messages])
            return super().generate(system, messages)

    llm = LLM(["", '{"action":"finish","args":{"answer":"ok"}}'])
    tr = loop.run_agent("rebase?", llm, kb, max_steps=3)
    assert tr["status"] == "finished" and "порожня" in tr["steps"][0]["error"]
    assert all(c.strip() for c in seen[1])          # порожній хід не потрапив в історію


def test_parse_action_tolerates_raw_newlines():
    from agent import validator
    a = validator.parse_action('{"action":"finish","args":{"answer":"рядок 1\nрядок 2"}}')
    assert a["args"]["answer"] == "рядок 1\nрядок 2"


def test_read_note_accepts_wikilink(vault):
    kb = actions.KB(vault, None, None)
    assert actions.read_note(kb, "[[Rebase#Ключові положення]]").startswith('<note path="Команди/Rebase.md">')


def test_chunker_duplicate_headings_get_unique_ids():
    from kb.chunker import chunk_note
    from kb.vault import parse_note
    n = parse_note("A.md", "# A\n\n## Приклад\n\nперший\n\n## Приклад\n\nдругий\n")
    ids = [c.id for c in chunk_note(n)]
    assert len(ids) == len(set(ids)) == 2


def test_llm_retries_empty_with_higher_temperature():
    from types import SimpleNamespace
    from agent.llm import GeminiLLM
    cfgs = []

    class Models:
        def generate_content(self, model, contents, config):
            cfgs.append(config)
            text = "" if len(cfgs) < 3 else '{"action":"finish","args":{"answer":"ok"}}'
            return SimpleNamespace(text=text, usage_metadata=None,
                                   candidates=[SimpleNamespace(finish_reason="STOP")], prompt_feedback=None)

    llm = object.__new__(GeminiLLM)
    llm.client, llm.model, llm.total_tokens = SimpleNamespace(models=Models()), "m", 0
    out = llm.generate("Відповідай JSON", [{"role": "user", "content": "q"}])
    assert "finish" in out
    assert [c.temperature for c in cfgs] == [0.2, 0.7, 1.0]
    assert cfgs[0].response_mime_type == "application/json" and cfgs[2].response_mime_type is None


def test_agent_survives_failing_action(vault, col, embedder):
    class Broken:
        def embed_query(self, text):
            raise ConnectionError("мережа недоступна")

    index_vault(vault, col, embedder)
    kb = actions.KB(vault, col, Broken(), 4, 0.9)
    llm = ScriptedLLM(['{"action":"search_knowledge","args":{"query":"x"}}',
                       '{"action":"finish","args":{"answer":"не вдалося"}}'])
    tr = loop.run_agent("q", llm, kb, max_steps=3)
    assert tr["status"] == "finished" and "ConnectionError" in tr["steps"][0]["error"]
