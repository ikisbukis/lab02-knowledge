import pytest

from agent import actions, loop, validator
from kb import search as ksearch, store
from kb.chunker import chunk_note
from kb.indexer import index_vault
from kb.vault import PathOutsideVault, parse_note, read_note_text, read_vault, safe_resolve
from eval.citations import check_citations


# 1. читання властивостей і посилань
def test_vault_reads_properties_and_links(vault):
    notes = {n.title: n for n in read_vault(vault)}
    assert len(notes) == 3
    r = notes["Rebase"]
    assert r.tags == ["git", "history"]
    assert r.source == "тест"
    assert r.updated == "2026-01-01"
    assert r.links == ["Merge"]


# 2. відхилення шляху поза сховищем
@pytest.mark.parametrize("bad", ["../secret.txt", "../../etc/passwd", "/etc/passwd"])
def test_path_outside_vault_rejected(vault, bad):
    with pytest.raises(PathOutsideVault):
        safe_resolve(vault, bad)
    kb = actions.KB(vault, None, None)
    assert actions.read_note(kb, bad).startswith("ERROR")


def test_read_note_by_name_and_path(vault):
    rel, text = read_note_text(vault, "Rebase")
    assert rel == "Команди/Rebase.md" and "Rebase" in text
    assert read_note_text(vault, "Команди/Merge.md")[0] == "Команди/Merge.md"


# 3. розбиття за заголовками
def test_chunker_splits_by_headings(vault):
    note = next(n for n in read_vault(vault) if n.title == "Rebase")
    chunks = chunk_note(note, 900)
    assert [c.heading for c in chunks] == ["", "Ключові положення", "Пов'язані нотатки"]
    assert chunks[1].link == "[[Rebase#Ключові положення]]"
    assert chunks[0].link == "[[Rebase]]"


def test_chunker_splits_long_section():
    n = parse_note("A.md", "# A\n\n## Розділ\n\n" + "\n\n".join(["слово " * 30] * 6))
    chunks = chunk_note(n, 200)
    assert len(chunks) > 1 and all(len(c.text) <= 200 for c in chunks)


# 4. інкрементна переіндексація
def test_incremental_reindex(vault, col, embedder):
    s1 = index_vault(vault, col, embedder)
    assert s1.added == 9 and s1.skipped == 0 and s1.total == 9
    s2 = index_vault(vault, col, embedder)
    assert (s2.added, s2.updated, s2.deleted, s2.skipped) == (0, 0, 0, 9)
    f = vault / "Команди/Merge.md"
    f.write_text(f.read_text(encoding="utf-8").replace("вручну", "через інструмент"), encoding="utf-8")
    s3 = index_vault(vault, col, embedder)
    assert (s3.added, s3.updated, s3.deleted, s3.skipped) == (0, 1, 0, 8)
    f.unlink()
    s4 = index_vault(vault, col, embedder)
    assert s4.deleted == 3 and s4.total == 6


# 5. фільтр за тегом
def test_tag_filter(vault, col, embedder):
    index_vault(vault, col, embedder)
    hits = ksearch.search(col, embedder, "злиття гілок", k=10, tag="review")
    assert hits and all("review" in h.tags for h in hits)
    assert {h.note for h in hits} == {"Код-рев'ю/Pull Request.md"}


# 6. поріг і NOT_FOUND
def test_threshold_and_not_found(vault, col, embedder):
    index_vault(vault, col, embedder)
    hits = ksearch.search(col, embedder, "Rebase переписує історію гілки", k=4)
    assert hits[0].note == "Команди/Rebase.md"
    obs = ksearch.format_observation(hits, max_distance=0.9)
    assert obs.startswith("<fragment source=") and "[[Rebase#Ключові положення]]" in obs
    assert ksearch.format_observation(hits, max_distance=0.0001) == ksearch.NOT_FOUND
    far = ksearch.search(col, embedder, "рецепт борщу з буряком", k=4)
    assert ksearch.format_observation(far, max_distance=0.45) == ksearch.NOT_FOUND


# 7. відхилення невідомої дії валідатором
def test_validator_rejects_unknown_action():
    assert "невідома" in validator.validate({"action": "run_shell", "args": {"cmd": "ls"}})
    assert validator.validate({"action": "search_knowledge", "args": {}}) is not None
    assert validator.validate({"action": "search_knowledge", "args": {"query": "x", "evil": 1}}) is not None
    assert validator.validate({"action": "search_knowledge", "args": {"query": "rebase"}}) is None
    assert validator.parse_action('```json\n{"action":"finish","args":{"answer":"ok"}}\n```')["action"] == "finish"


class ScriptedLLM:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), 0

    def generate(self, system, messages):
        self.calls += 1
        return self.replies.pop(0) if self.replies else self.replies_default

    replies_default = '{"thought":"ще","action":"search_knowledge","args":{"query":"rebase"}}'


# 8. зупинка за MAX_STEPS
def test_agent_stops_at_max_steps(vault, col, embedder):
    index_vault(vault, col, embedder)
    kb = actions.KB(vault, col, embedder, 4, 0.9)
    llm = ScriptedLLM([])
    tr = loop.run_agent("що таке rebase?", llm, kb, max_steps=3)
    assert tr["status"] == "max_steps" and llm.calls == 3 and len(tr["steps"]) == 3


def test_agent_rejects_unknown_action_and_recovers(vault, col, embedder):
    index_vault(vault, col, embedder)
    kb = actions.KB(vault, col, embedder, 4, 0.9)
    llm = ScriptedLLM([
        '{"action":"run_shell","args":{"cmd":"rm -rf /"}}',
        '{"action":"search_knowledge","args":{"query":"Rebase переписує історію"}}',
        '{"action":"finish","args":{"answer":"Rebase переписує історію [[Rebase#Ключові положення]]"}}',
    ])
    tr = loop.run_agent("rebase?", llm, kb, max_steps=5)
    assert tr["status"] == "finished"
    assert "error" in tr["steps"][0] and "невідома" in tr["steps"][0]["error"]
    good, bad = check_citations(tr["answer"], read_vault(vault))
    assert good == ["[[Rebase#Ключові положення]]"] and not bad


def test_citations_detect_fake_links(vault):
    good, bad = check_citations("[[Rebase]] [[Rebase#Вигаданий розділ]] [[Немає]]", read_vault(vault))
    assert good == ["[[Rebase]]"] and len(bad) == 2


def test_embedder_mismatch(tmp_path):
    import chromadb
    c = chromadb.PersistentClient(path=str(tmp_path / "c"))
    store.get_collection(c, "kb_test", "m1", 768)
    with pytest.raises(store.EmbedderMismatch):
        store.get_collection(c, "kb_test", "m1", 512)
