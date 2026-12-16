from eval.eval_retrieval import evaluate
from kb.indexer import index_vault


def test_hit_mrr_and_calibration(vault, col, embedder):
    index_vault(vault, col, embedder)
    items = [
        {"query": "Rebase переписує історію гілки", "expected": ["Команди/Rebase.md"]},
        {"query": "малі pull request переглядаються швидше", "expected": ["Код-рев'ю/Pull Request.md"]},
        {"query": "рецепт борщу з буряком", "expected": []},
    ]
    res = evaluate(col, embedder, items, k=4)
    assert res["hit"] == 1.0 and res["mrr"] == 1.0
    assert res["n_in"] == 2 and res["n_out"] == 1
    c = {x["threshold"]: x for x in res["calibration"]}
    assert c[0.5]["false_accept"] == 0 and c[0.5]["false_reject"] == 0
    assert c[0.6]["false_accept"] == 1  # на великому порозі «чужий» запит уже проходить
