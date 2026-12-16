"""Ембединги. Для документів і запитів задаються різні task_type."""
from __future__ import annotations
import hashlib
import math
import re
import time
from collections import deque


def _normalize(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


class GeminiEmbedder:
    # безкоштовний тариф: ~100 текстів на хвилину, тому тримаємо запас
    BATCH = 20
    PER_MINUTE = 90

    def __init__(self, api_key: str, model: str = "gemini-embedding-001", dim: int = 768,
                 sleep=time.sleep, clock=time.monotonic):
        from google import genai
        self.client = genai.Client(api_key=api_key)
        self.model = model
        self.dim = dim
        self._sleep, self._clock = sleep, clock
        self._sent: deque = deque()  # (час, кількість текстів) за останню хвилину

    def _throttle(self, n: int) -> None:
        while True:
            now = self._clock()
            while self._sent and now - self._sent[0][0] >= 60:
                self._sent.popleft()
            if sum(c for _, c in self._sent) + n <= self.PER_MINUTE:
                break
            self._sleep(max(0.5, 60 - (now - self._sent[0][0]) + 0.5))
        self._sent.append((self._clock(), n))

    def _call(self, texts: list[str], task_type: str):
        from google.genai import types
        for attempt in range(8):
            try:
                return self.client.models.embed_content(
                    model=self.model,
                    contents=texts,
                    config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=self.dim),
                )
            except Exception as e:  # 429 RESOURCE_EXHAUSTED: чекаємо і повторюємо
                msg = str(e)
                if "429" not in msg and "RESOURCE_EXHAUSTED" not in msg:
                    raise
                m = re.search(r"retry in ([\d.]+)s", msg)
                wait = float(m.group(1)) + 1 if m else 30.0
                print(f"  ліміт API, чекаю {wait:.0f} с (спроба {attempt + 1}/8)...", flush=True)
                self._sleep(wait)
        raise RuntimeError("Перевищено ліміт API після кількох повторів")

    def _embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.BATCH):
            batch = texts[i:i + self.BATCH]
            self._throttle(len(batch))
            res = self._call(batch, task_type)
            # при dim < 3072 вектори потрібно нормалізувати самостійно
            out.extend(_normalize(list(e.values)) for e in res.embeddings)
        return out

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "RETRIEVAL_QUERY")[0]


class FakeEmbedder:
    """Детермінований «мішок слів» для тестів: без мережі й ключів."""

    def __init__(self, dim: int = 64, model: str = "fake"):
        self.dim = dim
        self.model = model

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for w in re.findall(r"\w+", text.lower()):
            h = int(hashlib.md5(w.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0
        return _normalize(v)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


def make_embedder(cfg):
    return GeminiEmbedder(cfg.api_key, cfg.embed_model, cfg.embed_dim)
