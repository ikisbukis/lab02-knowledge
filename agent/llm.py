"""Обгортка над LLM. Інтерфейс: generate(system, messages) -> str.
messages: список {"role": "user"|"assistant", "content": "..."}."""
from __future__ import annotations
import re
import time


class GeminiLLM:
    def __init__(self, api_key: str, model: str):
        from google import genai
        self.client = genai.Client(api_key=api_key)
        self.model = model
        self.total_tokens = 0

    def _request(self, contents, config, retries: int = 6):
        """При 429 (ліміт за хвилину) або 503 чекає й повторює. Денний ліміт не чекаємо."""
        from google.genai import errors
        for attempt in range(1, retries + 1):
            try:
                return self.client.models.generate_content(model=self.model, contents=contents, config=config)
            except errors.APIError as e:
                if e.code not in (429, 503) or "PerDay" in str(e) or attempt == retries:
                    raise
                m = re.search(r"retry in ([\d.]+)s", str(e), re.I)
                wait = float(m.group(1)) + 2 if m else 30
                print(f"  API {e.code}: чекаю {wait:.0f} с (спроба {attempt}/{retries})", flush=True)
                time.sleep(wait)

    def generate(self, system: str, messages: list[dict]) -> str:
        from google.genai import types
        contents = [
            types.Content(role="user" if m["role"] == "user" else "model",
                          parts=[types.Part(text=m["content"])])
            for m in messages
        ]
        json_mode = "JSON" in system
        self.last_empty_reason = None
        # повтор з тим самим запитом і низькою температурою дає ту саму порожню відповідь,
        # тому з кожною спробою підвищуємо температуру, а в останній вимикаємо JSON-режим
        # (parse_action і так дістає JSON із тексту)
        for attempt, temp in enumerate((0.2, 0.7, 1.0), 1):
            cfg = dict(system_instruction=system, temperature=temp)
            if json_mode and attempt < 3:
                cfg["response_mime_type"] = "application/json"
            res = self._request(contents, types.GenerateContentConfig(**cfg))
            usage = getattr(res, "usage_metadata", None)
            if usage and getattr(usage, "total_token_count", None):
                self.total_tokens += usage.total_token_count
            if res.text:
                return res.text
            reason = res.candidates[0].finish_reason if res.candidates else res.prompt_feedback
            self.last_empty_reason = str(reason)
            print(f"  порожня відповідь: {reason} (спроба {attempt}/3)", flush=True)
        return ""
