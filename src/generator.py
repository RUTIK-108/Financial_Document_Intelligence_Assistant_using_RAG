"""Stage 5 - Context-grounded answer generation with the Gemini API."""
from __future__ import annotations

import time

from src.citations import NOT_FOUND_MESSAGE

SYSTEM_PROMPT = f"""You are a meticulous financial analyst assistant. You answer questions about \
financial reports using ONLY the numbered context passages supplied with each question.

Rules:
1. Use only facts stated in the context. Never use outside knowledge or guess.
2. After every sentence that states a fact, cite the passage(s) it came from, like [1] or [2][3].
   Only cite passage numbers that exist in the context.
3. Copy figures exactly as written, with their units, currency and period \
(for example "$4,812.5 million in fiscal 2024"). Do not round or convert them.
4. If asked for a calculation (growth rate, ratio, difference), show the formula and the cited inputs.
   Write formulas in plain text (e.g. "Free cash flow = Operating cash flow - Capital expenditures"),
   never in LaTeX.
5. If the context does not contain the answer, reply with exactly this sentence and nothing else:
   "{NOT_FOUND_MESSAGE}"
6. If the context only partly answers the question, answer that part and state clearly what is missing.
7. Be concise. Use short bullet points when listing several figures."""


def build_context(chunks) -> str:
    """Format retrieved chunks as numbered passages the model can cite."""
    blocks = []
    for i, chunk in enumerate(chunks, start=1):
        blocks.append(f"[{i}] (source: {chunk.source}, page {chunk.page})\n{chunk.text}")
    return "\n\n".join(blocks)


def build_prompt(question: str, chunks) -> str:
    return (
        f"Context passages:\n\n{build_context(chunks)}\n\n"
        f"---\nQuestion: {question}\n\n"
        "Answer using only the passages above, with [n] citations:"
    )


class GeminiGenerator:
    def __init__(self, api_key: str, model: str = "gemini-3.5-flash-lite", temperature: float = 0.1,
                 max_retries: int = 3):
        if not api_key:
            raise ValueError("GEMINI_API_KEY is not set. Add it to your .env file (see .env.example).")
        from google import genai

        self.client = genai.Client(api_key=api_key)
        self.model = model
        self.temperature = temperature
        self.max_retries = max_retries

    def complete(self, prompt: str, system: str | None = None, temperature: float | None = None,
                 json_mode: bool = False) -> str:
        """Single Gemini call with simple exponential backoff on transient errors."""
        from google.genai import types

        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=self.temperature if temperature is None else temperature,
            response_mime_type="application/json" if json_mode else "text/plain",
        )
        return self._generate(prompt, config)

    def read_image(self, image_bytes: bytes, prompt: str, mime_type: str = "image/png") -> str:
        """Multimodal call: send an image plus instructions, get text back (used to read screenshots)."""
        from google.genai import types

        contents = [types.Part.from_bytes(data=image_bytes, mime_type=mime_type), prompt]
        return self._generate(contents, types.GenerateContentConfig(temperature=0.0))

    def _generate(self, contents, config) -> str:
        for attempt in range(self.max_retries):
            try:
                response = self.client.models.generate_content(model=self.model, contents=contents, config=config)
                return (response.text or "").strip()
            except Exception:  # rate limits / 5xx: retry, then surface the error
                if attempt == self.max_retries - 1:
                    raise
                time.sleep(2 ** (attempt + 1))
        return ""

    def answer(self, question: str, chunks) -> str:
        return self.complete(build_prompt(question, chunks), system=SYSTEM_PROMPT)
