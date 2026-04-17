"""
Google Gemini Generator — google-genai SDK.
Single Responsibility: text generation through Gemini API.
Open/Closed: implements IGenerator; adding another LLM requires a new class
  without changing this one.
"""
from __future__ import annotations

from google import genai
from google.genai import types

from rag.interfaces import IGenerator
from utils.logger import get_logger

SYSTEM_PROMPT = """You are a medical research assistant. Your task is to answer questions based SOLELY on the PubMed abstracts provided in the context.

Strict rules:
1. Use ONLY the information from the provided context. Do not use your own prior knowledge.
2. Cite every factual claim using the source number [Source N], the article title, or [PMID: XXXXX].
3. If the context does not contain enough information to answer, explicitly state: "The provided articles do not contain sufficient information to answer this question."
4. Answer in the same language as the question (Turkish question → Turkish answer, English question → English answer).
5. Be concise, accurate, and medically precise.
"""


class GeminiGenerator(IGenerator):

    def __init__(self, api_key: str, model_name: str) -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY is not set in .env")
        self._client = genai.Client(api_key=api_key)
        self._model_name = model_name
        self._log = get_logger(__name__)
        self._log.info("Gemini ready: %s", model_name)

    @property
    def model_name(self) -> str:
        return self._model_name

    def generate(self, query: str, context: str) -> str:
        prompt = f"Context:\n{context}\n\nQuestion: {query}"
        try:
            response = self._client.models.generate_content(
                model=self._model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0.1,   # low randomness for medical consistency
                ),
            )
            return response.text
        except Exception as exc:
            self._log.error("Gemini API error: %s", exc)
            raise
