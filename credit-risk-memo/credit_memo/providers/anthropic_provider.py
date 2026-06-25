"""Anthropic (Claude) provider.

The SDK is imported lazily inside __init__ so that users who only want the
OpenAI path (or the mock) don't need the anthropic package installed.
"""

from __future__ import annotations

import os

from .base import LLMProvider

DEFAULT_MODEL = "claude-sonnet-4-5"


class AnthropicProvider(LLMProvider):
    name = "anthropic"

    def __init__(self, model: str | None = None, api_key: str | None = None):
        try:
            import anthropic  # noqa: F401
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "The 'anthropic' package is required for AnthropicProvider. "
                "Install it with: pip install anthropic"
            ) from exc

        self._model = model or os.getenv("ANTHROPIC_MODEL", DEFAULT_MODEL)
        key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. Export it or pass api_key=..."
            )
        self._client = anthropic.Anthropic(api_key=key)

    @property
    def model(self) -> str:
        return self._model

    def complete(self, system: str, user: str, max_tokens: int = 2000) -> str:
        resp = self._client.messages.create(
            model=self._model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        # Concatenate any text blocks in the response.
        parts = [block.text for block in resp.content if block.type == "text"]
        return "\n".join(parts).strip()
