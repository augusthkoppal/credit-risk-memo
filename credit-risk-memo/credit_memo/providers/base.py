"""LLM provider abstraction.

Defines a minimal interface so the rest of the codebase never imports a vendor
SDK directly. Swapping Anthropic <-> OpenAI is a one-line config change.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class LLMProvider(ABC):
    """Minimal text-completion interface."""

    name: str = "base"

    @property
    @abstractmethod
    def model(self) -> str:
        """The model identifier in use."""
        ...

    @abstractmethod
    def complete(self, system: str, user: str, max_tokens: int = 2000) -> str:
        """Return the model's text response to a system + user prompt."""
        ...


def get_provider(name: str, **kwargs) -> LLMProvider:
    """Factory: return a provider instance by name ('anthropic' or 'openai')."""
    name = name.lower().strip()
    if name == "anthropic":
        from .anthropic_provider import AnthropicProvider
        return AnthropicProvider(**kwargs)
    if name == "openai":
        from .openai_provider import OpenAIProvider
        return OpenAIProvider(**kwargs)
    if name == "mock":
        from .mock_provider import MockProvider
        return MockProvider(**kwargs)
    raise ValueError(
        f"Unknown provider '{name}'. Choose 'anthropic', 'openai', or 'mock'."
    )
