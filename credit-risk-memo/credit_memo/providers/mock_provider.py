"""Mock provider — deterministic, no network, no API key.

This is what makes the test suite runnable in CI and lets a reviewer clone the
repo and see a full memo generated end-to-end without paying for tokens. It
echoes the computed ratios and flags back in a memo-shaped template so the
plumbing (parsing, formatting, file output) is exercised for real.
"""

from __future__ import annotations

import json

from .base import LLMProvider


class MockProvider(LLMProvider):
    name = "mock"

    def __init__(self, model: str | None = None, **_ignored):
        self._model = model or "mock-deterministic-v1"

    @property
    def model(self) -> str:
        return self._model

    def complete(self, system: str, user: str, max_tokens: int = 2000) -> str:
        # The orchestrator embeds a JSON context block in the user prompt
        # delimited by <context> ... </context>. We parse it back out so the
        # mock memo reflects the real numbers rather than static lorem ipsum.
        ctx = _extract_context(user)
        ratios = ctx.get("ratios", {})
        flags = ctx.get("flags", [])
        name = ctx.get("borrower_name", "the borrower")
        signal = ctx.get("signal", "UNKNOWN")

        flag_lines = (
            "\n".join(f"- {f}" for f in flags) if flags else "- None identified."
        )

        dscr = ratios.get("dscr", 0.0)
        rec = (
            "Decline / restructure"
            if signal in ("HIGH", "ELEVATED")
            else "Approve with standard covenants"
        )

        return f"""## Credit Risk Memo — {name}

### 1. Executive Summary
This memo evaluates a financing request from {name}. Based on the computed
financial profile, the overall risk signal is **{signal}**. The debt service
coverage ratio stands at {dscr:.2f}x. See detailed analysis below.

### 2. Financial Analysis
Key ratios for the latest reporting period:
- Gross margin: {ratios.get('gross_margin', 0):.1%}
- Operating margin: {ratios.get('operating_margin', 0):.1%}
- Current ratio: {ratios.get('current_ratio', 0):.2f}
- Debt/EBITDA: {ratios.get('debt_to_ebitda', 0):.2f}x
- Interest coverage: {ratios.get('interest_coverage', 0):.2f}x

### 3. Risk Flags
{flag_lines}

### 4. Recommendation
**{rec}.** This is a deterministic mock recommendation generated without an LLM
for testing purposes. Replace the provider with 'anthropic' or 'openai' for a
substantive narrative.

RECOMMENDATION_SIGNAL: {signal}
"""


def _extract_context(user_prompt: str) -> dict:
    start = user_prompt.find("<context>")
    end = user_prompt.find("</context>")
    if start == -1 or end == -1:
        return {}
    blob = user_prompt[start + len("<context>") : end].strip()
    try:
        return json.loads(blob)
    except json.JSONDecodeError:
        return {}
