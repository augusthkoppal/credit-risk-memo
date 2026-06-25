# Architecture & Design Decisions

This document explains *why* the project is structured the way it is. The design
choices are deliberately oriented around the constraints of **regulated financial
services**, where explainability and auditability matter as much as output quality.

## Core principle: the LLM does not do the math

The single most important design decision is the separation between:

1. **Deterministic computation** (`models.py`, `risk_rules.py`) — all financial
   ratios and risk flags are computed in plain, unit-tested Python.
2. **LLM narrative** (`providers/`, `prompts.py`) — the model receives those
   computed facts as authoritative grounding and produces the qualitative memo.

Why this matters: an LLM asked to "compute the DSCR and write a memo" can produce a
fluent memo with a subtly wrong DSCR, and you may not catch it. By computing the
number deterministically and instructing the model to treat it as authoritative, the
arithmetic is reproducible and reviewable, and the model's job is reduced to the thing
it is actually good at — synthesis and explanation.

This mirrors how a real analyst works: the spreadsheet computes the ratios; the analyst
writes the narrative.

## Provider abstraction

`providers/base.py` defines a one-method interface (`complete(system, user)`). No part
of the codebase imports `anthropic` or `openai` directly. Consequences:

- Swapping providers is a config change (`--provider anthropic` ↔ `--provider openai`).
- SDKs are imported **lazily**, so a user who only wants one provider doesn't need the
  other installed.
- The **mock provider** implements the same interface, which is what allows the entire
  pipeline — including file I/O, parsing, and formatting — to be tested in CI with no
  API key and no network.

## Retrieval (RAG)

`retrieval.py` is a deliberately simple keyword/TF-IDF retriever over a folder of
policy documents. It is **not** a production vector store, and that's intentional:

- It runs anywhere with zero dependencies (stdlib only).
- Its `retrieve(query, k)` signature mirrors what a real vector store (FAISS, Pinecone,
  Azure AI Search) exposes, so upgrading later is a drop-in replacement, not a rewrite.

In a production deployment you would replace the body of `ReferenceRetriever` with
embeddings + a vector index, swap the policy corpus for the institution's real credit
policy, and keep everything downstream unchanged.

## Grounding via a structured context block

`prompts.py` embeds a small machine-readable JSON block (`<context>…</context>`) inside
the user prompt containing the computed ratios, flags, and signal. This serves two
purposes:

- For **live providers**, it gives the model clean structured grounding alongside the
  prose prompt.
- For the **mock provider**, it lets the mock reflect the *real* computed numbers back
  into a memo-shaped template, so the offline path exercises real data rather than
  static placeholder text.

## Recommendation signal round-trip

The deterministic engine produces a heuristic signal (`LOW`…`HIGH`) from flag count.
The model is asked to emit a final `RECOMMENDATION_SIGNAL:` line, which the orchestrator
parses back out. If the model omits it, the code falls back to the deterministic signal.
This gives a structured, machine-readable verdict on top of the prose memo while keeping
a safe default.

## Documented financial simplifications

For a demo, a few ratio definitions are simplified, and these are documented inline in
`models.py`:

- **EBITDA** is reconstructed as revenue − COGS − operating expenses (no separately
  provided D&A to add back).
- **DSCR** uses interest expense + short-term debt as a proxy for total debt service
  (true current portion of long-term debt isn't separately modeled).
- **Safe division** returns `0.0` on a zero/negative denominator (common with zero
  interest expense or negative equity) and lets the rule layer flag the underlying
  condition, rather than raising.

In production these would be replaced with precise, policy-defined formulas fed by a
fuller chart of accounts.

## Testing strategy

- **`test_models.py`** — the highest-value tests. Every ratio is checked against a
  hand-computed expected value. This is the surface where a silent bug would be most
  damaging.
- **`test_risk_rules.py`** — verifies that each policy threshold fires (and doesn't
  fire) on the right inputs.
- **`test_generation.py`** — end-to-end through the mock provider, plus a guarantee
  that every bundled sample file loads and runs.
