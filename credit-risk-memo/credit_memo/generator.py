"""Orchestration: tie together ratios, rules, retrieval, and the LLM.

This is the public entry point most callers use:

    from credit_memo.generator import generate_memo
    memo = generate_memo(borrower, provider_name="mock")
"""

from __future__ import annotations

import re

from .models import Borrower, RatioSnapshot, CreditMemo
from .risk_rules import evaluate_flags, overall_signal
from .retrieval import ReferenceRetriever
from .prompts import SYSTEM_PROMPT, build_user_prompt
from .providers import get_provider


_SIGNAL_RE = re.compile(r"RECOMMENDATION_SIGNAL:\s*(LOW|MODERATE|ELEVATED|HIGH)")


def generate_memo(
    borrower: Borrower,
    provider_name: str = "mock",
    reference_folder: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    max_tokens: int = 2500,
) -> CreditMemo:
    """Generate a full credit memo for a borrower.

    Steps:
      1. Compute deterministic ratios.
      2. Apply rule-based risk flags.
      3. Retrieve relevant policy excerpts (RAG).
      4. Build the prompt and call the chosen LLM provider.
      5. Parse the recommendation signal and package the result.
    """
    # 1. Ratios
    ratios = RatioSnapshot.from_borrower(borrower)

    # 2. Deterministic flags
    flags = evaluate_flags(borrower, ratios)
    signal = overall_signal(flags)

    # 3. Retrieval
    policy_chunks = []
    if reference_folder:
        retriever = ReferenceRetriever.from_folder(reference_folder)
        query = (
            f"{borrower.industry} {borrower.loan_purpose} "
            f"leverage liquidity debt service covenant "
            + " ".join(flags)
        )
        policy_chunks = retriever.retrieve(query, k=3)

    # 4. Prompt + LLM call
    provider = get_provider(provider_name, model=model, api_key=api_key)
    user_prompt = build_user_prompt(borrower, ratios, flags, signal, policy_chunks)
    memo_md = provider.complete(SYSTEM_PROMPT, user_prompt, max_tokens=max_tokens)

    # 5. Parse recommendation signal back out (fall back to heuristic)
    match = _SIGNAL_RE.search(memo_md)
    recommendation = match.group(1) if match else signal

    return CreditMemo(
        borrower_name=borrower.legal_name,
        provider_used=provider.name,
        model_used=provider.model,
        ratios=ratios,
        memo_markdown=memo_md,
        flagged_risks=flags,
        recommendation=recommendation,
    )
