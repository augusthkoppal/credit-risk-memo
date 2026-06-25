"""Prompt construction for the credit memo.

Kept in its own module so prompts can be reviewed, version-controlled, and
tested independently of the orchestration logic.
"""

from __future__ import annotations

import json

from .models import Borrower, RatioSnapshot
from .retrieval import Chunk


SYSTEM_PROMPT = """You are a senior commercial credit analyst at a regulated \
bank. You write disciplined, evidence-based credit risk memos for the loan \
committee.

Rules you must follow:
- Ground every quantitative claim in the figures provided. Do not invent numbers.
- Treat the pre-computed financial ratios and risk flags as authoritative inputs. \
You may interpret and weight them, but do not contradict the arithmetic.
- Where the provided policy excerpts are relevant, reference them explicitly.
- Be balanced: state both strengths and weaknesses. Avoid hype.
- If the data is insufficient to judge something, say so plainly.
- End with a clear recommendation line in the exact format: \
RECOMMENDATION_SIGNAL: <LOW|MODERATE|ELEVATED|HIGH>

Output a well-structured Markdown memo with these sections:
1. Executive Summary
2. Borrower & Request Overview
3. Financial Analysis (profitability, liquidity, leverage, cash flow)
4. Qualitative & Market Assessment
5. Risk Flags & Mitigants
6. Recommendation
"""


def build_user_prompt(
    borrower: Borrower,
    ratios: RatioSnapshot,
    flags: list[str],
    signal: str,
    policy_chunks: list[Chunk],
) -> str:
    """Assemble the user prompt, embedding a machine-readable context block.

    The <context> JSON block lets the mock provider reflect real numbers; live
    providers simply read it as structured grounding data.
    """

    context = {
        "borrower_name": borrower.legal_name,
        "signal": signal,
        "ratios": ratios.to_dict(),
        "flags": flags,
    }

    policy_text = "\n\n".join(
        f"[{c.source}] {c.text}" for c in policy_chunks
    ) or "No policy excerpts retrieved."

    statements_table = _format_statements(borrower)

    return f"""Generate a credit risk memo for the following request.

## Borrower
- Legal name: {borrower.legal_name}
- Industry: {borrower.industry} (NAICS {borrower.naics_code})
- Years in business: {borrower.years_in_business}
- Requested amount: ${borrower.requested_amount:,.0f}
- Purpose: {borrower.loan_purpose}
- Requested term: {borrower.requested_term_months} months

## Financial statements (USD)
{statements_table}

## Pre-computed ratios (latest period: {ratios.period})
{_format_ratios(ratios)}

## Deterministic risk flags (authoritative)
{_format_flags(flags)}

Overall heuristic risk signal: {signal}

## Management narrative (borrower-provided, unverified)
{borrower.management_narrative or "(none provided)"}

## Market position (borrower-provided)
{borrower.market_position or "(none provided)"}

## Known risks (borrower-provided)
{borrower.known_risks or "(none provided)"}

## Relevant lending policy excerpts (retrieved)
{policy_text}

## Machine-readable context (for grounding — do not echo verbatim)
<context>
{json.dumps(context)}
</context>

Write the full memo now.
"""


def _format_statements(borrower: Borrower) -> str:
    lines = []
    for s in borrower.statements:
        lines.append(
            f"- {s.period_label}: Revenue ${s.revenue:,.0f}, "
            f"EBITDA ${s.ebitda:,.0f}, Net income ${s.net_income:,.0f}, "
            f"Total debt ${s.total_debt:,.0f}, Equity ${s.total_equity:,.0f}, "
            f"CFO ${s.cash_flow_from_operations:,.0f}, Capex ${s.capital_expenditures:,.0f}"
        )
    return "\n".join(lines)


def _format_ratios(r: RatioSnapshot) -> str:
    cagr = f"{r.revenue_cagr:.1%}" if r.revenue_cagr is not None else "n/a"
    return (
        f"- Gross margin: {r.gross_margin:.1%}\n"
        f"- Operating margin: {r.operating_margin:.1%}\n"
        f"- Net margin: {r.net_margin:.1%}\n"
        f"- Current ratio: {r.current_ratio:.2f}\n"
        f"- Quick ratio: {r.quick_ratio:.2f}\n"
        f"- Debt/Equity: {r.debt_to_equity:.2f}x\n"
        f"- Debt/EBITDA: {r.debt_to_ebitda:.2f}x\n"
        f"- Interest coverage: {r.interest_coverage:.2f}x\n"
        f"- DSCR: {r.dscr:.2f}x\n"
        f"- Free cash flow: ${r.free_cash_flow:,.0f}\n"
        f"- Revenue CAGR: {cagr}"
    )


def _format_flags(flags: list[str]) -> str:
    if not flags:
        return "- None triggered."
    return "\n".join(f"- {f}" for f in flags)
