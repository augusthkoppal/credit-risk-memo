"""Deterministic risk-flagging rules.

These run BEFORE the LLM and produce hard, explainable flags from the numbers.
Keeping this separate from the LLM means the risk signals are reproducible and
auditable — a regulator can read this file and know exactly what triggers a flag.
The LLM is then asked to incorporate, contextualize, and weight these flags, not
invent them from scratch.
"""

from __future__ import annotations

from .models import Borrower, RatioSnapshot


# Thresholds are illustrative commercial-lending defaults. In a real deployment
# these would be policy-driven and institution-specific.
THRESHOLDS = {
    "min_dscr": 1.25,
    "min_current_ratio": 1.0,
    "min_interest_coverage": 2.0,
    "max_debt_to_ebitda": 4.0,
    "max_debt_to_equity": 3.0,
    "min_gross_margin": 0.15,
}


def evaluate_flags(borrower: Borrower, ratios: RatioSnapshot) -> list[str]:
    """Return a list of human-readable risk flags derived purely from numbers."""
    flags: list[str] = []
    t = THRESHOLDS

    if ratios.dscr < t["min_dscr"]:
        flags.append(
            f"DSCR of {ratios.dscr:.2f}x is below the {t['min_dscr']:.2f}x "
            f"policy minimum — cash flow may not comfortably cover debt service."
        )

    if ratios.current_ratio < t["min_current_ratio"]:
        flags.append(
            f"Current ratio of {ratios.current_ratio:.2f} is below 1.0 — "
            f"short-term liabilities exceed short-term assets (liquidity risk)."
        )

    if ratios.interest_coverage < t["min_interest_coverage"]:
        flags.append(
            f"Interest coverage of {ratios.interest_coverage:.2f}x is thin "
            f"(below {t['min_interest_coverage']:.2f}x)."
        )

    if ratios.debt_to_ebitda > t["max_debt_to_ebitda"]:
        flags.append(
            f"Leverage is high: Debt/EBITDA of {ratios.debt_to_ebitda:.2f}x "
            f"exceeds the {t['max_debt_to_ebitda']:.2f}x ceiling."
        )

    if ratios.debt_to_equity > t["max_debt_to_equity"]:
        flags.append(
            f"Debt/Equity of {ratios.debt_to_equity:.2f}x exceeds "
            f"{t['max_debt_to_equity']:.2f}x — balance sheet is heavily levered."
        )

    if ratios.gross_margin < t["min_gross_margin"]:
        flags.append(
            f"Gross margin of {ratios.gross_margin:.1%} is below "
            f"{t['min_gross_margin']:.0%} — limited cushion to absorb cost shocks."
        )

    # Equity / solvency
    if borrower.latest.total_equity <= 0:
        flags.append(
            "Negative or zero book equity — the firm is balance-sheet insolvent "
            "on a book basis; requires close scrutiny."
        )

    # Trend-based: revenue contraction
    cagr = ratios.revenue_cagr
    if cagr is not None and cagr < 0:
        flags.append(
            f"Revenue is contracting (CAGR {cagr:.1%} across provided periods)."
        )

    # Free cash flow
    if ratios.free_cash_flow < 0:
        flags.append(
            f"Negative free cash flow (${ratios.free_cash_flow:,.0f}) in the "
            f"latest period — operations are not self-funding after capex."
        )

    return flags


def overall_signal(flags: list[str]) -> str:
    """A coarse signal label based on flag count. Purely heuristic."""
    n = len(flags)
    if n == 0:
        return "LOW"
    if n <= 2:
        return "MODERATE"
    if n <= 4:
        return "ELEVATED"
    return "HIGH"
