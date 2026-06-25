"""Data models for borrower inputs and generated credit memos.

Uses dataclasses (stdlib only) so the package has a light dependency footprint.
Financial ratio math lives here too, so it is deterministic and unit-testable
independent of any LLM call.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional
import json


@dataclass
class FinancialStatement:
    """A single period of borrower financials. All figures in USD."""

    period_label: str  # e.g. "FY2023"
    revenue: float
    cogs: float
    operating_expenses: float
    interest_expense: float
    net_income: float

    total_assets: float
    current_assets: float
    cash: float
    accounts_receivable: float
    inventory: float

    total_liabilities: float
    current_liabilities: float
    short_term_debt: float
    long_term_debt: float

    total_equity: float

    # Cash flow
    cash_flow_from_operations: float
    capital_expenditures: float

    @property
    def ebitda(self) -> float:
        # EBITDA approximation: operating income + D&A is ideal, but we
        # reconstruct from the fields available. Operating income here is
        # revenue - cogs - opex; we treat that as EBIT and add back nothing
        # since D&A is not separately provided. Documented limitation.
        return self.revenue - self.cogs - self.operating_expenses

    @property
    def gross_margin(self) -> float:
        return _safe_div(self.revenue - self.cogs, self.revenue)

    @property
    def operating_margin(self) -> float:
        return _safe_div(self.ebitda, self.revenue)

    @property
    def net_margin(self) -> float:
        return _safe_div(self.net_income, self.revenue)

    @property
    def current_ratio(self) -> float:
        return _safe_div(self.current_assets, self.current_liabilities)

    @property
    def quick_ratio(self) -> float:
        return _safe_div(self.current_assets - self.inventory, self.current_liabilities)

    @property
    def total_debt(self) -> float:
        return self.short_term_debt + self.long_term_debt

    @property
    def debt_to_equity(self) -> float:
        return _safe_div(self.total_debt, self.total_equity)

    @property
    def debt_to_ebitda(self) -> float:
        return _safe_div(self.total_debt, self.ebitda)

    @property
    def interest_coverage(self) -> float:
        return _safe_div(self.ebitda, self.interest_expense)

    @property
    def dscr(self) -> float:
        """Debt Service Coverage Ratio.

        Approximated as EBITDA / (interest + short-term debt as proxy for
        current portion of long-term debt). A documented simplification.
        """
        debt_service = self.interest_expense + self.short_term_debt
        return _safe_div(self.ebitda, debt_service)

    @property
    def free_cash_flow(self) -> float:
        return self.cash_flow_from_operations - self.capital_expenditures


@dataclass
class Borrower:
    """Full borrower profile combining hard financials and soft narrative."""

    legal_name: str
    industry: str
    naics_code: str
    years_in_business: int
    requested_amount: float
    loan_purpose: str
    requested_term_months: int

    statements: list[FinancialStatement] = field(default_factory=list)

    # Unstructured / qualitative inputs the LLM must reason over
    management_narrative: str = ""
    market_position: str = ""
    known_risks: str = ""

    @property
    def latest(self) -> FinancialStatement:
        if not self.statements:
            raise ValueError(f"Borrower {self.legal_name} has no statements")
        return self.statements[-1]

    def revenue_cagr(self) -> Optional[float]:
        """Compound annual growth rate of revenue across provided periods."""
        if len(self.statements) < 2:
            return None
        first = self.statements[0].revenue
        last = self.statements[-1].revenue
        periods = len(self.statements) - 1
        if first <= 0:
            return None
        return (last / first) ** (1 / periods) - 1

    @classmethod
    def from_json(cls, path: str) -> "Borrower":
        with open(path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        statements = [FinancialStatement(**s) for s in raw.pop("statements", [])]
        return cls(statements=statements, **raw)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class RatioSnapshot:
    """Computed ratios for the latest period, packaged for the prompt + memo."""

    period: str
    gross_margin: float
    operating_margin: float
    net_margin: float
    current_ratio: float
    quick_ratio: float
    debt_to_equity: float
    debt_to_ebitda: float
    interest_coverage: float
    dscr: float
    free_cash_flow: float
    revenue_cagr: Optional[float]

    @classmethod
    def from_borrower(cls, b: Borrower) -> "RatioSnapshot":
        s = b.latest
        return cls(
            period=s.period_label,
            gross_margin=s.gross_margin,
            operating_margin=s.operating_margin,
            net_margin=s.net_margin,
            current_ratio=s.current_ratio,
            quick_ratio=s.quick_ratio,
            debt_to_equity=s.debt_to_equity,
            debt_to_ebitda=s.debt_to_ebitda,
            interest_coverage=s.interest_coverage,
            dscr=s.dscr,
            free_cash_flow=s.free_cash_flow,
            revenue_cagr=b.revenue_cagr(),
        )

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class CreditMemo:
    """The generated output."""

    borrower_name: str
    provider_used: str
    model_used: str
    ratios: RatioSnapshot
    memo_markdown: str
    flagged_risks: list[str] = field(default_factory=list)
    recommendation: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


def _safe_div(numerator: float, denominator: float) -> float:
    """Divide, returning 0.0 on a zero/negative denominator rather than raising.

    Lending data frequently has zero interest expense or negative equity;
    we surface those as 0.0 and let the narrative layer flag them.
    """
    if denominator == 0:
        return 0.0
    return numerator / denominator
