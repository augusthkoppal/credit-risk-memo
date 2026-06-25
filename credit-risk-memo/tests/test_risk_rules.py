"""Tests for the deterministic risk-flagging rules."""

from credit_memo.models import Borrower, RatioSnapshot
from credit_memo.risk_rules import evaluate_flags, overall_signal
from tests.test_models import make_statement


def borrower_with(statement):
    return Borrower(
        legal_name="Test Co",
        industry="Widgets",
        naics_code="000000",
        years_in_business=5,
        requested_amount=100000,
        loan_purpose="test",
        requested_term_months=60,
        statements=[statement],
    )


def test_healthy_borrower_no_flags():
    # Strong: high coverage, low leverage, positive FCF, healthy margins
    s = make_statement(
        revenue=1000.0, cogs=500.0, operating_expenses=200.0,
        interest_expense=20.0, short_term_debt=50.0, long_term_debt=200.0,
        current_assets=800.0, current_liabilities=300.0, inventory=100.0,
        total_equity=900.0, cash_flow_from_operations=300.0, capital_expenditures=80.0,
    )
    b = borrower_with(s)
    ratios = RatioSnapshot.from_borrower(b)
    flags = evaluate_flags(b, ratios)
    assert flags == []
    assert overall_signal(flags) == "LOW"


def test_negative_equity_is_flagged():
    s = make_statement(total_equity=-100.0)
    b = borrower_with(s)
    ratios = RatioSnapshot.from_borrower(b)
    flags = evaluate_flags(b, ratios)
    assert any("insolvent" in f.lower() or "equity" in f.lower() for f in flags)


def test_low_dscr_is_flagged():
    # Tiny EBITDA vs large debt service
    s = make_statement(
        revenue=1000.0, cogs=950.0, operating_expenses=40.0,  # EBITDA = 10
        interest_expense=100.0, short_term_debt=400.0,
    )
    b = borrower_with(s)
    ratios = RatioSnapshot.from_borrower(b)
    flags = evaluate_flags(b, ratios)
    assert any("DSCR" in f for f in flags)


def test_negative_fcf_is_flagged():
    s = make_statement(cash_flow_from_operations=50.0, capital_expenditures=200.0)
    b = borrower_with(s)
    ratios = RatioSnapshot.from_borrower(b)
    flags = evaluate_flags(b, ratios)
    assert any("free cash flow" in f.lower() for f in flags)


def test_signal_escalates_with_flag_count():
    assert overall_signal([]) == "LOW"
    assert overall_signal(["a", "b"]) == "MODERATE"
    assert overall_signal(["a", "b", "c", "d"]) == "ELEVATED"
    assert overall_signal(["a", "b", "c", "d", "e"]) == "HIGH"
