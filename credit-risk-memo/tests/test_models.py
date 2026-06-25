"""Tests for the deterministic financial math in models.py.

These are the most important tests in the repo: the LLM narrative can vary, but
the arithmetic must be exactly right and never silently wrong.
"""

import math

import pytest

from credit_memo.models import FinancialStatement, Borrower, RatioSnapshot


def make_statement(**overrides):
    base = dict(
        period_label="FY2023",
        revenue=1000.0,
        cogs=600.0,
        operating_expenses=200.0,
        interest_expense=50.0,
        net_income=100.0,
        total_assets=2000.0,
        current_assets=800.0,
        cash=300.0,
        accounts_receivable=300.0,
        inventory=200.0,
        total_liabilities=1200.0,
        current_liabilities=400.0,
        short_term_debt=100.0,
        long_term_debt=500.0,
        total_equity=800.0,
        cash_flow_from_operations=250.0,
        capital_expenditures=80.0,
    )
    base.update(overrides)
    return FinancialStatement(**base)


def test_ebitda_and_margins():
    s = make_statement()
    assert s.ebitda == pytest.approx(200.0)  # 1000 - 600 - 200
    assert s.gross_margin == pytest.approx(0.40)  # (1000-600)/1000
    assert s.operating_margin == pytest.approx(0.20)
    assert s.net_margin == pytest.approx(0.10)


def test_liquidity_ratios():
    s = make_statement()
    assert s.current_ratio == pytest.approx(2.0)  # 800/400
    assert s.quick_ratio == pytest.approx(1.5)  # (800-200)/400


def test_leverage_ratios():
    s = make_statement()
    assert s.total_debt == pytest.approx(600.0)  # 100 + 500
    assert s.debt_to_equity == pytest.approx(0.75)  # 600/800
    assert s.debt_to_ebitda == pytest.approx(3.0)  # 600/200
    assert s.interest_coverage == pytest.approx(4.0)  # 200/50


def test_dscr_and_fcf():
    s = make_statement()
    # DSCR = EBITDA / (interest + short_term_debt) = 200 / (50 + 100)
    assert s.dscr == pytest.approx(200.0 / 150.0)
    assert s.free_cash_flow == pytest.approx(170.0)  # 250 - 80


def test_safe_div_on_zero_denominator():
    # Zero interest expense should not raise; coverage returns 0.0
    s = make_statement(interest_expense=0.0)
    assert s.interest_coverage == 0.0


def test_negative_equity_debt_to_equity():
    s = make_statement(total_equity=0.0)
    # Guarded division returns 0.0 rather than dividing by zero
    assert s.debt_to_equity == 0.0


def test_revenue_cagr():
    b = Borrower(
        legal_name="Test Co",
        industry="Widgets",
        naics_code="000000",
        years_in_business=5,
        requested_amount=100000,
        loan_purpose="test",
        requested_term_months=60,
        statements=[
            make_statement(period_label="FY2021", revenue=1000.0),
            make_statement(period_label="FY2022", revenue=1100.0),
            make_statement(period_label="FY2023", revenue=1210.0),
        ],
    )
    # 1000 -> 1210 over 2 periods = 10% CAGR
    assert b.revenue_cagr() == pytest.approx(0.10, abs=1e-6)


def test_revenue_cagr_insufficient_data():
    b = Borrower(
        legal_name="Test Co",
        industry="Widgets",
        naics_code="000000",
        years_in_business=1,
        requested_amount=100000,
        loan_purpose="test",
        requested_term_months=60,
        statements=[make_statement()],
    )
    assert b.revenue_cagr() is None


def test_ratio_snapshot_from_borrower_uses_latest():
    b = Borrower(
        legal_name="Test Co",
        industry="Widgets",
        naics_code="000000",
        years_in_business=5,
        requested_amount=100000,
        loan_purpose="test",
        requested_term_months=60,
        statements=[
            make_statement(period_label="FY2022", revenue=1000.0),
            make_statement(period_label="FY2023", revenue=2000.0),
        ],
    )
    snap = RatioSnapshot.from_borrower(b)
    assert snap.period == "FY2023"
