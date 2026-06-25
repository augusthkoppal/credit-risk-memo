# Credit Risk Memo Generator

An LLM-powered tool that ingests structured borrower financials plus unstructured
narrative, computes a deterministic financial profile, retrieves relevant lending
policy, and generates a standardized **commercial credit risk memo** for loan-committee
review.

Built to be **provider-agnostic** — the same pipeline runs on **Anthropic (Claude)**
or **OpenAI (GPT)** with a one-line change, and ships with an offline **mock provider**
so you can clone, test, and see a full memo generated end-to-end with **no API key**.

> **Why this design?** In regulated lending, you cannot let an LLM invent the numbers.
> This project keeps all financial arithmetic and risk-flagging in deterministic,
> unit-tested Python (`models.py`, `risk_rules.py`). The LLM is given those computed
> facts as authoritative grounding and is asked to *interpret and narrate* them, not
> to do the math. That separation is what makes the output auditable.

---

## Architecture

```
                 ┌──────────────────────┐
  Borrower JSON  │   models.py          │  deterministic ratios
  (financials +  │   (ratio math)       │  (EBITDA, DSCR, leverage…)
   narrative)    └──────────┬───────────┘
                            │
                 ┌──────────▼───────────┐
                 │   risk_rules.py      │  hard, explainable risk flags
                 │   (policy thresholds)│  + overall signal
                 └──────────┬───────────┘
                            │
                 ┌──────────▼───────────┐
   reference/    │   retrieval.py       │  RAG: pull relevant policy
   policy docs ─▶│   (keyword TF-IDF)   │  excerpts into the prompt
                 └──────────┬───────────┘
                            │
                 ┌──────────▼───────────┐
                 │   prompts.py         │  grounded prompt assembly
                 └──────────┬───────────┘
                            │
                 ┌──────────▼───────────┐      ┌─────────────────────┐
                 │   generator.py       │─────▶│  providers/          │
                 │   (orchestration)    │      │  anthropic | openai  │
                 └──────────┬───────────┘      │  | mock              │
                            │                  └─────────────────────┘
                 ┌──────────▼───────────┐
                 │   CreditMemo         │  Markdown memo + structured result
                 └──────────────────────┘
```

See [`docs/architecture.md`](docs/architecture.md) for a deeper walkthrough.

---

## Quickstart

No API key needed — the default `mock` provider runs offline:

```bash
git clone <your-repo-url> credit-risk-memo
cd credit-risk-memo

# Generate a memo for the bundled distressed-retailer sample
python -m credit_memo.cli \
  --borrower data/sample_borrowers/distressed_retailer.json \
  --provider mock
```

You'll see a full memo printed, with a deterministic risk signal of `HIGH` driven
by six rule-based flags (negative DSCR, sub-1.0 current ratio, contracting revenue,
negative free cash flow, etc.).

### Run against a real LLM

```bash
pip install anthropic            # or: pip install openai

export ANTHROPIC_API_KEY=sk-ant-...     # or OPENAI_API_KEY=sk-...

python -m credit_memo.cli \
  --borrower data/sample_borrowers/borderline_saas.json \
  --provider anthropic \
  --out memo.md
```

Switch providers by changing `--provider anthropic` to `--provider openai`. Nothing
else changes — the rest of the pipeline is identical.

---

## Library usage

```python
from credit_memo.models import Borrower
from credit_memo.generator import generate_memo

borrower = Borrower.from_json("data/sample_borrowers/healthy_manufacturer.json")

memo = generate_memo(
    borrower,
    provider_name="anthropic",            # "openai" | "mock"
    reference_folder="data/reference_docs",
)

print(memo.memo_markdown)
print(memo.recommendation)                # LOW | MODERATE | ELEVATED | HIGH
print(memo.flagged_risks)                 # deterministic flags
```

---

## What's in the box

| Path | Purpose |
|------|---------|
| `credit_memo/models.py` | Borrower/statement dataclasses + all financial ratio math |
| `credit_memo/risk_rules.py` | Deterministic, policy-driven risk flags |
| `credit_memo/retrieval.py` | Lightweight RAG over reference/policy docs (stdlib only) |
| `credit_memo/prompts.py` | Versioned, reviewable prompt templates |
| `credit_memo/generator.py` | Orchestration entry point (`generate_memo`) |
| `credit_memo/providers/` | Switchable Anthropic / OpenAI / mock backends |
| `credit_memo/cli.py` | Command-line interface |
| `data/sample_borrowers/` | Three realistic borrowers: healthy, distressed, borderline |
| `data/reference_docs/` | Illustrative lending-policy corpus for retrieval |
| `examples/` | Pre-generated memos + structured JSON for each sample |
| `tests/` | Unit + end-to-end tests (19 tests) |

---

## Sample borrowers

The repo includes three deliberately contrasting profiles so the risk engine's
behavior is easy to see:

- **`healthy_manufacturer.json`** — Meridian Precision Components. Growing revenue,
  strong coverage, low leverage. Expected signal: **LOW**.
- **`distressed_retailer.json`** — BlueHarbor Retail Group. Declining sales, negative
  net income, thin equity, negative cash flow. Expected signal: **HIGH**.
- **`borderline_saas.json`** — Cascade SaaS Logistics. High-growth, high-margin, but
  pre-profit and burning cash. Designed to test how the model handles
  recurring-revenue businesses that don't fit EBITDA-based rules cleanly.

---

## Testing

```bash
pip install pytest pytest-cov
pytest -v
```

The suite covers the financial math (the highest-risk surface), the risk rules, the
retriever, and full end-to-end generation through the mock provider — so CI runs
without any API credentials.

---

## Important disclaimer

This is a **demonstration project**. The bundled lending policies, thresholds, and
sample borrowers are **synthetic and illustrative** — they do not represent any real
institution's credit policy, and the generated memos must not be used for actual
lending decisions. The ratio approximations (e.g. EBITDA without separate D&A, DSCR
using short-term debt as a proxy for current portion of long-term debt) are documented
simplifications appropriate for a demo, not production underwriting.

## License

MIT — see [LICENSE](LICENSE).
