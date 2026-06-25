"""Quickstart example: generate memos for all bundled sample borrowers.

Run from the repo root:
    python examples/quickstart.py

Uses the offline mock provider so it needs no API key. To use a real model:
    python examples/quickstart.py anthropic
    python examples/quickstart.py openai
(requires the corresponding SDK installed and API key exported.)
"""

import os
import sys

# Make the package importable when run directly from the repo root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from credit_memo.models import Borrower
from credit_memo.generator import generate_memo

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLES = os.path.join(REPO_ROOT, "data", "sample_borrowers")
REFERENCE = os.path.join(REPO_ROOT, "data", "reference_docs")


def main():
    provider = sys.argv[1] if len(sys.argv) > 1 else "mock"

    sample_files = sorted(f for f in os.listdir(SAMPLES) if f.endswith(".json"))
    for fname in sample_files:
        borrower = Borrower.from_json(os.path.join(SAMPLES, fname))
        memo = generate_memo(
            borrower,
            provider_name=provider,
            reference_folder=REFERENCE,
        )
        print("\n" + "#" * 70)
        print(f"# {borrower.legal_name}")
        print(f"# provider={memo.provider_used} model={memo.model_used} "
              f"flags={len(memo.flagged_risks)} signal={memo.recommendation}")
        print("#" * 70)
        print(memo.memo_markdown)


if __name__ == "__main__":
    main()
