"""Command-line interface.

Usage:
    python -m credit_memo.cli --borrower data/sample_borrowers/healthy_manufacturer.json
    python -m credit_memo.cli --borrower <file> --provider anthropic --out memo.md
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from .models import Borrower
from .generator import generate_memo


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate an LLM-powered commercial credit risk memo."
    )
    parser.add_argument(
        "--borrower", required=True, help="Path to a borrower JSON file."
    )
    parser.add_argument(
        "--provider",
        default="mock",
        choices=["mock", "anthropic", "openai"],
        help="LLM provider (default: mock — runs offline, no API key).",
    )
    parser.add_argument(
        "--reference-folder",
        default=_default_reference_folder(),
        help="Folder of policy/reference docs for retrieval.",
    )
    parser.add_argument("--model", default=None, help="Override the model name.")
    parser.add_argument("--out", default=None, help="Write the memo Markdown here.")
    parser.add_argument(
        "--json-out", default=None, help="Write the full structured result as JSON."
    )
    args = parser.parse_args(argv)

    if not os.path.isfile(args.borrower):
        print(f"Borrower file not found: {args.borrower}", file=sys.stderr)
        return 2

    borrower = Borrower.from_json(args.borrower)
    memo = generate_memo(
        borrower,
        provider_name=args.provider,
        reference_folder=args.reference_folder,
        model=args.model,
    )

    print(memo.memo_markdown)
    print("\n" + "=" * 60)
    print(f"Provider: {memo.provider_used}  |  Model: {memo.model_used}")
    print(f"Heuristic flags: {len(memo.flagged_risks)}  |  "
          f"Recommendation signal: {memo.recommendation}")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(memo.memo_markdown)
        print(f"\nMemo written to {args.out}")

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(memo.to_dict(), fh, indent=2)
        print(f"Structured result written to {args.json_out}")

    return 0


def _default_reference_folder() -> str:
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(here, "data", "reference_docs")


if __name__ == "__main__":
    raise SystemExit(main())
