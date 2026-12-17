# SPDX-License-Identifier: Apache-2.0
"""`inspect-idemcore extract LOG -o receipts.jsonl` and `inspect-idemcore verify receipts.jsonl`."""
from __future__ import annotations

import argparse
import sys
from typing import Optional, Sequence

from . import receipts


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "extract":
        p = argparse.ArgumentParser(prog="inspect-idemcore extract",
                                    description="Write the per-sample Idemcore receipts of an Inspect log to JSONL.")
        p.add_argument("log", help="Inspect log file (.eval or .json)")
        p.add_argument("-o", "--output", required=True, help="receipt log to write (JSON Lines)")
        p.add_argument("--include-text", action="store_true",
                       help="also write prompt messages, salt, output token ids and answer text (default: hash-only records)")
        a = p.parse_args(args[1:])
        from .logs import write_receipts_from_eval_log

        n = write_receipts_from_eval_log(a.log, a.output, include_text=a.include_text)
        print(f"wrote {n} receipts to {a.output}")
        return 0 if n else 1
    if args and args[0] == "verify":
        return receipts.main(args[1:], prog="inspect-idemcore verify")
    print("usage: inspect-idemcore {extract|verify} ...", file=sys.stderr)
    return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
