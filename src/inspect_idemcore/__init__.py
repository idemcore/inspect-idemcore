# SPDX-License-Identifier: Apache-2.0
"""Inspect AI model provider for the Idemcore API (`idemcore/<model-id>`)."""
from .receipts import ReceiptLog, VerifyOutcome, VerifySummary, read_records, verify_file, verify_record
from .logs import receipts_from_eval_log, write_receipts_from_eval_log

__version__ = "0.1.0"

__all__ = [
    "ReceiptLog", "VerifyOutcome", "VerifySummary", "read_records", "verify_file", "verify_record",
    "receipts_from_eval_log", "write_receipts_from_eval_log", "__version__",
]
