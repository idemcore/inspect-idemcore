# SPDX-License-Identifier: Apache-2.0
"""Collect the per-sample receipts out of an Inspect log (`.eval` or `.json`).

The provider stores each call's receipt in `ModelOutput.metadata["idemcore"]`, so every model call in
every sample's transcript carries its own receipt. These helpers walk the log and produce the same
JSONL receipt records that `receipt_log=...` writes live, with the sample id and epoch as context.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from inspect_ai.log import EvalLog, read_eval_log

from .receipts import SCHEMA, ReceiptLog, _utc_now


def receipts_from_eval_log(log: "EvalLog | str | Path", *, include_text: bool = False) -> Iterator[Dict[str, Any]]:
    """Yield one receipt record per Idemcore model call found in `log`.

    Records are hash-only (signed receipt + context, no prompt or answer text) unless `include_text` is True."""
    if not isinstance(log, EvalLog):
        log = read_eval_log(str(log))
    task = log.eval.task
    for sample in log.samples or []:
        for event in sample.events or []:
            if getattr(event, "event", None) != "model":
                continue
            meta = (event.output.metadata or {}).get("idemcore") if event.output else None
            if not meta or not isinstance(meta.get("receipt"), dict):
                continue
            rec: Dict[str, Any] = {
                "schema": SCHEMA,
                "logged_at": _utc_now(),
                "context": {"task": task, "sample_id": sample.id, "epoch": sample.epoch, "eval_id": log.eval.eval_id},
                "receipt_id": meta["receipt_id"],
                "receipt": meta["receipt"],
                "model": event.output.model,
                "response_id": event.output.response_id,
                "finish_reason": event.output.choices[0].stop_reason if event.output.choices else None,
                "usage": event.output.usage.model_dump(exclude_none=True) if event.output.usage else {},
                "privacy": meta.get("privacy"),
            }
            call = getattr(event, "call", None)
            request = getattr(call, "request", None) or {}
            response = getattr(call, "response", None) or {}
            disc = meta.get("disclosure") or ((response.get("idemcore") or {}).get("disclosure"))
            if include_text and disc is not None and "messages" in request:
                rec["disclosure"] = {"messages": request["messages"], "salt": disc.get("salt"),
                                     "output_token_ids": disc.get("output_token_ids"),
                                     "output_text": event.output.completion}
            yield rec


def write_receipts_from_eval_log(log: "EvalLog | str | Path", out_path: "str | Path", *, include_text: bool = False) -> int:
    """Write the receipts of `log` to a JSONL file; returns the number of records."""
    sink = ReceiptLog(out_path)
    n = 0
    for rec in receipts_from_eval_log(log, include_text=include_text):
        sink.append(rec)
        n += 1
    return n
