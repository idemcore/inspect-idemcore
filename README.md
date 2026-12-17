# inspect-idemcore

An [Inspect AI](https://inspect.aisi.org.uk/) model provider for the [Idemcore](https://idemcore.net) API.
Idemcore decodes greedily and returns a **signed receipt with every answer**. This provider sends each
Inspect model call to Idemcore, keeps the receipt next to the sample that caused the call, and can check
the receipts offline afterwards.

> Version 0.1.0. Unit-tested on Inspect AI 0.3.298 and main with a local fake of the API, and smoke-tested live against `https://api.idemcore.net`
> on 2026-12-17 (model `qwen3.8-27b-idna`; receipts passed L1 with the bundled keys, L2 and the disclosure check).

## Install and use

```bash
pip install inspect-idemcore            # pulls inspect-ai and the idemcore SDK
export IDEMCORE_API_KEY=...             # your API key (optional: IDEMCORE_BASE_URL, default https://api.idemcore.net)

inspect eval examples/arithmetic.py --model idemcore/<MODEL_ID> -M receipt_log=receipts.jsonl
inspect-idemcore verify receipts.jsonl
```

`<MODEL_ID>` is an id from `GET /v1/models` for your key. Inspect finds the provider through the `inspect_ai`
entry point, so there is nothing to register.

### Model args (`-M`)

| Arg | Default | Meaning |
|---|---|---|
| `privacy` | `hash_only` | Idemcore privacy mode: `hash_only` or `full` (as in the API docs) |
| `receipt_log` | none | Append every receipt to this JSONL file as the eval runs |
| `include_text` | `false` | **Opt in** to also store prompt messages, salt, output token ids and answer text in the receipt log (and the salt / token ids in `ModelOutput.metadata`), so the prompt/answer commitments can be re-checked offline. By default the receipt log is hash-only: signed receipts and context, no prompt or answer text |
| `timeout` | `180` | Request timeout in seconds (the model may need time to warm up after idle) |

`--base-url` / `model_base_url` and `IDEMCORE_API_KEY` work as for other providers.

## What is recorded, per sample

* `ModelOutput.metadata["idemcore"]` holds `receipt_id` and the full signed `receipt` (salted hashes only). It is stored in
  the Inspect log with the model event of the sample that made the call (so multi-call samples keep one receipt per call).
* The raw request and response are in the model event's `call` (Inspect's standard `ModelCall`). Inspect's own log therefore contains the prompts and answers, as it always does.
* `inspect-idemcore extract LOG.eval -o receipts.jsonl` (or `inspect_idemcore.write_receipts_from_eval_log`) writes one JSONL record per call with
  `context = {task, sample_id, epoch, eval_id}`. **The records are hash-only by default**: no prompt or answer text. Add `--include-text` (`include_text=True`) to include it.

## Verifying

`inspect-idemcore verify receipts.jsonl` checks, offline and with the public SDK's verifier:

* **L1**: receipt format and Ed25519 signature against the trusted public keys bundled with the SDK (or `--keys-file`, e.g. the JWKS from `GET /v1/keys`);
* **disclosure** (only for logs written with `include_text`): the stored prompt, output token ids and answer text against the salted commitments in the receipt;
* **L2** (`--fetch-log`, needs `IDEMCORE_API_KEY` with `receipts:read`): the receipt's hash chain against the public token log from `GET /v1/receipts/{id}/log`.

You can also paste a receipt into the hosted check (`POST /v1/receipts/verify`, see https://idemcore.net/verify).
The exit code is non-zero when any receipt fails.

## What is and is not supported

* Greedy decoding only. `temperature` must be unset or `0`, one choice per call. `top_p`, `top_k`, `seed`, stop sequences, penalties and logprobs
  are **not sent** (the API contract does not list them); a one-time warning is logged if a config sets one.
* `max_tokens` is clamped to the documented 1–2048 range.
* No tool calling and no multimodal input in this version; tool-using tasks raise a clear error.
* Retries follow Inspect's policy for rate limits, 5xx and connection errors; quota, auth and invalid-request errors are final.

The same request on the same model gives the same answer, bit for bit, on the same hardware setup. Receipts let a third party check which model and engine build
produced an answer and that the logged prompt and answer match what was signed.

## Develop

```bash
pip install -e ".[dev]"
pytest          # unit tests use a local fake of the API; no key and no network
```

License: Apache-2.0.
