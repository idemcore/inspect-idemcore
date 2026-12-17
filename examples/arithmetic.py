# SPDX-License-Identifier: Apache-2.0
"""A tiny tool-free task for trying the `idemcore` provider.

    export IDEMCORE_API_KEY=...            # your Idemcore API key
    inspect eval examples/arithmetic.py --model idemcore/<MODEL_ID> \\
        -M receipt_log=receipts.jsonl
    inspect-idemcore verify receipts.jsonl

`<MODEL_ID>` is any id returned by `GET /v1/models` for your key. This is a smoke test of the
integration, not a benchmark.
"""
from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.scorer import match
from inspect_ai.solver import generate, system_message


@task
def arithmetic() -> Task:
    return Task(
        dataset=[
            Sample(id="add", input="What is 17 + 25? Reply with the number only.", target="42"),
            Sample(id="mul", input="What is 6 times 7? Reply with the number only.", target="42"),
            Sample(id="sub", input="What is 100 - 58? Reply with the number only.", target="42"),
        ],
        solver=[system_message("Answer with the final number only."), generate()],
        scorer=match(),
    )
