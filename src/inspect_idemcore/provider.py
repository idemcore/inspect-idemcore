# SPDX-License-Identifier: Apache-2.0
"""`idemcore/<model-id>`: an Inspect `ModelAPI` for the Idemcore chat API.

Contract (public docs, https://idemcore.net/docs, and the public `idemcore` SDK):

* `POST {base_url}/v1/chat/completions`, `Authorization: Bearer <key>`, OpenAI-shaped request/response;
* decoding is greedy: `temperature` must be omitted or 0, `n` must be 1;
* every answer carries a signed receipt in the response body at `idemcore.receipt`
  (the id is also sent in the `Idemcore-Receipt-Id` response header).

The call goes through the SDK's `AsyncIdemcore` client. Each model call's receipt is attached to
`ModelOutput.metadata["idemcore"]` (so it is stored in the Inspect log, next to the sample that
caused the call) and, when `receipt_log` is set, also appended to a JSONL receipt log.
"""
from __future__ import annotations

import logging
import os
from typing import Any

import idemcore
from idemcore import AsyncIdemcore
from inspect_ai.model import (
    ChatMessage,
    GenerateConfig,
    ModelAPI,
    ModelCall,
    ModelOutput,
    ModelUsage,
)
from inspect_ai.model._model import RetryDecision
from inspect_ai.tool import ToolChoice, ToolInfo

from .receipts import ReceiptLog, record_from_result

logger = logging.getLogger(__name__)

API_KEY_VAR = "IDEMCORE_API_KEY"
MAX_TOKENS_LIMIT = 2048  # from the public API docs / SDK: max_tokens is 1..2048

# GenerateConfig fields that the Idemcore API does not accept (greedy decoding only). They are dropped
# with a one-time warning instead of being sent, because the API contract does not list them.
_IGNORED_CONFIG = ("top_p", "top_k", "seed", "stop_seqs", "frequency_penalty", "presence_penalty",
                   "logit_bias", "logprobs", "top_logprobs", "best_of", "reasoning_effort")


class IdemcoreAPI(ModelAPI):
    """Model provider `idemcore`. Model ids come from `GET /v1/models` of your key."""

    def __init__(
        self,
        model_name: str,
        base_url: str | None = None,
        api_key: str | None = None,
        config: GenerateConfig = GenerateConfig(),
        privacy: str = "hash_only",
        receipt_log: str | None = None,
        include_text: bool | str = False,
        timeout: float = 180.0,
        **model_args: Any,
    ) -> None:
        super().__init__(model_name=model_name, base_url=base_url, api_key=api_key,
                         api_key_vars=[API_KEY_VAR], config=config)
        if model_args:
            logger.warning("idemcore: ignoring unknown model args: %s", ", ".join(sorted(model_args)))
        if privacy not in ("hash_only", "full"):
            raise ValueError("privacy must be 'hash_only' or 'full'")
        self.api_key = self.api_key or os.environ.get(API_KEY_VAR)
        if not self.api_key:
            raise RuntimeError(f"Idemcore API key not found: set {API_KEY_VAR} or pass api_key")
        self.privacy = privacy
        self.include_text = include_text in (True, "true", "True", "1")
        self.base_url = base_url or os.environ.get("IDEMCORE_BASE_URL") or idemcore.DEFAULT_BASE_URL
        # max_retries=0: Inspect owns the retry policy (see should_retry), so the SDK never retries underneath it
        self._client = AsyncIdemcore(self.api_key, base_url=self.base_url, timeout=float(timeout), max_retries=0)
        self._receipts = ReceiptLog(receipt_log) if receipt_log else None
        self._warned: set[str] = set()

    # ------------------------------------------------------------------ Inspect hooks
    def max_tokens(self) -> int | None:
        return None

    def connection_key(self) -> str:
        return self.initial_api_key or "default"

    def should_retry(self, ex: Exception) -> bool | RetryDecision:
        # only errors that mean "no answer was produced"; auth, quota and invalid-request errors are final
        if isinstance(ex, idemcore.RateLimitError):
            return RetryDecision(retry=True, kind="rate_limit", retry_after=getattr(ex, "retry_after", None))
        if isinstance(ex, (idemcore.ServiceUnavailableError, idemcore.APIConnectionError, idemcore.InternalServerError)):
            return RetryDecision(retry=True, kind="transient")
        return False

    # ------------------------------------------------------------------ generate
    async def generate(
        self,
        input: list[ChatMessage],
        tools: list[ToolInfo],
        tool_choice: ToolChoice,
        config: GenerateConfig,
    ) -> tuple[ModelOutput, ModelCall]:
        if tools:
            raise NotImplementedError(
                "inspect-idemcore does not send tools yet; run tool-free tasks with the idemcore provider")
        messages = self._messages(input, config)
        kwargs: dict[str, Any] = {"model": self.model_name, "privacy": self.privacy}
        if config.temperature not in (None, 0, 0.0):
            raise ValueError("Idemcore decodes greedily: temperature must be unset or 0")
        if config.num_choices not in (None, 1):
            raise ValueError("Idemcore returns exactly one choice: num_choices must be unset or 1")
        if config.max_tokens is not None:
            kwargs["max_tokens"] = min(int(config.max_tokens), MAX_TOKENS_LIMIT)
        for name in _IGNORED_CONFIG:
            if getattr(config, name, None) is not None and name not in self._warned:
                self._warned.add(name)
                logger.warning("idemcore: GenerateConfig.%s is not supported by the Idemcore API and is not sent", name)

        request = {"model": self.model_name, "messages": messages,
                   **{k: v for k, v in kwargs.items() if k in ("max_tokens",)},
                   "idemcore": {"privacy": self.privacy}}
        result = await self._client.chat(messages, **kwargs)

        meta = {"receipt_id": result.receipt_id, "receipt": result.receipt, "privacy": result.privacy}
        if self.include_text:
            meta["disclosure"] = {"salt": result.salt, "output_token_ids": result.output_token_ids}
        output = ModelOutput.from_content(
            model=result.model or self.model_name, content=result.text,
            stop_reason="max_tokens" if result.finish_reason == "length" else "stop")
        usage = result.usage or {}
        output.usage = ModelUsage(input_tokens=int(usage.get("prompt_tokens", 0)),
                                  output_tokens=int(usage.get("completion_tokens", 0)),
                                  total_tokens=int(usage.get("total_tokens", 0)))
        output.response_id = result.id
        output.metadata = {"idemcore": meta}

        if self._receipts is not None:
            self._receipts.append(record_from_result(result, include_text=self.include_text))
        return output, ModelCall.create(request=request, response=result.raw)

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _messages(input: list[ChatMessage], config: GenerateConfig) -> list[dict[str, str]]:
        out: list[dict[str, str]] = []
        if config.system_message:
            out.append({"role": "system", "content": config.system_message})
        for m in input:
            if m.role not in ("system", "user", "assistant"):
                raise NotImplementedError(f"message role {m.role!r} is not supported without tools")
            out.append({"role": m.role, "content": m.text})
        return out
