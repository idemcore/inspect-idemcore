import json

import idemcore
import pytest
from inspect_ai.model import ChatMessageSystem, ChatMessageUser, GenerateConfig, get_model
from inspect_ai.tool import ToolInfo

from inspect_idemcore.provider import IdemcoreAPI
from inspect_idemcore.receipts import verify_record
from fake_idemcore import default_answer


def _model(fake, **kw):
    return get_model("idemcore/test-model", base_url=fake.base_url, **kw)


def test_provider_is_registered_through_entry_point(fake):
    m = _model(fake)
    assert isinstance(m.api, IdemcoreAPI)
    assert m.api.model_name == "test-model"


async def test_generate_roundtrip_and_request_contract(fake):
    out = await _model(fake).generate("What is 2+2?")
    assert out.completion == default_answer([{"role": "user", "content": "What is 2+2?"}])
    req = fake.requests[-1]
    assert req["path"] == "/v1/chat/completions"
    assert req["headers"]["Authorization"] == "Bearer ick_test_key"
    body = req["body"]
    assert body["model"] == "test-model"
    assert body["messages"] == [{"role": "user", "content": "What is 2+2?"}]
    assert body["idemcore"] == {"privacy": "hash_only"}
    for field in ("temperature", "top_p", "seed", "stop", "n", "logprobs"):
        assert field not in body, field
    assert out.usage.total_tokens > 0


async def test_system_message_and_max_tokens(fake):
    cfg = GenerateConfig(max_tokens=64, system_message="Be terse.")
    await _model(fake).generate([ChatMessageUser(content="hi")], config=cfg)
    body = fake.requests[-1]["body"]
    assert body["max_tokens"] == 64
    assert body["messages"][0] == {"role": "system", "content": "Be terse."}
    # values above the documented 1..2048 range are clamped rather than sent and rejected
    await _model(fake).generate("hi", config=GenerateConfig(max_tokens=10_000))
    assert fake.requests[-1]["body"]["max_tokens"] == 2048


async def test_default_metadata_is_hash_only(fake, keys):
    out = await _model(fake).generate("hello")
    meta = out.metadata["idemcore"]
    assert set(meta) == {"receipt_id", "receipt", "privacy"}          # no salt, no output token ids
    assert verify_record({"receipt_id": meta["receipt_id"], "receipt": meta["receipt"]}, keys=keys).ok


async def test_receipt_is_attached_and_verifies_with_text_opt_in(fake, keys):
    out = await _model(fake, include_text=True).generate("hello")
    meta = out.metadata["idemcore"]
    assert meta["receipt_id"].startswith("rcpt_") and meta["receipt"]["receipt_id"] == meta["receipt_id"]
    rec = {"receipt_id": meta["receipt_id"], "receipt": meta["receipt"],
           "disclosure": {"messages": fake.requests[-1]["body"]["messages"], "salt": meta["disclosure"]["salt"],
                          "output_token_ids": meta["disclosure"]["output_token_ids"], "output_text": out.completion}}
    res = verify_record(rec, keys=keys)
    assert res.ok, res.errors
    assert set(res.levels) == {"L1", "disclosure"}


async def test_unsupported_sampling_is_not_sent_and_warns_once(fake, caplog):
    m = _model(fake)
    cfg = GenerateConfig(top_p=0.9, seed=7, stop_seqs=["x"])
    with caplog.at_level("WARNING"):
        await m.generate("a", config=cfg)
        await m.generate("b", config=cfg)
    body = fake.requests[-1]["body"]
    assert not {"top_p", "seed", "stop", "stop_seqs"} & set(body)
    assert sum("top_p is not supported" in r.message for r in caplog.records) == 1


async def test_nonzero_temperature_and_multiple_choices_are_rejected(fake):
    with pytest.raises(ValueError, match="temperature"):
        await _model(fake).generate("a", config=GenerateConfig(temperature=0.7))
    with pytest.raises(ValueError, match="num_choices"):
        await _model(fake).generate("a", config=GenerateConfig(num_choices=2))
    assert fake.requests == []  # nothing was sent


async def test_temperature_zero_is_accepted(fake):
    out = await _model(fake).generate("a", config=GenerateConfig(temperature=0))
    assert out.completion
    assert "temperature" not in fake.requests[-1]["body"]


async def test_tools_are_refused_clearly(fake):
    tool = ToolInfo(name="t", description="d")
    with pytest.raises(NotImplementedError, match="tools"):
        await _model(fake).generate("a", tools=[tool])


def test_missing_api_key_is_a_clear_error(monkeypatch):
    monkeypatch.delenv("IDEMCORE_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="IDEMCORE_API_KEY"):
        get_model("idemcore/test-model", base_url="http://127.0.0.1:1")


def test_privacy_validation(fake):
    with pytest.raises(ValueError, match="privacy"):
        _model(fake, privacy="public")


def test_should_retry_policy(fake):
    api = _model(fake).api
    assert api.should_retry(idemcore.RateLimitError("slow down", type="rate_limit_error", status=429, headers={"retry-after": "2"})).retry
    assert api.should_retry(idemcore.ServiceUnavailableError("warming", type="service_unavailable", status=503)).retry
    assert api.should_retry(idemcore.APIConnectionError("down")).retry
    assert not api.should_retry(idemcore.InsufficientQuotaError("quota", type="insufficient_quota", status=429))
    assert not api.should_retry(idemcore.AuthenticationError("bad key", type="authentication_error", status=401))
    assert not api.should_retry(idemcore.InvalidRequestError("bad", type="invalid_request_error", status=400))


async def test_auth_error_is_surfaced(fake, monkeypatch):
    m = get_model("idemcore/test-model", base_url=fake.base_url, api_key="wrong")
    with pytest.raises(idemcore.AuthenticationError):
        await m.generate("a")
