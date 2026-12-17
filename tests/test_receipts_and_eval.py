import copy
import json

import idemcore
import pytest
from inspect_ai import Task, eval
from inspect_ai.dataset import Sample
from inspect_ai.scorer import exact
from inspect_ai.solver import generate
from inspect_ai.model import get_model

from inspect_idemcore import receipts_from_eval_log, verify_file, write_receipts_from_eval_log
from inspect_idemcore.cli import main as cli_main
from inspect_idemcore.receipts import read_records, verify_record
from fake_idemcore import PUBLIC_JWK, default_answer


def _task(n=3):
    samples = [Sample(id=f"s{i}", input=f"question {i}",
                      target=default_answer([{"role": "user", "content": f"question {i}"}])) for i in range(n)]
    return Task(dataset=samples, solver=generate(), scorer=exact())


def _run(fake, tmp_path, **model_args):
    return eval(_task(), model="idemcore/test-model", model_base_url=fake.base_url, model_args=model_args,
                log_dir=str(tmp_path / "logs"), display="none")[0]


def test_eval_end_to_end_receipt_per_sample(fake, tmp_path, keys):
    log = _run(fake, tmp_path)
    assert log.status == "success"
    assert log.results.scores[0].metrics["mean"].value == 1.0   # the fake is deterministic, so exact() matches
    recs = list(receipts_from_eval_log(log))
    assert sorted(r["context"]["sample_id"] for r in recs) == ["s0", "s1", "s2"]
    assert len({r["receipt_id"] for r in recs}) == 3
    out = tmp_path / "receipts.jsonl"
    assert write_receipts_from_eval_log(log, out) == 3
    s = verify_file(out, keys=keys)
    assert (s.total, s.ok, s.failed) == (3, 3, 0)
    assert all(set(o.levels) == {"L1"} for o in s.outcomes)          # hash-only by default
    assert "question" not in out.read_text() and "ANSWER:" not in out.read_text()


def test_extract_with_text_opt_in(fake, tmp_path, keys):
    log = _run(fake, tmp_path)   # the provider ran in its default mode; the raw call in the Inspect log still has the disclosure
    out = tmp_path / "receipts.jsonl"
    assert write_receipts_from_eval_log(log, out, include_text=True) == 3
    s = verify_file(out, keys=keys)
    assert s.all_ok and all(set(o.levels) == {"L1", "disclosure"} for o in s.outcomes)


def test_live_receipt_log_is_hash_only_by_default(fake, tmp_path, keys):
    live = tmp_path / "live.jsonl"
    _run(fake, tmp_path, receipt_log=str(live))
    text = live.read_text()
    assert "question" not in text and "ANSWER:" not in text
    assert all("disclosure" not in r for r in read_records(live))
    assert verify_file(live, keys=keys).all_ok


def test_live_receipt_log_matches_eval_log(fake, tmp_path, keys):
    live = tmp_path / "live.jsonl"
    log = _run(fake, tmp_path, receipt_log=str(live))
    live_ids = {r["receipt_id"] for r in read_records(live)}
    assert live_ids == {r["receipt_id"] for r in receipts_from_eval_log(log)}
    s = verify_file(live, keys=keys)
    assert s.all_ok and s.total == 3


def test_include_text_opt_in_adds_disclosure(fake, tmp_path, keys):
    live = tmp_path / "live.jsonl"
    _run(fake, tmp_path, receipt_log=str(live), include_text="true")
    recs = read_records(live)
    assert all("disclosure" in r for r in recs)
    s = verify_file(live, keys=keys)
    assert s.all_ok and all(set(o.levels) == {"L1", "disclosure"} for o in s.outcomes)


def _tampered(tmp_path, fake, mutate):
    live = tmp_path / "live.jsonl"
    _run(fake, tmp_path, receipt_log=str(live), include_text="true")
    recs = read_records(live)
    mutate(recs[0])
    bad = tmp_path / "bad.jsonl"
    bad.write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    return bad


def test_tampered_answer_is_detected(fake, tmp_path, keys):
    bad = _tampered(tmp_path, fake, lambda r: r["disclosure"].update(output_text="a different answer"))
    s = verify_file(bad, keys=keys)
    assert (s.ok, s.failed) == (2, 1)
    assert any("output_text_hash mismatch" in e for e in s.outcomes[0].errors)


def test_tampered_prompt_is_detected(fake, tmp_path, keys):
    bad = _tampered(tmp_path, fake, lambda r: r["disclosure"]["messages"][0].update(content="other question"))
    s = verify_file(bad, keys=keys)
    assert s.failed == 1 and any("prompt_hash mismatch" in e for e in s.outcomes[0].errors)


def test_tampered_receipt_breaks_signature(fake, tmp_path, keys):
    bad = _tampered(tmp_path, fake, lambda r: r["receipt"].update(model_id="some-other-model"))
    s = verify_file(bad, keys=keys)
    assert s.failed == 1 and any("signature does not verify" in e for e in s.outcomes[0].errors)


def test_unknown_signing_key_is_not_trusted(fake, tmp_path):
    live = tmp_path / "live.jsonl"
    _run(fake, tmp_path, receipt_log=str(live))
    s = verify_file(live)  # default keys bundled with the SDK do not include the test key
    assert s.failed == 3 and "unknown key_id" in s.outcomes[0].errors[0]


def test_l2_fetch_uses_receipt_log_endpoint(fake, tmp_path, keys):
    live = tmp_path / "live.jsonl"
    _run(fake, tmp_path, receipt_log=str(live))
    client = idemcore.Idemcore("ick_test_key", base_url=fake.base_url, max_retries=0)
    s = verify_file(live, keys=keys, client=client)
    gets = [r["path"] for r in fake.requests if r["body"] is None]
    assert len(gets) == 3 and all(p.startswith("/v1/receipts/rcpt_") and p.endswith("/log") for p in gets)
    assert s.failed == 3 and all("L2" in o.levels for o in s.outcomes)  # the fake serves a bogus log on purpose


def test_record_without_receipt_fails_cleanly():
    assert not verify_record({"receipt_id": "rcpt_x"}).ok


def test_cli_extract_and_verify(fake, tmp_path, keys, capsys):
    log = _run(fake, tmp_path)
    log_file = next((tmp_path / "logs").glob("*.eval"))
    out = tmp_path / "r.jsonl"
    assert cli_main(["extract", str(log_file), "-o", str(out)]) == 0
    assert "question" not in out.read_text()
    out_text = tmp_path / "r_text.jsonl"
    assert cli_main(["extract", str(log_file), "-o", str(out_text), "--include-text"]) == 0
    assert "question" in out_text.read_text()
    keyfile = tmp_path / "keys.json"
    keyfile.write_text(json.dumps({"keys": keys}))
    assert cli_main(["verify", str(out), "--keys-file", str(keyfile)]) == 0
    assert "3/3 receipts verified" in capsys.readouterr().out
    assert cli_main(["verify", str(out)]) == 1   # bundled keys do not trust the test key
