import logging

import boto3
import pytest
from botocore import exceptions as bx
from botocore.exceptions import ClientError, NoCredentialsError, ReadTimeoutError
from botocore.stub import Stubber
from rag_common import check
from rag_common.http import UpstreamError, dispatch

import llm.__main__ as m
from llm.__main__ import LlmConfig, build_client, complete, load_config

MODEL = "eu.anthropic.claude-haiku-4-5-20251001-v1:0"
CFG = LlmConfig("eu-west-1", MODEL, MODEL)
REQ = {"schema_version": 1, "request_id": "r1", "user_ref": "u1", "purpose": "answer", "system": "SYS_TEXT",
       "messages": [{"role": "user", "content": "USER_TEXT"}], "max_tokens": 100, "temperature": 0.5}
REPLY = {"output": {"message": {"role": "assistant", "content": [{"text": "hel"}, {"text": "lo"}]}},
         "stopReason": "end_turn", "usage": {"inputTokens": 7, "outputTokens": 3, "totalTokens": 10},
         "metrics": {"latencyMs": 42}}


class FakeBedrock:
    def __init__(self, reply=None, exc=None):
        self.reply, self.exc, self.calls = reply or REPLY, exc, []

    def converse(self, **kw):
        self.calls.append(kw)
        if self.exc:
            raise self.exc
        return self.reply


def cerr(code):
    return ClientError({"Error": {"Code": code, "Message": "SECRET_TEXT"}}, "Converse")


def test_request_maps_to_converse_kwargs_and_reply_to_valid_response():
    fb = FakeBedrock()
    out = complete(REQ, fb, CFG)
    assert fb.calls == [dict(modelId=MODEL, system=[{"text": "SYS_TEXT"}],
                             messages=[{"role": "user", "content": [{"text": "USER_TEXT"}]}],
                             inferenceConfig={"maxTokens": 100, "temperature": 0.5})]
    check(out, "llm_response.v1")
    assert (out["text"], out["stop_reason"], out["usage"], out["latency_ms"], out["request_id"], out["model_id"]) == \
        ("hello", "end_turn", {"input_tokens": 7, "output_tokens": 3}, 42, "r1", MODEL)


def test_missing_temperature_defaults_to_zero_and_request_id_generated():
    req = {k: v for k, v in REQ.items() if k not in ("temperature", "request_id")}
    fb = FakeBedrock()
    out = complete(req, fb, CFG)
    assert fb.calls[0]["inferenceConfig"]["temperature"] == 0 and len(out["request_id"]) == 32


def test_empty_system_is_omitted_from_converse():
    fb = FakeBedrock()
    complete({**REQ, "system": ""}, fb, CFG)
    assert "system" not in fb.calls[0]


def test_non_text_blocks_skipped():
    r = {**REPLY, "output": {"message": {"content": [{"text": "a"}, {"toolUse": {}}, {"text": "b"}]}}}
    assert complete(REQ, FakeBedrock(r), CFG)["text"] == "ab"


@pytest.mark.parametrize("code,status,ucode", [
    ("ThrottlingException", 429, "upstream_throttled"),
    ("ServiceUnavailableException", 503, "upstream_unavailable"),
    ("ModelNotReadyException", 503, "upstream_unavailable"),
    ("ModelTimeoutException", 503, "upstream_unavailable"),
    ("AccessDeniedException", 502, "upstream_denied"),
    ("ValidationException", 502, "upstream_error"),
    ("SomethingNew", 502, "upstream_error"),
])
def test_client_error_mapping(code, status, ucode):
    with pytest.raises(UpstreamError) as e:
        complete(REQ, FakeBedrock(exc=cerr(code)), CFG)
    assert (e.value.status, e.value.code) == (status, ucode)
    assert "SECRET_TEXT" not in e.value.message


def test_access_denied_message_names_model_region_and_gating():
    with pytest.raises(UpstreamError) as e:
        complete(REQ, FakeBedrock(exc=cerr("AccessDeniedException")), CFG)
    msg = e.value.message
    assert MODEL in msg and "eu-west-1" in msg and "gated per AWS account" in msg and "another model" in msg


def test_no_credentials_message_and_status():
    with pytest.raises(UpstreamError) as e:
        complete(REQ, FakeBedrock(exc=NoCredentialsError()), CFG)
    assert (e.value.status, e.value.code) == (500, "internal") and "aws configure" in e.value.message


def test_network_errors_map_to_503():
    exc = ReadTimeoutError(endpoint_url="https://x")
    with pytest.raises(UpstreamError) as e:
        complete(REQ, FakeBedrock(exc=exc), CFG)
    assert (e.value.status, e.value.code) == (503, "upstream_unavailable")


def test_http_route_end_to_end_and_error_body():
    routes = {"POST /complete": m.Route("llm_request.v1", "llm_response.v1", lambda r: complete(r, FakeBedrock(), CFG))}
    import json
    s, out = dispatch(routes, "POST", "/complete", json.dumps(REQ).encode(), "llm")
    assert s == 200 and out["text"] == "hello"
    routes = {"POST /complete": m.Route("llm_request.v1", "llm_response.v1",
                                        lambda r: complete(r, FakeBedrock(exc=cerr("ThrottlingException")), CFG))}
    s, out = dispatch(routes, "POST", "/complete", json.dumps(REQ).encode(), "llm")
    assert s == 429 and out["code"] == "upstream_throttled"


def test_call_log_has_counts_and_never_text(caplog):
    with caplog.at_level(logging.INFO, logger="llm"):
        complete(REQ, FakeBedrock(), CFG)
        with pytest.raises(UpstreamError):
            complete(REQ, FakeBedrock(exc=cerr("ThrottlingException")), CFG)
    ok, bad = [r.getMessage() for r in caplog.records]
    assert "input_tokens=7 output_tokens=3" in ok and "stop_reason=end_turn" in ok and "status=200" in ok
    assert "purpose=answer" in ok and f"model_id={MODEL}" in ok and "request_id=r1" in ok
    assert "status=429" in bad
    for line in (ok, bad):
        assert not any(t in line for t in ("SYS_TEXT", "USER_TEXT", "hello", "SECRET_TEXT"))


# --- Stubber: our call shape against the real Bedrock service model, offline

def test_stubber_validates_call_shape_against_real_service_model():
    client = boto3.client("bedrock-runtime", region_name="eu-west-1", aws_access_key_id="test",
                          aws_secret_access_key="test")  # dummy test-only values, never a real key
    with Stubber(client) as st:
        st.add_response("converse", REPLY, expected_params=dict(
            modelId=MODEL, system=[{"text": "SYS_TEXT"}],
            messages=[{"role": "user", "content": [{"text": "USER_TEXT"}]}],
            inferenceConfig={"maxTokens": 100, "temperature": 0.5}))
        assert complete(REQ, client, CFG)["text"] == "hello"
        st.assert_no_pending_responses()


# --- config and EU guard

ENV = {"AWS_REGION": "eu-west-1", "BEDROCK_MODEL_ID": MODEL}


def test_load_config_ok_and_judge_fallback():
    c = load_config(ENV)
    assert c.model_for("answer") == MODEL and c.model_for("judge") == MODEL
    j = "eu.anthropic.other"
    c = load_config({**ENV, "BEDROCK_MODEL_ID_JUDGE": j})
    assert c.model_for("judge") == j and c.model_for("answer") == MODEL


@pytest.mark.parametrize("env", [
    {"BEDROCK_MODEL_ID": MODEL}, {"AWS_REGION": "eu-west-1"},
    {**ENV, "AWS_REGION": "us-east-1"},
    {**ENV, "BEDROCK_MODEL_ID": "anthropic.claude-haiku-4-5-20251001-v1:0"},
    {**ENV, "BEDROCK_MODEL_ID": "us.anthropic.claude-haiku-4-5-20251001-v1:0"},
    {**ENV, "BEDROCK_MODEL_ID_JUDGE": "us.anthropic.x"},
    {**ENV, "LLM_ALLOW_NON_EU": "0", "AWS_REGION": "us-east-1"},
])
def test_load_config_rejects(env):
    with pytest.raises(ValueError):
        load_config(env)


def test_allow_non_eu_flag_lifts_the_guard():
    c = load_config({"AWS_REGION": "us-east-1", "BEDROCK_MODEL_ID": "us.anthropic.x", "LLM_ALLOW_NON_EU": "1"})
    assert c.region == "us-east-1"
    with pytest.raises(ValueError):  # still requires both values
        load_config({"LLM_ALLOW_NON_EU": "1"})


def test_build_client_passes_no_credentials(monkeypatch):
    seen = {}
    monkeypatch.setattr(boto3, "client", lambda *a, **kw: seen.update(a=a, kw=kw))
    build_client(CFG)
    assert seen["a"] == ("bedrock-runtime",) and seen["kw"]["region_name"] == "eu-west-1"
    assert not {"aws_access_key_id", "aws_secret_access_key", "aws_session_token", "profile_name"} & set(seen["kw"])
    cfg = seen["kw"]["config"]
    assert cfg.retries == {"max_attempts": 2, "mode": "standard"}
    assert (cfg.connect_timeout, cfg.read_timeout) == (5, 40)


def test_no_credential_kwargs_anywhere_in_source():
    import pathlib
    src = pathlib.Path(m.__file__).read_text()
    for word in ("aws_access_key_id", "aws_secret_access_key", "aws_session_token"):
        assert word not in src


# --- tracing payloads

def test_payload_processors_ids_vs_full(monkeypatch):
    monkeypatch.setenv("LANGSMITH_PAYLOAD", "ids")
    i, o = m._inputs({"req": REQ, "client": None, "cfg": CFG}), m._outputs(complete(REQ, FakeBedrock(), CFG))
    assert i["model_id"] == MODEL and i["message_count"] == 1 and o["input_tokens"] == 7
    assert not any(t in repr((i, o)) for t in ("SYS_TEXT", "USER_TEXT", "hello"))
    monkeypatch.setenv("LANGSMITH_PAYLOAD", "full")
    i, o = m._inputs({"req": REQ, "client": None, "cfg": CFG}), m._outputs(complete(REQ, FakeBedrock(), CFG))
    assert i["system"] == "SYS_TEXT" and i["messages"][0]["content"] == "USER_TEXT" and o["text"] == "hello"


def test_output_processor_none_and_traced_undecorated():
    assert m._outputs(None) == {}
    assert not hasattr(complete, "__langsmith_traceable__")


# --- CLI

def test_ask_prints_text(capsys):
    fb = FakeBedrock()
    assert m.main(["ask", "hi"], make_client=lambda c: fb, env=ENV) == 0
    assert capsys.readouterr().out.strip() == "hello" and fb.calls[0]["messages"][0]["content"][0]["text"] == "hi"


def test_ask_without_credentials_is_friendly(capsys):
    assert m.main(["ask", "hi"], make_client=lambda c: FakeBedrock(exc=NoCredentialsError()), env=ENV) == 2
    err = capsys.readouterr().err
    assert "aws configure" in err and "Traceback" not in err


def test_bad_config_exit_2(capsys):
    assert m.main(["ask", "hi"], make_client=lambda c: FakeBedrock(), env={"AWS_REGION": "us-east-1", "BEDROCK_MODEL_ID": "x"}) == 2
    assert "EU" in capsys.readouterr().err


def test_serve_is_threaded_on_the_given_port():
    got = {}
    assert m.main(["serve", "--port", "9"], make_client=lambda c: FakeBedrock(), env=ENV,
                  serve_fn=lambda routes, **kw: got.update(routes=routes, **kw)) == 0
    assert got["port"] == 9 and got["threaded"] is True and "POST /complete" in got["routes"]


# --- review fixes

def _post(client):
    import json
    routes = {"POST /complete": m.Route("llm_request.v1", "llm_response.v1", lambda r: complete(r, client, CFG))}
    return dispatch(routes, "POST", "/complete", json.dumps(REQ).encode(), "llm")


def test_unsupported_stop_reason_is_502_and_logged_truthfully(caplog):
    with caplog.at_level(logging.INFO, logger="llm"):
        s, out = _post(FakeBedrock(reply={**REPLY, "stopReason": "model_context_window_exceeded"}))
    assert s == 502 and out["code"] == "upstream_error" and "model_context_window_exceeded" in out["message"]
    line = next(r.getMessage() for r in caplog.records if r.name == "llm")
    assert "status=502" in line and "stop_reason=model_context_window_exceeded" in line


def test_malformed_reply_logs_500(caplog):
    bad = {k: v for k, v in REPLY.items() if k != "usage"}
    with caplog.at_level(logging.INFO, logger="llm"):
        s, _ = _post(FakeBedrock(reply=bad))
    assert s == 500
    assert "status=500" in next(r.getMessage() for r in caplog.records if r.name == "llm")


@pytest.mark.parametrize("exc", [
    bx.PartialCredentialsError(provider="p", cred_var="v"), bx.CredentialRetrievalError(provider="p", error_msg="LEAK"),
    bx.TokenRetrievalError(provider="p", error_msg="LEAK"), bx.SSOTokenLoadError(error_msg="LEAK"),
    bx.UnauthorizedSSOTokenError(), bx.NoCredentialsError()])
def test_credential_errors_are_500_config_not_retryable(exc):
    with pytest.raises(UpstreamError) as e:
        complete(REQ, FakeBedrock(exc=exc), CFG)
    assert (e.value.status, e.value.code) == (500, "internal")
    assert "aws sso login" in e.value.message and "LEAK" not in e.value.message and "retry" not in e.value.message


def test_unknown_profile_is_friendly_exit_2(capsys, monkeypatch):
    monkeypatch.setenv("AWS_PROFILE", "no-such-profile-xyz")  # boto3 reads the real environment, not `env`
    assert m.main(["ask", "hi"], env=ENV) == 2
    err = capsys.readouterr().err
    assert "ProfileNotFound" in err and "AWS_PROFILE" in err and "Traceback" not in err


def test_internal_server_exception_is_503():
    with pytest.raises(UpstreamError) as e:
        complete(REQ, FakeBedrock(exc=cerr("InternalServerException")), CFG)
    assert (e.value.status, e.value.code) == (503, "upstream_unavailable")


def test_param_validation_and_botocore_errors_never_echo_text(caplog):
    with caplog.at_level(logging.INFO, logger="llm"):
        s, out = _post(FakeBedrock(exc=bx.ParamValidationError(report="MARKER_PV")))
        s2, out2 = _post(FakeBedrock(exc=bx.EndpointConnectionError(endpoint_url="https://MARKER_EP")))
    assert s == 502 and s2 == 503
    blob = str(out) + str(out2) + " ".join(r.getMessage() for r in caplog.records)
    assert "MARKER_PV" not in blob and "MARKER_EP" not in blob
    assert "EndpointConnectionError" in out2["message"]


def test_outputs_carry_usage_metadata_with_totals_and_keep_existing_fields():
    o = m._outputs(complete(REQ, FakeBedrock(), CFG))
    assert o["usage_metadata"] == {"input_tokens": 7, "output_tokens": o["output_tokens"],
                                   "total_tokens": 7 + o["output_tokens"]}
    assert o["input_tokens"] == 7 and "text" not in o  # ids level: still no reply text


def test_complete_sets_provider_and_model_metadata_on_the_run(monkeypatch):
    seen = {}
    monkeypatch.setattr(m, "set_run_metadata", lambda **kw: seen.update(kw))
    complete(REQ, FakeBedrock(), CFG)
    assert seen == {"ls_provider": "amazon_bedrock", "ls_model_name": MODEL}
