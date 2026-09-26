"""Thin wrapper around Amazon Bedrock's Converse API. No prompts live here: the caller (answer) sends
system + messages, this maps them to Converse, maps the reply and Bedrock's errors back to the
llm_response.v1 / error.v1 contracts. Credentials come only from boto3's default chain (AWS_PROFILE,
env vars, SSO, instance role); no key is ever read, passed or logged by this code.

EU guard: the region must start with `eu-` and the model id with `eu.` (an EU inference profile, which
routes only inside EU regions) unless LLM_ALLOW_NON_EU=1. Example: AWS_REGION=eu-west-1,
BEDROCK_MODEL_ID=eu.anthropic.claude-haiku-4-5-20251001-v1:0 (base id anthropic.claude-haiku-4-5-20251001-v1:0).
A model can be gated per AWS account (Sonnet is not enabled for ours), so the id stays configurable."""
import argparse
import logging
import os
import sys
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass

from botocore.config import Config as BotoConfig
from botocore.exceptions import (BotoCoreError, ClientError, CredentialRetrievalError, NoCredentialsError,
                                 ParamValidationError, PartialCredentialsError, SSOTokenLoadError,
                                 TokenRetrievalError, UnauthorizedSSOTokenError)
from rag_common import ValidationError
from rag_common.http import Route, UpstreamError, serve
from rag_common.tracing import flush, safe_kv, set_run_metadata, traced, with_text

log = logging.getLogger("llm")

UNAVAILABLE = {"ServiceUnavailableException", "ModelNotReadyException", "ModelTimeoutException",
               "InternalServerException"}
# llm_response.v1 stop_reason enum. Converse can also return malformed_model_output, malformed_tool_use and
# model_context_window_exceeded (botocore 2026); those map to 502 rather than a contract bump.
STOP_REASONS = {"end_turn", "max_tokens", "stop_sequence", "guardrail_intervened", "content_filtered", "tool_use"}
CREDENTIAL_ERRORS = (NoCredentialsError, PartialCredentialsError, CredentialRetrievalError, TokenRetrievalError,
                     SSOTokenLoadError, UnauthorizedSSOTokenError)
CREDENTIAL_MSG = "AWS credentials missing or expired: run `aws sso login` or `aws configure --profile <name>` and set AWS_PROFILE"


@dataclass(frozen=True)
class LlmConfig:
    region: str
    model_id: str
    judge_model_id: str

    def model_for(self, purpose: str) -> str:
        return self.judge_model_id if purpose == "judge" else self.model_id


def load_config(env: Mapping[str, str]) -> LlmConfig:
    region, model = env.get("AWS_REGION", "").strip(), env.get("BEDROCK_MODEL_ID", "").strip()
    judge = env.get("BEDROCK_MODEL_ID_JUDGE", "").strip() or model
    if not region or not model:
        raise ValueError("set AWS_REGION (e.g. eu-west-1) and BEDROCK_MODEL_ID "
                         "(e.g. eu.anthropic.claude-haiku-4-5-20251001-v1:0) in .env")
    if env.get("LLM_ALLOW_NON_EU", "").strip() != "1":
        if not region.startswith("eu-"):
            raise ValueError(f"AWS_REGION {region!r} is not an EU region (eu-...). Page text must stay in the EU; "
                             "set LLM_ALLOW_NON_EU=1 only if you accept that")
        for m in {model, judge}:
            if not m.startswith("eu."):
                raise ValueError(f"model id {m!r} is not an EU inference profile (eu....). "
                                 "Set LLM_ALLOW_NON_EU=1 only if you accept that")
    return LlmConfig(region, model, judge)


def build_client(cfg: LlmConfig):
    """No credential arguments on purpose: boto3's default chain finds them (aws configure, AWS_PROFILE)."""
    import boto3
    return boto3.client("bedrock-runtime", region_name=cfg.region,
                        config=BotoConfig(connect_timeout=5, read_timeout=40,
                                          # worst case 2 attempts x 40s + ~1s backoff = ~81s < answer's 120s client timeout
                                          retries={"max_attempts": 2, "mode": "standard"}))


def _map_client_error(e: ClientError, model_id: str, region: str) -> UpstreamError:
    code = e.response.get("Error", {}).get("Code", "")
    if code == "ThrottlingException":
        return UpstreamError(429, "upstream_throttled", "Bedrock is throttling requests, retry shortly")
    if code in UNAVAILABLE:
        return UpstreamError(503, "upstream_unavailable", f"Bedrock is unavailable ({code}), retry shortly")
    if code == "AccessDeniedException":
        return UpstreamError(502, "upstream_denied",
                             f"Bedrock denied the call for {model_id} in {region}. A model can be gated per AWS "
                             "account, so enable model access for it (or test another model id). Also grant "
                             "bedrock:InvokeModel on the inference profile and on its EU foundation models")
    if code == "ValidationException":
        return UpstreamError(502, "upstream_error", "Bedrock rejected the request (ValidationException)")
    return UpstreamError(502, "upstream_error", f"Bedrock call failed ({code or 'unknown'})")


def _inputs(i: dict) -> dict:
    req, cfg = i["req"], i["cfg"]
    return {**safe_kv(request_id=req.get("request_id"), user_ref=req["user_ref"], purpose=req["purpose"],
                      model_id=cfg.model_for(req["purpose"]), max_tokens=req["max_tokens"],
                      temperature=req.get("temperature", 0), message_count=len(req["messages"])),
            **with_text("full", system=req["system"], messages=req["messages"])}


def _outputs(o: dict | None) -> dict:
    if o is None:  # the traced call raised
        return {}
    tin, tout = o["usage"]["input_tokens"], o["usage"]["output_tokens"]
    return {**safe_kv(stop_reason=o["stop_reason"], input_tokens=tin, output_tokens=tout, latency_ms=o["latency_ms"],
                      # the key LangSmith reads to fill Total Tokens (and Cost, once the model has a price)
                      usage_metadata={"input_tokens": tin, "output_tokens": tout, "total_tokens": tin + tout}),
            **with_text("full", text=o["text"])}


@traced(name="llm.converse", run_type="llm", process_inputs=_inputs, process_outputs=_outputs)
def complete(req: dict, client, cfg: LlmConfig) -> dict:
    """llm_request.v1 -> llm_response.v1. Raises UpstreamError for every Bedrock failure."""
    rid, purpose, model_id = req.get("request_id") or uuid.uuid4().hex, req["purpose"], cfg.model_for(req["purpose"])
    t0, status, stop, tin, tout = time.monotonic(), 200, "", 0, 0
    set_run_metadata(ls_provider="amazon_bedrock", ls_model_name=model_id)
    try:
        try:
            r = client.converse(
                modelId=model_id,
                **({"system": [{"text": req["system"]}]} if req["system"] else {}),  # Converse rejects an empty text block
                messages=[{"role": m["role"], "content": [{"text": m["content"]}]} for m in req["messages"]],
                inferenceConfig={"maxTokens": req["max_tokens"], "temperature": req.get("temperature", 0)})
        except ClientError as e:
            raise _map_client_error(e, model_id, cfg.region) from None
        except CREDENTIAL_ERRORS:  # before BotoCoreError: they are subclasses, and a config error is not retryable
            raise UpstreamError(500, "internal", CREDENTIAL_MSG) from None
        except ParamValidationError:
            raise UpstreamError(502, "upstream_error", "request rejected by the Bedrock client (bad parameters)") from None
        except BotoCoreError as e:  # connection, timeout, endpoint
            raise UpstreamError(503, "upstream_unavailable", f"Bedrock unreachable ({type(e).__name__})") from None
        ms = int((time.monotonic() - t0) * 1000)
        text = "".join(b["text"] for b in r["output"]["message"]["content"] if "text" in b)
        stop, tin, tout = r["stopReason"], r["usage"]["inputTokens"], r["usage"]["outputTokens"]
        if stop not in STOP_REASONS:
            raise UpstreamError(502, "upstream_error", f"Bedrock stopped with {stop}")
        return {"schema_version": 1, "request_id": rid, "text": text, "model_id": model_id, "stop_reason": stop,
                "usage": {"input_tokens": tin, "output_tokens": tout},
                "latency_ms": int(r.get("metrics", {}).get("latencyMs", ms))}
    except UpstreamError as e:
        status = e.status
        raise
    except Exception:  # e.g. malformed reply: dispatch answers 500, so the log must not say 200
        status = 500
        raise
    finally:
        log.info("llm.call request_id=%s purpose=%s model_id=%s stop_reason=%s input_tokens=%d output_tokens=%d ms=%d status=%d",
                 rid, purpose, model_id, stop or "-", tin, tout, int((time.monotonic() - t0) * 1000), status)


def main(argv: list[str] | None = None, make_client=build_client, serve_fn=serve, env: Mapping[str, str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="llm")
    ap.add_argument("command", choices=("serve", "ask"))
    ap.add_argument("prompt", nargs="?", help="for `ask`")
    ap.add_argument("--port", type=int, default=8002)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    try:
        cfg = load_config(os.environ if env is None else env)
        client = make_client(cfg)
        if a.command == "ask":
            if not a.prompt:
                ap.error("ask needs a prompt")
            out = complete({"schema_version": 1, "user_ref": "local", "purpose": "answer", "system": "",
                            "messages": [{"role": "user", "content": a.prompt}], "max_tokens": 256}, client, cfg)
            print(out["text"])
            return 0
        serve_fn({"POST /complete": Route("llm_request.v1", "llm_response.v1", lambda r: complete(r, client, cfg))},
                 port=a.port, threaded=True, service="llm")
        return 0
    except UpstreamError as e:
        print(f"error: {e.message}", file=sys.stderr)
        return 2
    except (OSError, ValueError, ValidationError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except BotoCoreError as e:  # e.g. ProfileNotFound from a typo in AWS_PROFILE
        print(f"error: {type(e).__name__} while setting up AWS: check AWS_PROFILE, AWS_REGION and `aws sso login`",
              file=sys.stderr)
        return 2
    finally:
        flush()


if __name__ == "__main__":
    raise SystemExit(main())
