# llm
AWS Bedrock (Claude Haiku 4.5, EU inference profile) -> llm_response.v1.

llm is a thin HTTP wrapper around Bedrock's Converse API. It holds no prompts: `answer` sends system text and messages, llm maps them to the Bedrock API and maps the reply and errors back to llm_response.v1 / error.v1.

**EU guard:** the service refuses to start unless `AWS_REGION` starts with `eu-` and `BEDROCK_MODEL_ID` starts with `eu.` (an inference profile that routes only inside the EU), unless `LLM_ALLOW_NON_EU=1`. This enforces the data residency requirement for indexed pages that contain Finnish text. No credentials are ever passed in code: boto3 finds them via its standard credential chain (environment, ~/.aws/credentials, or a compute identity like an IAM role).

**Authentication:** locally, run `aws configure --profile <name>` (stores credentials in ~/.aws/credentials, not in this project), then set `.env`: `AWS_PROFILE=<name>`, `AWS_REGION=eu-west-1` or `eu-central-1`, and `BEDROCK_MODEL_ID`, e.g. `eu.anthropic.claude-haiku-4-5-20251001-v1:0` (the exact inference-profile ID from your AWS Bedrock console). A model can be gated per AWS account: Sonnet is not enabled for this account, Haiku 4.5 is. On AccessDenied, enable model access in the AWS console or try a different model. IAM needs `bedrock:InvokeModel` permission on the inference profile and on the foundation model in each EU region the profile routes to.

**Routes:** `POST /complete` accepts llm_request.v1 (system text, messages, max_tokens, temperature, purpose to choose the model), returns llm_response.v1 (text, model_id, stop_reason, usage, latency_ms). `/health` returns 200. Any other path returns 404 error.v1.

**Models:** `BEDROCK_MODEL_ID` for purpose=answer (default, used by the answer stage). `BEDROCK_MODEL_ID_JUDGE` optionally sets the model for purpose=judge (used by `evals judge`); if unset, both purposes use the default.

**Error mapping:** Throttling -> 429 `upstream_throttled`. ServiceUnavailable/ModelNotReady/ModelTimeout/InternalServer -> 503 `upstream_unavailable`. AccessDenied -> 502 `upstream_denied`. ValidationException, other codes, bad parameters or unknown stop_reason -> 502 `upstream_error`. Missing or expired credentials (including SSO) -> 500 `internal` (message suggests `aws sso login` or `aws configure --profile <name>`). Other BotoCoreError -> 503. Bedrock client uses 5 s connect timeout, 40 s read timeout, 2 attempts (about 81 s worst case); the EU guard also applies to `BEDROCK_MODEL_ID_JUDGE`.

**Logging:** one `llm.call` line per request: `llm.call request_id= purpose= model_id= stop_reason= input_tokens= output_tokens= ms= status=` on logger `llm`. Never question text or reply text.

**Tracing:** when `LANGSMITH_TRACING=true`, the `llm.converse` span records ids and token counts only (under the default `LANGSMITH_PAYLOAD=ids`). `LANGSMITH_PAYLOAD=full` would send system text, messages and reply text to LangSmith (US region unless `LANGSMITH_ENDPOINT` is set), so leave it at ids for real data. The span also returns `usage_metadata` (input, output, total tokens) and sets run metadata `ls_provider=amazon_bedrock` and `ls_model_name=<model id>`, so LangSmith fills Total Tokens. Cost stays 0 until you add a price for that model id in LangSmith (Settings, model pricing; a UI step). The span nests under the caller's `answer.answer` run through the `langsmith-trace` header (baggage is never forwarded) (see the `rag_common/tracing.py` docstring). Verify: after a live question, one trace with `llm.converse` under `answer.answer`, showing tokens and model.

Run: `uv run --package rag-llm python -m llm serve --port 8002` (default 127.0.0.1:8002, threaded, no login) or `uv run --package rag-llm python -m llm ask "prompt"` (manual smoke test, prints result then `llm.call` line).

Test: `cd services/llm && uv run pytest` (mocked Bedrock via botocore.stub, no credentials needed).

Known issues: Bedrock invocation logging is off. Only text content is supported (no images or tools). Unknown ClientError codes map to 502.
