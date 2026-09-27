import subprocess
import threading
from pathlib import Path

import httpx
import pytest
from rag_common import http as h

from chat.__main__ import main

ROOT = Path(__file__).resolve().parents[3]
CIT = [
    {"n": 1, "chunk_id": "c1", "page_id": "11", "url": "https://x/11", "title": "Jenkins"},
    {"n": 2, "chunk_id": "c2", "page_id": "11", "url": "https://x/11", "title": "Jenkins"},
    {"n": 3, "chunk_id": "c3", "page_id": "22", "url": "https://x/22", "title": "Deploy"},
]


def resp(**kw):
    base = {"schema_version": 1, "request_id": "r1", "answer": "Run sync [1][2] then deploy [3].", "refused": False,
            "citations": CIT, "prompt_version": "answer.v1", "model_id": "m",
            "timings_ms": {"retrieve": 1, "llm": 2, "total": 3}}
    return {**base, **kw}


REFUSED = resp(answer="", refused=True, refusal_reason="model_declined", citations=[])
REFUSED.pop("model_id")


@pytest.fixture
def fake(monkeypatch):
    """Fake answer service on a real loopback socket (rag_common.http.make_server, port 0)."""
    seen, out = [], {"r": resp()}

    def handler(req):
        seen.append(req)
        if isinstance(out["r"], h.UpstreamError):
            raise out["r"]
        return {**out["r"], "request_id": req["request_id"]}

    srv = h.make_server({"POST /answer": h.Route("answer_request.v1", "answer_response.v1", handler)})
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    monkeypatch.setenv("ANSWER_URL", f"http://127.0.0.1:{srv.server_address[1]}")
    monkeypatch.delenv("CHAT_USER_REF", raising=False)
    yield seen, out
    srv.shutdown()
    srv.server_close()


def test_answered_prints_answer_and_deduped_sources(fake, capsys):
    seen, _ = fake
    assert main(["ask", "How to sync?"]) == 0
    text = capsys.readouterr().out
    assert "Run sync [1][2] then deploy [3]." in text
    assert text.split("Sources:\n")[1].splitlines() == ["[1][2] Jenkins - https://x/11", "[3] Deploy - https://x/22"]
    assert seen[0]["user_ref"] == "local" and seen[0]["question"] == "How to sync?"


def test_user_ref_from_env(fake, monkeypatch):
    seen, _ = fake
    monkeypatch.setenv("CHAT_USER_REF", "abhi-1")
    assert main(["ask", "q?"]) == 0
    assert seen[0]["user_ref"] == "abhi-1"


def test_refused_prints_message_and_no_sources(fake, capsys):
    _, out = fake
    out["r"] = REFUSED
    assert main(["ask", "q?"]) == 0
    text = capsys.readouterr().out
    assert "can't answer" in text and "do not contain the answer" in text and "Reason:" not in text and "Sources" not in text


def test_answer_down_is_friendly_exit_2(fake, capsys):
    _, out = fake
    out["r"] = h.UpstreamError(503, "upstream_unavailable", "llm down")
    assert main(["ask", "q?"]) == 2
    cap = capsys.readouterr()
    assert "answer service unavailable at http://127.0.0.1:" in cap.err and "Traceback" not in cap.err and cap.out == ""


def test_connection_refused_is_friendly(monkeypatch, capsys):
    monkeypatch.setenv("ANSWER_URL", "http://127.0.0.1:1")  # nothing listens on port 1
    assert main(["ask", "q?"]) == 2
    assert "answer service unavailable" in capsys.readouterr().err


def test_email_user_ref_rejected_before_any_request(monkeypatch, capsys):
    def boom(request):
        raise AssertionError("transport called")
    monkeypatch.setenv("CHAT_USER_REF", "a@b.com")
    client = httpx.Client(transport=httpx.MockTransport(boom))
    assert main(["ask", "q?"], client=client) == 2
    assert "CHAT_USER_REF" in capsys.readouterr().err


def test_contract_broken_response_is_friendly(monkeypatch, capsys):
    monkeypatch.setenv("ANSWER_URL", "http://x:1")
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"nope": 1})))
    assert main(["ask", "q?"], client=client) == 2
    assert "bad request or response" in capsys.readouterr().err


def test_loop_asks_until_blank(fake, monkeypatch, capsys):
    seen, _ = fake
    lines = iter(["one?", "two?", ""])
    monkeypatch.setattr("builtins.input", lambda _="": next(lines))
    assert main([]) == 0
    assert [s["question"] for s in seen] == ["one?", "two?"]


def test_loop_ends_on_ctrl_d(fake, monkeypatch):
    def eof(_=""):
        raise EOFError
    monkeypatch.setattr("builtins.input", eof)
    assert main([]) == 0


def test_no_text_written_or_logged(fake, tmp_path, monkeypatch, caplog):
    monkeypatch.chdir(tmp_path)
    caplog.set_level("DEBUG")
    main(["ask", "secret question?"])
    assert list(tmp_path.iterdir()) == []
    assert "secret question" not in caplog.text and "Run sync" not in caplog.text


def test_ctrl_c_at_prompt_is_clean_130(fake, monkeypatch, capsys):
    def kbd(_=""):
        raise KeyboardInterrupt
    monkeypatch.setattr("builtins.input", kbd)
    assert main([]) == 130
    assert "Traceback" not in capsys.readouterr().err


def test_ctrl_c_while_waiting_for_answer_is_clean_130(monkeypatch, capsys):
    def kbd(request):
        raise KeyboardInterrupt
    monkeypatch.setenv("ANSWER_URL", "http://x:1")
    assert main(["ask", "q?"], client=httpx.Client(transport=httpx.MockTransport(kbd))) == 130
    assert "Traceback" not in capsys.readouterr().err


def test_invalid_url_is_friendly_exit_2(monkeypatch, capsys):
    monkeypatch.setenv("ANSWER_URL", "http://127.0.0.1:8003:9")
    assert main(["ask", "q?"]) == 2
    assert "not a valid URL" in capsys.readouterr().err


def test_terminal_escapes_stripped_from_answer_title_and_url(fake, capsys):
    _, out = fake
    esc = "\x1b]0;pwn\x07\x1b[31m"
    bad = [{**CIT[0], "title": "T" + esc, "url": "https://x/1" + esc}]
    out["r"] = resp(answer="ok" + esc + "\tkeep\nline [1]", citations=bad)
    assert main(["ask", "q?"]) == 0
    text = capsys.readouterr().out
    assert "\x1b" not in text and "\x07" not in text and "\x9b" not in text
    assert "ok" in text and "\tkeep\nline" in text


def test_clean_keeps_newline_tab_drops_c0_c1():
    from chat.__main__ import clean
    assert clean("a\nb\tc\x00\x1b\x7f\x9bd") == "a\nb\tcd"


SCRIPT = ROOT / "scripts" / "local_stack.sh"
BASH = "/bin/bash"


@pytest.fixture
def stack(tmp_path):
    """A copy of the script in tmp_path with its own fake .env (never the real repo .env)."""
    (tmp_path / "scripts").mkdir()
    sh = tmp_path / "scripts" / "local_stack.sh"
    sh.write_text(SCRIPT.read_text())
    (tmp_path / ".env").write_text("ANSWER_MIN_SCORE=\n")

    def run(*args, env=None, **kw):
        return subprocess.run([BASH, str(sh), *args], capture_output=True, text=True, cwd="/", timeout=20,
                              env={"PATH": "/usr/bin:/bin", **(env or {})}, **kw)
    run.root, run.sh = tmp_path, sh
    return run


def test_script_syntax():
    assert subprocess.run(["bash", "-n", str(SCRIPT)]).returncode == 0


def test_dry_run_plan_and_absolute_data_dir(stack):
    r = stack("--dry-run", env={"DATA_DIR": "rel/data"})
    assert r.returncode == 0, r.stderr
    assert f"DATA_DIR={stack.root}/rel/data" in r.stdout  # relative DATA_DIR made absolute
    for s in ("retrieve serve --mode hybrid --port 8001", "llm serve --port 8002", "answer serve --port 8003",
              "chat serve --port 8004", "refresh serve --port 8005", "[chat-ui]", "[refresh]", "up -d"):
        assert s in r.stdout


def test_dry_run_chat_ui_url_override_and_loopback_only(stack):
    r = stack("--dry-run", env={"CHAT_UI_URL": "http://127.0.0.1:9123"})
    assert "chat serve --port 9123  -> http://127.0.0.1:9123/health" in r.stdout
    assert stack("--dry-run", env={"CHAT_UI_URL": "http://0.0.0.0:8004"}).returncode == 64


def test_dry_run_min_score_selects_rerank_and_absolute_kept(stack):
    r = stack("--dry-run", env={"DATA_DIR": "/abs/d", "ANSWER_MIN_SCORE": "0.3"})
    assert "DATA_DIR=/abs/d " in r.stdout and "--mode hybrid+rerank" in r.stdout


def test_script_refuses_non_loopback_url(stack):
    r = stack("--dry-run", env={"ANSWER_URL": "http://0.0.0.0:8003"})
    assert r.returncode == 64 and "127.0.0.1" in r.stderr


def test_trailing_slash_url_refused(stack):
    r = stack("--dry-run", env={"ANSWER_URL": "http://127.0.0.1:8003/"})
    assert r.returncode == 64


def test_dotenv_is_parsed_not_executed(stack):
    # a hostile .env: the command substitution must not run
    tmp_path = stack.root
    (tmp_path / ".env").write_text(f'BEDROCK_MODEL_ID="$(touch {tmp_path}/pwned)"\nSECRET_TOKEN=abc\nANSWER_URL="http://127.0.0.1:9003"\n')
    r = stack("--dry-run")
    assert r.returncode == 0 and not (tmp_path / "pwned").exists()
    assert "9003" in r.stdout and "abc" not in r.stdout  # .env value used, secrets never printed


def test_unknown_arg_rejected(stack):
    assert stack("bogus").returncode == 64


def test_stop_without_pid_file_says_nothing_to_stop(stack):
    r = stack("stop", env={"DATA_DIR": str(stack.root / "d")})
    assert r.returncode == 0 and "nothing to stop" in r.stdout and "stack stopped" not in r.stdout


def test_start_without_curl_fails_clearly(stack, tmp_path):
    bin_ = tmp_path / "nobin"
    bin_.mkdir()
    (bin_ / "dirname").symlink_to("/usr/bin/dirname")
    r = subprocess.run([BASH, str(stack.sh)], capture_output=True, text=True, cwd="/", timeout=20,
                       env={"PATH": str(bin_), "DATA_DIR": str(tmp_path / "d")})
    assert r.returncode != 0 and "curl is required" in r.stderr


def test_stale_pid_file_is_detected_and_unrelated_pid_never_killed(stack, tmp_path):
    victim = subprocess.Popen(["sleep", "60"])  # a live, unrelated process that a stale file points at
    try:
        d = tmp_path / "d"
        (d / "logs").mkdir(parents=True)
        dead = subprocess.Popen(["true"]); dead.wait()
        (d / "logs" / "stack.pids").write_text(f"{dead.pid}\n{victim.pid} 8001\n")
        env = {"DATA_DIR": str(d)}
        r = stack(env=env, input="n\n")
        assert r.returncode == 1 and "stale PID file" in r.stderr
        r = stack("stop", env=env)
        assert r.returncode == 0 and victim.poll() is None  # command is `sleep 60`, not `serve --port 8001`
        assert not (d / "logs" / "stack.pids").exists()
    finally:
        victim.kill(); victim.wait()


FAKE_UV = """#!/bin/bash
# fake `uv run ... serve --port N`: records its environment, marks the port healthy, then idles
# (dies after 3s if $MARK/die holds the port). The script starts children with `env -i`, so MARK is baked in and flags are files.
MARK=@MARK@
port="${@: -1}"; env > "$MARK/env.$port"; touch "$MARK/up.$port"
if [[ "$(cat "$MARK/die" 2>/dev/null)" == "$port" ]]; then sleep 3; rm -f "$MARK/up.$port"; exit 3; fi
sleep 300 & c=$!; echo $c > "$MARK/child.$port"
[[ -f "$MARK/orphan" ]] && { touch "$MARK/orphaned.$port"; trap 'rm -f "$MARK/up.$port"; exit 0' TERM; wait; }  # like real uv: dies alone, child lives on
trap 'kill $c; rm -f "$MARK/up.$port"; exit 0' TERM; wait
"""
FAKE_CURL = """#!/bin/bash
url="${@: -1}"; port="${url##*:}"; port="${port%%/*}"
[[ -f "$MARK/up.$port" ]] && exit 0 || exit 7
"""


@pytest.fixture
def fakestack(stack, tmp_path):
    bin_, mark = tmp_path / "bin", tmp_path / "mark"
    bin_.mkdir(); mark.mkdir(); (tmp_path / "services" / "retrieve").mkdir(parents=True)
    for name, body in (("uv", FAKE_UV.replace("@MARK@", str(mark))), ("curl", FAKE_CURL), ("docker", "#!/bin/bash\nexit 0\n")):
        (bin_ / name).write_text(body); (bin_ / name).chmod(0o755)
    env = {"PATH": f"{bin_}:/usr/bin:/bin", "MARK": str(mark), "DATA_DIR": str(tmp_path / "d"),
           "RETRIEVE_URL": "http://127.0.0.1:18001", "LLM_URL": "http://127.0.0.1:18002",
           "ANSWER_URL": "http://127.0.0.1:18003", "CHAT_UI_URL": "http://127.0.0.1:18004",
           "REFRESH_URL": "http://127.0.0.1:18005", "WAIT_SECS": "10"}
    return env, mark


def _start(stack, env):
    return subprocess.Popen([BASH, str(stack.sh)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd="/", env=env)


def _wait_ready(p):
    out = ""
    for line in p.stdout:
        out += line
        if line.startswith("ready."):
            return out
    raise AssertionError(f"never ready: {out} {p.stderr.read()}")


def test_stop_from_second_shell_ends_the_start_process(stack, fakestack):
    env, mark = fakestack
    p = _start(stack, env)
    try:
        _wait_ready(p)
        pids = Path(env["DATA_DIR"], "logs", "stack.pids")
        assert pids.read_text().splitlines()[0] == str(p.pid)  # owner PID first
        r = stack("stop", env={"PATH": env["PATH"], "DATA_DIR": env["DATA_DIR"], "MARK": env["MARK"]})
        assert "stack stopped" in r.stdout
        assert p.wait(timeout=10) == 143  # its own trap ran, so no orphaned `sleep` loop
        assert not pids.exists()
    finally:
        if p.poll() is None:
            p.kill()


def test_stop_kills_chat_ui_and_ready_line_prints_its_url(stack, fakestack):
    env, mark = fakestack
    p = _start(stack, env)
    try:
        assert "chat UI: http://127.0.0.1:18004" in _wait_ready(p)
        assert (mark / "up.18004").exists()
        stack("stop", env={"PATH": env["PATH"], "DATA_DIR": env["DATA_DIR"], "MARK": env["MARK"]})
        p.wait(timeout=10)
        assert not (mark / "up.18004").exists()  # the fake's TERM trap removes its marker
    finally:
        if p.poll() is None:
            p.kill()


def test_missing_chat_ui_url_uses_default_port(stack):
    r = stack("--dry-run")
    assert "http://127.0.0.1:8004/health" in r.stdout


def test_stop_kills_retrieve_shaped_command_and_its_child(stack, fakestack):
    env, mark = fakestack
    (mark / "orphan").write_text("1")
    p = _start(stack, env)
    try:
        _wait_ready(p)
        child = int((mark / "child.18001").read_text())
        assert (mark / "orphaned.18001").exists()  # the orphan branch of the fake uv really ran
        r = stack("stop", env={"PATH": env["PATH"], "DATA_DIR": env["DATA_DIR"], "MARK": env["MARK"]})
        assert "stack stopped" in r.stdout
        p.wait(timeout=10)
        import os, time
        for _ in range(30):
            try:
                os.kill(child, 0)
            except ProcessLookupError:
                break
            time.sleep(0.1)
        else:
            os.kill(child, 9)
            raise AssertionError("child of the uv wrapper survived stop")
    finally:
        if p.poll() is None:
            p.kill()


def test_kill_children_matches_retrieve_command_line(stack, tmp_path):
    """Direct check of the verification: `serve --mode M --port N` is ours, an unrelated command is not."""
    d = tmp_path / "d"; (d / "logs").mkdir(parents=True)
    mine = subprocess.Popen(["python3", "-c", "import time; time.sleep(60)", "serve", "--mode", "hybrid", "--port", "18001"])
    other = subprocess.Popen(["sleep", "61"])
    try:
        import time; time.sleep(0.3)
        (d / "logs" / "stack.pids").write_text(f"999999\n{mine.pid} 18001\n{other.pid} 18001\n")
        stack("stop", env={"DATA_DIR": str(d)})
        assert mine.wait(timeout=5) is not None and other.poll() is None
    finally:
        other.kill(); other.wait()
        if mine.poll() is None:
            mine.kill()


def test_sigint_exits_130_and_removes_pid_file(stack, fakestack):
    import signal
    env, _ = fakestack
    p = _start(stack, env)
    try:
        _wait_ready(p)
        p.send_signal(signal.SIGINT)
        assert p.wait(timeout=10) == 130
        assert not Path(env["DATA_DIR"], "logs", "stack.pids").exists()
    finally:
        if p.poll() is None:
            p.kill()


def test_loop_exits_when_a_service_dies(stack, fakestack):
    env, mark = fakestack
    (mark / "die").write_text("18003")
    p = _start(stack, env)
    try:
        _wait_ready(p)
        assert p.wait(timeout=15) == 1
        assert not Path(env["DATA_DIR"], "logs", "stack.pids").exists()
    finally:
        if p.poll() is None:
            p.kill()


def test_start_refuses_when_port_already_answers(stack, fakestack):
    env, mark = fakestack
    (mark / "up.18001").touch()  # something already serves retrieve's port
    r = subprocess.run([BASH, str(stack.sh)], capture_output=True, text=True, cwd="/", timeout=20, env=env)
    assert r.returncode == 1 and "already answers" in r.stderr


SENTINELS = {"CONFLUENCE_API_TOKEN": "sentinel-confluence-token", "CONFLUENCE_EMAIL": "you@example.com",
             "LANGSMITH_API_KEY": "sentinel-langsmith-key"}
PORTS = {"retrieve": 18001, "llm": 18002, "answer": 18003, "chat-ui": 18004, "refresh": 18005}


def _child_envs(stack, fakestack, dotenv, caller=None):
    """Start the fake stack with `dotenv` as .env, return {service: {KEY: value}} as each fake child saw it."""
    env, mark = fakestack
    (stack.root / ".env").write_text(dotenv)
    p = _start(stack, {**env, **(caller or {})})
    try:
        _wait_ready(p)
        return {n: dict(l.split("=", 1) for l in (mark / f"env.{port}").read_text().splitlines() if "=" in l)
                for n, port in PORTS.items()}
    finally:
        stack("stop", env={"PATH": env["PATH"], "DATA_DIR": env["DATA_DIR"]})
        p.wait(timeout=10)


DOTENV = ("CONFLUENCE_API_TOKEN=sentinel-confluence-token\nCONFLUENCE_EMAIL=you@example.com\n"
          "LANGSMITH_API_KEY=sentinel-langsmith-key\nAWS_PROFILE=demo\nSTRAY_SETTING=stray\n"
          "CHAT_USER_REF=tester\nDATABASE_URL=postgresql://u@127.0.0.1/db\n"
          "RETRIEVE_PRINCIPAL=account:test-owner\nRETRIEVE_ACL_MAX_AGE_S=900\nACL_PSEUDONYM_KEY=test-pseudonym-key\n")


def test_children_get_only_their_allowlisted_env(stack, fakestack):
    envs = _child_envs(stack, fakestack, DOTENV)
    blob = "\n".join(f"{k}={v}" for name, e in envs.items() for k, v in e.items() if name != "refresh")
    for name, value in SENTINELS.items():  # the Confluence keys and values reach only refresh (its ingest child)
        if name.startswith("CONFLUENCE"):
            assert all(name not in e for n, e in envs.items() if n != "refresh") and value not in blob
    assert envs["refresh"]["CONFLUENCE_API_TOKEN"] == "sentinel-confluence-token"
    assert envs["refresh"]["CONFLUENCE_EMAIL"] == "you@example.com"
    assert all("STRAY_SETTING" not in e for e in envs.values())  # allowlist, not denylist
    assert all("MARK" not in e for e in envs.values())
    assert {n for n, e in envs.items() if "LANGSMITH_API_KEY" in e} == {"retrieve", "llm", "answer"}
    assert "LANGSMITH_API_KEY" not in envs["refresh"]  # refresh: no LANGSMITH_*, no AWS_*
    assert {n for n, e in envs.items() if "AWS_PROFILE" in e} == {"llm"}
    assert {n for n, e in envs.items() if "DATABASE_URL" in e} == {"retrieve", "refresh"}
    for k in ("RETRIEVE_PRINCIPAL", "RETRIEVE_ACL_MAX_AGE_S", "ACL_PSEUDONYM_KEY"):  # the access settings: retrieve only
        assert {n for n, e in envs.items() if k in e} == {"retrieve"}
    assert envs["retrieve"]["RETRIEVE_PRINCIPAL"] == "account:test-owner"
    assert "PATH" in envs["chat-ui"]  # base keys still pass
    data_dir = Path(fakestack[0]["DATA_DIR"])
    assert envs["retrieve"]["DATA_DIR"] == str(data_dir) and envs["answer"]["DATA_DIR"] == str(data_dir)
    assert envs["refresh"]["DATA_DIR"] == str(data_dir)
    assert "DATA_DIR" not in envs["chat-ui"] and "DATA_DIR" not in envs["llm"]
    assert envs["answer"]["RETRIEVE_URL"] == "http://127.0.0.1:18001" and envs["answer"]["LLM_URL"] == "http://127.0.0.1:18002"
    assert envs["chat-ui"]["ANSWER_URL"] == "http://127.0.0.1:18003" and envs["chat-ui"]["CHAT_USER_REF"] == "tester"


def test_key_only_in_callers_shell_is_not_passed_unless_allowlisted(stack, fakestack):
    caller = {"CONFLUENCE_API_TOKEN": "sentinel-confluence-token", "CONFLUENCE_EMAIL": "you@example.com",
              "SOME_CALLER_SECRET": "sentinel-caller-secret", "VIRTUAL_ENV": "/nowhere", "AWS_SESSION_TOKEN": "sentinel-aws"}
    envs = _child_envs(stack, fakestack, "ANSWER_MIN_SCORE=\n", caller)
    for name, e in envs.items():
        if name == "refresh":
            continue  # refresh allowlists CONFLUENCE_*: a value set only in the caller's shell still reaches it
        assert not {"CONFLUENCE_API_TOKEN", "CONFLUENCE_EMAIL", "SOME_CALLER_SECRET", "VIRTUAL_ENV"} & set(e)
    assert not {"SOME_CALLER_SECRET", "VIRTUAL_ENV"} & set(envs["refresh"])
    assert envs["refresh"]["CONFLUENCE_API_TOKEN"] == "sentinel-confluence-token"
    assert envs["llm"]["AWS_SESSION_TOKEN"] == "sentinel-aws"  # llm reads AWS credentials from the caller only
    assert all("AWS_SESSION_TOKEN" not in envs[n] for n in ("retrieve", "answer", "chat-ui", "refresh"))


def test_dry_run_lists_key_names_never_values(stack):
    (stack.root / ".env").write_text(DOTENV)
    r = stack("--dry-run", env={"CONFLUENCE_API_TOKEN": "sentinel-confluence-token"})
    assert r.returncode == 0, r.stderr
    for v in ("sentinel-confluence-token", "sentinel-langsmith-key", "you@example.com", "demo", "postgresql://u"):
        assert v not in r.stdout
    lines = {l.split("]")[0][1:]: l for l in r.stdout.splitlines() if "env keys:" in l}
    assert "LANGSMITH_API_KEY" in lines["retrieve"] and "LANGSMITH_API_KEY" in lines["answer"]
    assert "LANGSMITH_API_KEY" not in lines["chat-ui"] and "AWS_PROFILE" in lines["llm"] and "AWS_PROFILE" not in lines["answer"]
    for name in ("retrieve", "llm", "answer", "chat-ui"):
        assert "CONFLUENCE_API_TOKEN" not in lines[name] and "CONFLUENCE_EMAIL" not in lines[name]
    assert "CONFLUENCE_API_TOKEN" in lines["refresh"] and "CONFLUENCE_EMAIL" in lines["refresh"]
    assert "LANGSMITH_API_KEY" not in lines["refresh"] and "AWS_PROFILE" not in lines["refresh"]


def test_retrieve_mode_is_validated_before_it_can_shift_svc_fields(stack):
    r = stack("--dry-run", env={"RETRIEVE_MODE": "hybrid|CONFLUENCE_API_TOKEN"})
    assert r.returncode == 64 and "RETRIEVE_MODE" in r.stderr
    assert stack("--dry-run", env={"RETRIEVE_MODE": "bogus"}).returncode == 64
    ok = stack("--dry-run", env={"RETRIEVE_MODE": "hybrid+rerank"})
    assert ok.returncode == 0 and "--mode hybrid+rerank --port 8001" in ok.stdout


def test_repo_path_with_pipe_refused(tmp_path):
    d = tmp_path / "a|b"; (d / "scripts").mkdir(parents=True)
    (d / "scripts" / "local_stack.sh").write_text(SCRIPT.read_text())
    r = subprocess.run([BASH, str(d / "scripts" / "local_stack.sh"), "--dry-run"], capture_output=True, text=True, cwd="/",
                       env={"PATH": "/usr/bin:/bin"})
    assert r.returncode == 64


def test_new_non_secret_keys_pass_and_hf_token_does_not(stack, fakestack):
    caller = {"HF_TOKEN": "sentinel-hf", "XDG_CACHE_HOME": "/x", "HF_HUB_CACHE": "/h", "AWS_CA_BUNDLE": "/ca", "LANGSMITH_WORKSPACE_ID": "w"}
    envs = _child_envs(stack, fakestack, "ANSWER_MIN_SCORE=\n", caller)
    assert all("HF_TOKEN" not in e and e["XDG_CACHE_HOME"] == "/x" for e in envs.values())
    assert envs["retrieve"]["HF_HUB_CACHE"] == "/h" and "HF_HUB_CACHE" not in envs["llm"]
    assert envs["refresh"]["HF_HUB_CACHE"] == "/h"  # refresh's embed child also needs the HF cache dirs
    assert envs["llm"]["AWS_CA_BUNDLE"] == "/ca" and "AWS_CA_BUNDLE" not in envs["retrieve"]
    assert "AWS_CA_BUNDLE" not in envs["refresh"]  # refresh: no AWS_* (B1)
    assert "LANGSMITH_WORKSPACE_ID" in envs["answer"] and "LANGSMITH_WORKSPACE_ID" not in envs["chat-ui"]
    assert "LANGSMITH_WORKSPACE_ID" not in envs["refresh"]


def test_refresh_gets_its_own_config_and_space_id_but_no_retrieve_settings(stack, fakestack):
    dotenv = DOTENV + "CONFLUENCE_SPACE_ID=99\nINGEST_DELTA_OVERLAP_S=600\nREFRESH_ACL_INTERVAL_S=120\n"
    envs = _child_envs(stack, fakestack, dotenv)
    assert envs["refresh"]["CONFLUENCE_SPACE_ID"] == "99"
    assert envs["refresh"]["INGEST_DELTA_OVERLAP_S"] == "600"
    assert envs["refresh"]["REFRESH_ACL_INTERVAL_S"] == "120"
    for k in ("RETRIEVE_PRINCIPAL", "RETRIEVE_ACL_MAX_AGE_S", "ACL_PSEUDONYM_KEY"):
        assert k not in envs["refresh"]
    assert "CONFLUENCE_SPACE_ID" not in envs["retrieve"] and "CONFLUENCE_SPACE_ID" not in envs["chat-ui"]
