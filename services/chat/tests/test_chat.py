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
    assert "can't answer" in text and "do not contain the answer" in text and "Sources" not in text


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
              "chat serve --port 8004", "[chat-ui]", "up -d"):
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
# fake `uv run ... serve --port N`: marks the port healthy, then idles (dies after 3s if FAKE_DIE matches the port)
port="${@: -1}"; touch "$MARK/up.$port"
if [[ "${FAKE_DIE:-}" == "$port" ]]; then sleep 3; rm -f "$MARK/up.$port"; exit 3; fi
sleep 300 & c=$!; echo $c > "$MARK/child.$port"
[[ -n "${FAKE_ORPHAN:-}" ]] && { trap 'rm -f "$MARK/up.$port"; exit 0' TERM; wait; }  # like real uv: dies alone, child lives on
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
    for name, body in (("uv", FAKE_UV), ("curl", FAKE_CURL), ("docker", "#!/bin/bash\nexit 0\n")):
        (bin_ / name).write_text(body); (bin_ / name).chmod(0o755)
    env = {"PATH": f"{bin_}:/usr/bin:/bin", "MARK": str(mark), "DATA_DIR": str(tmp_path / "d"),
           "RETRIEVE_URL": "http://127.0.0.1:18001", "LLM_URL": "http://127.0.0.1:18002",
           "ANSWER_URL": "http://127.0.0.1:18003", "CHAT_UI_URL": "http://127.0.0.1:18004", "WAIT_SECS": "10"}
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
    p = _start(stack, {**env, "FAKE_ORPHAN": "1"})
    try:
        _wait_ready(p)
        child = int((mark / "child.18001").read_text())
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
    env, _ = fakestack
    p = _start(stack, {**env, "FAKE_DIE": "18003"})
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
