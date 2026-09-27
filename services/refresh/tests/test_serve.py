"""Subprocess-level gate tests for `refresh serve`: the one place the scheduler thread, the HTTP
server and the SIGTERM/SIGINT handler actually run together. Kept to a small number of tests (see
README "Known limits"): most correctness is covered by fast in-process tests elsewhere."""
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from conftest import set_control

SRC = str(Path(__file__).resolve().parents[1] / "src")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _get(url: str, timeout: float = 1.0):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.status, json.loads(r.read())


@pytest.fixture
def serve_env(fake_uv, root, data_dir):
    control, calls = fake_uv
    env = {**os.environ, "DATA_DIR": str(data_dir), "RAG_ROOT": str(root), "CONFLUENCE_SPACE_ID": "1"}
    env["PYTHONPATH"] = SRC + os.pathsep + env.get("PYTHONPATH", "")
    return env, control, calls


def test_health_answers_before_startup_acl_job_finishes(serve_env):
    env, control, calls = serve_env
    set_control(control, "ingest:acl", sleep=2)  # the startup acl job runs slowly
    port = _free_port()
    p = subprocess.Popen([sys.executable, "-m", "refresh", "serve", "--port", str(port)], env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.monotonic() + 5
        ok = False
        while time.monotonic() < deadline:
            try:
                status, _ = _get(f"http://127.0.0.1:{port}/health")
                ok = status == 200
                break
            except (urllib.error.URLError, ConnectionError):
                time.sleep(0.05)
        assert ok, "/health never answered"
        # At this point the slow startup acl job (2s sleep) is very likely still running: /health
        # answered on the main thread independently of the scheduler thread.
        assert not (control / "calls.jsonl").exists() or len(calls()) <= 1
    finally:
        p.terminate()
        p.wait(timeout=10)


def test_sigint_exits_130(serve_env):
    env, control, calls = serve_env
    set_control(control, "ingest:acl", sleep=10)
    port = _free_port()
    p = subprocess.Popen([sys.executable, "-m", "refresh", "serve", "--port", str(port)], env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            try:
                _get(f"http://127.0.0.1:{port}/health")
                break
            except (urllib.error.URLError, ConnectionError):
                time.sleep(0.05)
        time.sleep(0.3)
        p.send_signal(signal.SIGINT)
        code = p.wait(timeout=15)
        assert code == 130
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()


def test_sigterm_kills_running_stage_and_exits_143(serve_env):
    """Item 11: the fake child sleeps far longer (90s) than any plausible handler+grace-period
    completion, and writes its own PID before sleeping. The old version of this test used a 10s
    sleep with a 12s bound: since ONLY the parent (`refresh serve`) receives the test's SIGTERM
    (signals are not automatically propagated to unrelated child processes), a version of the
    handler that did nothing at all would still let the PARENT exit quickly via os._exit(), making
    the test pass while the child silently lived on as an orphan -- exactly what the security
    review flagged: a child holding the Confluence token must not survive unsupervised past the
    parent's exit. This version asserts the CHILD's own PID is actually gone, not just that the
    test function returned quickly."""
    env, control, calls = serve_env
    set_control(control, "ingest:acl", sleep=90)
    port = _free_port()
    p = subprocess.Popen([sys.executable, "-m", "refresh", "serve", "--port", str(port)], env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            try:
                _get(f"http://127.0.0.1:{port}/health")
                break
            except (urllib.error.URLError, ConnectionError):
                time.sleep(0.05)
        pid_file = control / "last_pid.txt"
        pid_deadline = time.monotonic() + 5
        while not pid_file.exists() and time.monotonic() < pid_deadline:
            time.sleep(0.05)
        assert pid_file.exists(), "fake child never recorded its PID"
        child_pid = int(pid_file.read_text())
        assert _pid_alive(child_pid)  # sanity: it really is running before we signal anything

        t0 = time.monotonic()
        p.send_signal(signal.SIGTERM)
        code = p.wait(timeout=20)
        elapsed = time.monotonic() - t0
        assert code == 143
        assert elapsed < 15  # killed well before the fake's 90s sleep would finish on its own
        # The real assertion: the CHILD process itself, not just the parent, is gone. A handler
        # that did nothing would still let the parent exit via os._exit() within this same bound.
        assert not _pid_alive(child_pid)
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()


def test_kill_current_stage_with_retry_catches_a_pgid_that_appears_late():
    """Item 3: simulates SIGTERM landing in the exact race window between execute_job()'s
    stop_event check passing and the scheduler thread actually recording the spawned stage's pgid
    (current_pgid[0] is still None on the first pass). A real child process is spawned via
    start_new_session=True (its own process group, like run_stage's real children); current_pgid
    is only populated with its pgid AFTER the retry loop's first pass would already have run and
    found nothing to kill. The retry must still find and kill it on a later pass."""
    import subprocess as sp

    proc = sp.Popen(["sleep", "30"], start_new_session=True)
    pgid = os.getpgid(proc.pid)
    current_pgid = [None]  # nothing to kill on pass 1

    class LateSpawningThread:
        """Stands in for the real scheduler thread: stays "alive" (so the retry loop keeps
        polling) until the child has actually been reaped (mirroring run_stage's real
        on_spawn(None), called once proc.wait() returns: without this, a later pass would
        re-signal an already-dead, possibly PID-recycled group). pgid only appears on the THIRD
        poll: a caller that calls .join() only ONCE (a single one-shot check, the old bug) never
        sees it at all, whereas the real retry loop (many short join() calls) reaches poll 3."""
        def __init__(self):
            self.polls = 0
            self.done = False

        def is_alive(self):
            return not self.done

        def join(self, timeout):
            self.polls += 1
            if self.polls == 3:
                current_pgid[0] = pgid  # the race: pgid appears only after several passes
            elif proc.poll() is not None:
                current_pgid[0] = None  # real on_spawn(None): the stage has been reaped
                self.done = True
            time.sleep(0.01)  # keep the test fast; real poll_s is passed explicitly below

    try:
        from refresh.__main__ import kill_current_stage_with_retry
        kill_current_stage_with_retry(current_pgid, LateSpawningThread(), overall_deadline_s=5, poll_s=0.05)
        proc.wait(timeout=5)
        assert not _pid_alive(proc.pid)  # actually killed, not orphaned
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def test_kill_current_stage_with_retry_logs_when_it_gives_up(caplog):
    """Round-5 item 2: if the retry loop hits its overall deadline with the scheduler thread still
    alive, an operator must see a log line naming the pgid (or "unknown")."""
    from refresh.__main__ import kill_current_stage_with_retry

    class NeverFinishes:
        def is_alive(self):
            return True

        def join(self, timeout):
            time.sleep(0.01)

    with caplog.at_level("ERROR", logger="refresh"):
        kill_current_stage_with_retry([None], NeverFinishes(), overall_deadline_s=0.05, poll_s=0.02)
    assert any("refresh.shutdown_timeout" in r.message for r in caplog.records)
    assert any("pgid=unknown" in r.message for r in caplog.records)


def test_deliberate_break_single_shot_kill_misses_a_late_appearing_pgid():
    """Confirms the test above is real by calling the REAL kill_current_stage_with_retry with
    `scheduler_thread=None` (its while-loop condition is `scheduler_thread is not None and
    .is_alive()`, so this degenerates it to exactly one immediate check-then-give-up, the same
    shape as the old single-shot logic): a background timer sets current_pgid[0] 0.2s later,
    simulating the pgid appearing only after the one-shot check already ran. The real function's
    only remaining catch-all (the final SIGKILL check) fires immediately, before the timer, and so
    still misses it -- exactly the old bug."""
    import subprocess as sp
    import threading as th
    from refresh.__main__ import kill_current_stage_with_retry

    proc = sp.Popen(["sleep", "30"], start_new_session=True)
    pgid = os.getpgid(proc.pid)
    current_pgid = [None]  # the break: still None at the single, immediate check point
    timer = th.Timer(0.2, lambda: current_pgid.__setitem__(0, pgid))
    timer.start()
    try:
        kill_current_stage_with_retry(current_pgid, None, overall_deadline_s=5, poll_s=0.05)
        assert _pid_alive(proc.pid)  # the break: orphaned, still running (pgid appeared too late)
    finally:
        timer.cancel()
        proc.kill()
        proc.wait()


def test_get_status_validates_and_post_status_returns_404(serve_env):
    """Item 5: GET /status on a real running worker validates against index_status.v1, and POST
    /status (an unsupported method for that route) returns 404."""
    from rag_common import check
    env, control, calls = serve_env
    port = _free_port()
    p = subprocess.Popen([sys.executable, "-m", "refresh", "serve", "--port", str(port)], env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            try:
                _get(f"http://127.0.0.1:{port}/health")
                break
            except (urllib.error.URLError, ConnectionError):
                time.sleep(0.05)
        status, body = _get(f"http://127.0.0.1:{port}/status")
        assert status == 200
        check(body, "index_status.v1")

        req = urllib.request.Request(f"http://127.0.0.1:{port}/status", data=b"{}", method="POST")
        try:
            urllib.request.urlopen(req, timeout=2)
            assert False, "POST /status should have failed with 404"
        except urllib.error.HTTPError as e:
            assert e.code == 404
    finally:
        p.terminate()
        p.wait(timeout=10)


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # exists, just not ours to signal (should not happen for our own child)
