"""Regression tests: a timed-out / interrupted foreground command's process
tree must actually die — kill, not abandon.

Incident 2026-08-22: a terminal tool call ran a Python heredoc whose child
buffered ~54 GB of piped psql output until the kernel OOM-killed it.  The
sequential-tool executor "timed out" the call at 420s, but Python threads
cannot be killed, so abandonment left the subprocess tree running.  The
backstop that MUST terminate the tree is the environment-level path:
``_wait_for_process`` (timeout / interrupt bit) -> ``_kill_process`` ->
process-group SIGTERM -> SIGKILL escalation.

Also locked in here: the intentional opposite behavior — a process the user
explicitly detaches (``setsid ... & disown``) gets its own process group and
must NOT be killed when the foreground command times out.
"""
import json
import os
import re
import signal
import threading
import time

import pytest

from tools.environments.local import LocalEnvironment
from tools.interrupt import set_interrupt


@pytest.fixture(autouse=True)
def _isolate_hermes_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "logs").mkdir(exist_ok=True)


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, PermissionError):
        return False


def _pgid_still_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)  # signal 0 = existence check
        return True
    except ProcessLookupError:
        return False


def _wait_for_pgid_exit(pgid: int, timeout: float = 15.0) -> bool:
    """Wait for a process group to disappear (SIGTERM -> SIGKILL chain)."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _pgid_still_alive(pgid):
            return True
        time.sleep(0.1)
    return not _pgid_still_alive(pgid)


@pytest.fixture
def local_env():
    env = LocalEnvironment(cwd="/tmp")
    try:
        yield env
    finally:
        env.cleanup()


class TestTimeoutKillsProcessGroup:
    """Env-level timeout must terminate the whole foreground process group."""

    def test_timeout_kills_sigterm_ignoring_child(self, local_env):
        """A child that ignores SIGTERM must still die via SIGKILL escalation."""
        cmd = (
            "python3 -c \"import signal,time,os; "
            "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            "print('PGID', os.getpgrp(), flush=True); time.sleep(300)\" & wait"
        )
        t0 = time.monotonic()
        result = local_env.execute(cmd, timeout=2, bounded_capture=True)
        elapsed = time.monotonic() - t0

        assert result["returncode"] == 124
        # 2s timeout + SIGTERM grace + SIGKILL escalation; the loose upper
        # bound rides out loaded CI runners (the pre-fix failure mode is a
        # 300s hang, so anything in tens of seconds is a pass).
        assert elapsed < 20.0, f"timeout path took {elapsed:.1f}s"
        m = re.search(r"PGID (\d+)", result["output"])
        assert m, f"child pgid marker missing from output: {result['output']!r}"
        pgid = int(m.group(1))
        assert _wait_for_pgid_exit(pgid), (
            f"process group {pgid} is STILL ALIVE after the env-level timeout "
            f"fired — the timeout abandoned the command instead of killing it "
            f"(2026-08-22 OOM incident class)"
        )

    def test_executor_abandon_interrupt_kills_process_group(self, local_env):
        """The sequential-tool timeout path abandons the worker thread and sets
        its interrupt bit; the poll loop must observe it and kill the group."""
        holder: dict = {}
        worker = threading.Thread(
            target=lambda: holder.setdefault(
                "result",
                local_env.execute(
                    "python3 -c \"import time,os; "
                    "print('PGID', os.getpgrp(), flush=True); time.sleep(300)\"",
                    timeout=300,
                    bounded_capture=True,
                ),
            ),
            daemon=True,
        )
        worker.start()
        time.sleep(1.5)  # let the spawn happen and the poll loop start
        assert worker.ident is not None
        set_interrupt(True, worker.ident)  # what the executor does on timeout
        try:
            worker.join(timeout=15.0)
            assert not worker.is_alive(), "worker did not exit after interrupt"
            result = holder["result"]
            assert result["returncode"] == 130
            m = re.search(r"PGID (\d+)", result["output"])
            assert m, f"child pgid marker missing from output: {result['output']!r}"
            pgid = int(m.group(1))
            assert _wait_for_pgid_exit(pgid), (
                f"process group {pgid} survived the executor-abandon interrupt"
            )
        finally:
            set_interrupt(False, worker.ident)


class TestDetachedProcessSurvivesTimeout:
    """INTENTIONAL design: explicitly detached processes (``setsid ... &
    disown``) get their own session/process group precisely so that Hermes
    never kills them — a restarted uvicorn must outlive the tool call.  A
    timed-out foreground pipeline dies; the detached sibling must not."""

    @pytest.mark.live_system_guard_bypass  # kills a deliberately detached
    # (setsid) child, which by design lives outside the test process subtree
    def test_setsid_disown_not_group_killed(self, local_env, tmp_path):
        pid_file = tmp_path / "detached.pid"
        detached_pid = None
        try:
            cmd = (
                f"setsid python3 -c \"import os,time,pathlib; "
                f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid())); "
                f"time.sleep(60)\" > /dev/null 2>&1 < /dev/null & disown; sleep 300"
            )
            result = local_env.execute(cmd, timeout=3)
            assert result["returncode"] == 124  # foreground pipeline timed out

            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and not pid_file.exists():
                time.sleep(0.05)
            assert pid_file.exists(), "detached child never started"
            detached_pid = int(pid_file.read_text().strip())

            assert _pid_alive(detached_pid), (
                f"detached setsid process {detached_pid} was killed along with "
                f"the timed-out foreground group — this breaks the documented "
                f"`setsid ... & disown` survival contract (issue #8340)"
            )
        finally:
            if detached_pid is not None:
                try:
                    os.kill(detached_pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass


class TestToolCallTimeoutPropagation:
    """End-to-end: the terminal tool's ``timeout`` argument must bound the
    actual process lifetime (kill), not just the caller's patience."""

    def test_tool_call_timeout_bounds_process_lifetime(self):
        from tools.terminal_tool import cleanup_all_environments, terminal_tool

        try:
            t0 = time.monotonic()
            result = json.loads(terminal_tool(
                command='python3 -c "import time; time.sleep(300)"',
                timeout=2,
                force=True,
                task_id="test-tool-timeout-propagation",
            ))
            elapsed = time.monotonic() - t0

            assert result.get("exit_code") == 124, f"unexpected result: {result!r}"
            assert elapsed < 20.0, (
                f"terminal(timeout=2) returned after {elapsed:.1f}s — the "
                f"tool-call timeout did not propagate to the environment"
            )
        finally:
            cleanup_all_environments()
