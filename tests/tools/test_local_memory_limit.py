"""Tests for ``terminal.max_memory_mb`` — the RLIMIT_AS guardrail for local
command execution.

Incident 2026-08-22: a terminal command's child buffered ~54 GB of piped
psql output and grew until the kernel OOM-killer fired, taking down the
whole gateway service.  ``terminal.max_memory_mb`` (default 8192) caps the
address space of every locally spawned command tree — foreground
(``LocalEnvironment._run_bash``) and background
(``ProcessRegistry.spawn_local``) — so a runaway child dies at the cap
instead.  0 / null disables the cap.
"""
import os
import time

import pytest

from tools.environments.local import (
    LocalEnvironment,
    _memory_limit_prelude,
    _read_terminal_memory_limit_mb,
)

_RLIMIT_PROBE = "python3 -c 'import resource; print(resource.getrlimit(resource.RLIMIT_AS)[0])'"
_DEFAULT_LIMIT_MB = 8192


@pytest.fixture(autouse=True)
def _isolate_hermes_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "logs").mkdir(exist_ok=True)
    return tmp_path


def _write_config(home, max_memory_mb) -> None:
    (home / "config.yaml").write_text(
        f"terminal:\n  max_memory_mb: {max_memory_mb}\n"
    )


@pytest.fixture
def local_env():
    env = LocalEnvironment(cwd="/tmp")
    try:
        yield env
    finally:
        env.cleanup()


@pytest.mark.linux_only  # RLIMIT_AS enforcement is Linux-only; macOS/Windows intentionally apply no cap
class TestMemoryLimitConfig:
    """The configured cap lands on the spawned command tree as RLIMIT_AS."""

    def test_default_limit_applied(self, _isolate_hermes_home, local_env):
        result = local_env.execute(_RLIMIT_PROBE, timeout=10)
        assert result["returncode"] == 0
        assert result["output"].strip() == str(_DEFAULT_LIMIT_MB * 1024 * 1024)

    def test_configured_limit_applied(self, _isolate_hermes_home):
        _write_config(_isolate_hermes_home, 300)
        env = LocalEnvironment(cwd="/tmp")
        try:
            result = env.execute(_RLIMIT_PROBE, timeout=10)
            assert result["returncode"] == 0
            assert result["output"].strip() == str(300 * 1024 * 1024)
        finally:
            env.cleanup()

    def test_zero_disables_limit(self, _isolate_hermes_home):
        import resource

        _write_config(_isolate_hermes_home, 0)
        env = LocalEnvironment(cwd="/tmp")
        try:
            result = env.execute(_RLIMIT_PROBE, timeout=10)
            assert result["returncode"] == 0
            assert result["output"].strip() == str(int(resource.RLIM_INFINITY))
        finally:
            env.cleanup()

    def test_invalid_value_falls_back_to_default(self, _isolate_hermes_home):
        _write_config(_isolate_hermes_home, "banana")
        env = LocalEnvironment(cwd="/tmp")
        try:
            result = env.execute(_RLIMIT_PROBE, timeout=10)
            assert result["returncode"] == 0
            assert result["output"].strip() == str(_DEFAULT_LIMIT_MB * 1024 * 1024)
        finally:
            env.cleanup()

    def test_reader_is_cheap_and_config_driven(self, _isolate_hermes_home):
        """No config file -> default; explicit 0 -> disabled (None)."""
        assert _read_terminal_memory_limit_mb() == _DEFAULT_LIMIT_MB
        _write_config(_isolate_hermes_home, 0)
        assert _read_terminal_memory_limit_mb() is None
        assert _memory_limit_prelude(None) == ""
        assert _memory_limit_prelude(256) == "ulimit -v 262144 2>/dev/null || true"


@pytest.mark.linux_only  # RLIMIT_AS kill signature requires the Linux-enforced cap
class TestMemoryLimitKill:
    """A command exceeding the cap dies, and the result says why."""

    def test_allocator_killed_with_clear_note(self, _isolate_hermes_home):
        _write_config(_isolate_hermes_home, 256)
        env = LocalEnvironment(cwd="/tmp")
        try:
            result = env.execute(
                "python3 -c 'x = bytearray(600*1024*1024); print(\"allocated\")'",
                timeout=30,
            )
            assert result["returncode"] != 0
            assert "allocated" not in result["output"]
            assert "MemoryError" in result["output"]
            assert "exceeded the local terminal memory limit" in result["output"]
            assert "max_memory_mb" in result["output"]
        finally:
            env.cleanup()

    def test_clean_run_gets_no_note(self, _isolate_hermes_home):
        _write_config(_isolate_hermes_home, 256)
        env = LocalEnvironment(cwd="/tmp")
        try:
            result = env.execute("echo hello", timeout=10)
            assert result["returncode"] == 0
            assert result["output"].strip() == "hello"
            assert "memory limit" not in result["output"]
        finally:
            env.cleanup()

    def test_background_spawn_applies_limit(self, _isolate_hermes_home):
        """Sibling path: process_registry.spawn_local (background=true) must
        apply the same cap — background processes have no timeout backstop."""
        from tools.process_registry import ProcessRegistry

        _write_config(_isolate_hermes_home, 300)
        registry = ProcessRegistry()
        session = registry.spawn_local(
            f"{_RLIMIT_PROBE}", cwd="/tmp", task_id="mem-limit-bg-test"
        )
        try:
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                poll = registry.poll(session.id)
                if poll["status"] == "exited":
                    break
                time.sleep(0.1)
            poll = registry.poll(session.id)
            assert poll["status"] == "exited"
            assert poll["exit_code"] == 0
            assert str(300 * 1024 * 1024) in poll["output_preview"]
        finally:
            registry.kill_process(session.id)


class TestMemoryLimitNoteHeuristic:
    """The result annotation fires only on a memory-kill signature while the
    cap is active — never on clean runs, and never when no cap is in effect."""

    @staticmethod
    def _env(limit_mb):
        env = object.__new__(LocalEnvironment)
        env._memory_limit_mb = limit_mb
        return env

    def test_note_on_shell_signal_exit_code(self):
        # bash reports a SIGKILLed foreground child as exit 128+9 = 137.
        result = {"output": "", "returncode": 137}
        self._env(512)._apply_memory_limit_note(result)
        assert "exceeded the local terminal memory limit" in result["output"]

    def test_note_on_memory_error_output(self):
        result = {"output": "Traceback ...\nMemoryError\n", "returncode": 1}
        self._env(512)._apply_memory_limit_note(result)
        assert "exceeded the local terminal memory limit" in result["output"]

    def test_no_note_without_limit(self):
        result = {"output": "Traceback ...\nMemoryError\n", "returncode": 1}
        self._env(None)._apply_memory_limit_note(result)
        assert "memory limit" not in result["output"]

    def test_no_note_on_success(self):
        result = {"output": "ok", "returncode": 0}
        self._env(512)._apply_memory_limit_note(result)
        assert result["output"] == "ok"

    def test_no_note_on_unrelated_failure(self):
        result = {"output": "python3: can't open file\n", "returncode": 2}
        self._env(512)._apply_memory_limit_note(result)
        assert "memory limit" not in result["output"]
