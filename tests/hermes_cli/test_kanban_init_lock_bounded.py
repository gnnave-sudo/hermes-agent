"""Tests for the bounded kanban init lock (issue #36644).

`connect()` wrapped its entire body in an unbounded blocking `flock(LOCK_EX)`
on every call. A single process stalled inside the critical section blocked the
long-lived gateway dispatcher's next-tick `connect()` forever — no timeout, no
recovery, board silently stops being worked.

Two fixes, both covered here:
1. Fast path: once a path is initialized in this process, `connect()` skips the
   cross-process init lock entirely (nothing left to serialize), so a held lock
   cannot block a steady-state connect.
2. Bounded acquire: even on first-init, `_cross_process_init_lock` retries a
   non-blocking acquire up to a deadline, then proceeds (with a WARNING) rather
   than hanging.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    db_path = kb.kanban_db_path(board="default")
    kb._INITIALIZED_PATHS.discard(str(db_path.resolve()))
    return home


def _hold_init_lock(db_path: Path):
    """Return (release_event, thread) holding the init lock.

    The ``release.wait`` timeout is only a leak guard for a test that dies
    before its ``finally`` — every test releases the lock explicitly. It must
    stay well above the slowest loaded connect() it brackets, or the holder
    exits mid-assertion and the event-based checks below flap.
    """
    holding = threading.Event()
    release = threading.Event()

    def _holder():
        with kb._cross_process_init_lock(db_path):
            holding.set()
            release.wait(timeout=30)

    t = threading.Thread(target=_holder, daemon=True)
    t.start()
    assert holding.wait(timeout=5), "holder thread never acquired the lock"
    return release, t


def test_initialized_path_connect_skips_init_lock(kanban_home):
    """A connect to an already-initialized path must not block on the init lock."""
    db_path = kb.kanban_db_path(board="default")
    # Initialize once.
    kb.connect().close()
    assert str(db_path.resolve()) in kb._INITIALIZED_PATHS

    # Hold the init lock; a fast-path connect must return while the holder
    # still owns it. The event check (not a wall-clock bound) is the real
    # assertion: a connect that blocked on the lock can only return after
    # the holder releases, which the test never asks it to do. The loose
    # upper bound is just a hang backstop — under full-suite load even the
    # fast path does real SQLite open/pragma work, so a tight sub-second
    # bound flakes without indicating any regression.
    release, t = _hold_init_lock(db_path)
    try:
        start = time.monotonic()
        kb.connect().close()
        elapsed = time.monotonic() - start
        assert t.is_alive(), "fast-path connect blocked until the lock holder exited"
        assert elapsed < 5.0, f"fast-path connect took {elapsed:.2f}s"
    finally:
        release.set()
        t.join(timeout=5)


def test_first_init_connect_is_bounded_when_lock_held(kanban_home, monkeypatch):
    """First-init connect must time out the cross-process lock and proceed,
    not hang forever, when another holder owns it."""
    monkeypatch.setattr(kb, "_INIT_LOCK_TIMEOUT_SECONDS", 0.6)
    db_path = kb.kanban_db_path(board="default")

    release, t = _hold_init_lock(db_path)
    try:
        start = time.monotonic()
        conn = kb.connect()  # path NOT yet initialized — must take the bounded path
        conn.close()
        elapsed = time.monotonic() - start
        # Boundedness is a property of the LOCK, not of total connect() time:
        # first-init work (integrity probe, WAL activation, schema + additive
        # migrations) legitimately slows under full-suite parallel load, so a
        # fixed upper wall-clock bound around the whole call flakes (observed
        # 5.0s under a 32-worker sweep with a 0.6s lock deadline). The
        # behavioral contract instead: connect() returned while the holder
        # still owns the lock (it gave up at the deadline instead of blocking
        # on the holder — the #36644 hang), and it did wait out most of the
        # configured deadline rather than skipping the lock entirely.
        assert t.is_alive(), (
            "connect() only returned after the lock holder released — the "
            "acquire was not bounded (#36644)"
        )
        assert elapsed >= 0.4, (
            f"bounded path did not wait out the 0.6s deadline ({elapsed:.2f}s)"
        )
        assert str(db_path.resolve()) in kb._INITIALIZED_PATHS
    finally:
        release.set()
        t.join(timeout=5)
