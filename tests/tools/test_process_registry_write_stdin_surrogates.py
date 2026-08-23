"""Sibling regression test for #79178: background-PTY stdin must round-trip
surrogateescape content instead of crashing on the strict UTF-8 encode."""
import shlex
import time

import pytest

from tools.process_registry import ProcessRegistry


def test_write_stdin_pty_surrogateescape_roundtrip(tmp_path):
    registry = ProcessRegistry()
    out = tmp_path / "out.bin"
    script = tmp_path / "read_stdin.py"
    # readline(): a PTY never delivers EOF, so read one line (canonical mode
    # delivers it after the newline we send).
    script.write_text(
        f"import sys\nopen({str(out)!r}, 'wb').write(sys.stdin.buffer.readline())\n"
    )
    session = registry.spawn_local(
        f"python3 {shlex.quote(str(script))}",
        cwd=str(tmp_path),
        use_pty=True,
    )
    if session._pty is None:
        registry.kill_process(session.id)
        pytest.skip("ptyprocess not available; PTY path not exercised")
    try:
        result = registry.write_stdin(
            session.id, b"\xff".decode("utf-8", "surrogateescape") + "\n"
        )
        assert result["status"] == "ok", result
        # Poll for the CONTENT, not just existence: the child's
        # ``open(out, 'wb')`` creates the file before its buffered write
        # flushes, so under suite load an exists()-only poll can observe an
        # empty file that fills in a moment later.
        deadline = time.monotonic() + 10
        data = b""
        while time.monotonic() < deadline:
            if out.exists():
                data = out.read_bytes()
                if data:
                    break
            time.sleep(0.05)
        assert data == b"\xff\n"
    finally:
        registry.kill_process(session.id)
