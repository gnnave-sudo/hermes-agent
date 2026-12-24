"""Contract: foreign-harness manifest dirs are skipped, not parsed.

.antigravity-plugin and .muse-plugin carry another tool's plugin.json
convention that can never validate as an Agent Plugins v1 manifest; parsing
them on every discovery pass only spams warnings (same category as the
.claude/.codex/.cursor/.devin/.kimi dirs, #101962).

Invariant: discovery skips every foreign-harness dir, old and new alike.
"""

from hermes_cli.plugin_identity import (
    _FOREIGN_HARNESS_MANIFEST_DIRS,
    is_skipped_plugin_dir,
)

_NEW_DIRS = (".antigravity-plugin", ".muse-plugin")
_EXISTING_DIRS = (
    ".claude-plugin",
    ".codex-plugin",
    ".cursor-plugin",
    ".devin-plugin",
    ".kimi-plugin",
)


def test_new_foreign_harness_dirs_in_set():
    for d in _NEW_DIRS:
        assert d in _FOREIGN_HARNESS_MANIFEST_DIRS


def test_new_foreign_harness_dirs_skipped():
    for d in _NEW_DIRS:
        assert is_skipped_plugin_dir(d)


def test_existing_foreign_harness_dirs_still_skipped():
    for d in _EXISTING_DIRS:
        assert d in _FOREIGN_HARNESS_MANIFEST_DIRS
        assert is_skipped_plugin_dir(d)