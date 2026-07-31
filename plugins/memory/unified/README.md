# Unified Memory Tree provider for Hermes

Routes Hermes memory reads/writes through the Unified Platform Memory Tree,
so Hermes conversations and explicit facts share the same vault as OpenClaw,
CSL, documents, and manual notes.

## Activation

1. Set the memory provider in `$HERMES_HOME/config.yaml`:

   ```yaml
   memory:
     provider: unified
     unified:
       base_url: http://127.0.0.1:8200
       tenant_id: hermes
   ```

2. Add the Unified API key to `$HERMES_HOME/.env`:

   ```bash
   UNIFIED_API_KEY=<hermes-mapped-key>
   ```

   The key must be mapped to the `hermes` tenant in the Unified Platform
   `EVAN_API_KEY_TENANTS` setting, e.g.:

   ```bash
   EVAN_API_KEY_TENANTS=${API_KEY}:telegram,${HERMES_API_KEY}:hermes
   ```

## Tools exposed to the agent

- `unified_search` — semantic search across the Memory Tree
- `unified_add` — store an explicit fact or note
- `unified_list` — list recent memories

## How it works

- `sync_turn()` stores each user/assistant turn as a `chat` source.
- `queue_prefetch()` / `prefetch()` recall relevant context before each turn.
- Explicit agent tool calls write `manual` sources.
