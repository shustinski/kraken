# Live Kraken MCP Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Connect an MCP client to the user's live Hub, Contour, and NeuralImage Qt windows without starting or stopping the user's applications.

**Architecture:** Keep the isolated Inspector unchanged. Add a live session registry and opt-in host in Hub; reuse the existing authenticated Qt bridge in each interactive process. A separate stdio MCP discovers endpoints, routes window-qualified actions, and reports observed UI state separately from action dispatch.

**Tech Stack:** Python 3.14, PyQt6 `QLocalServer`/`QLocalSocket`, JSON-lines MCP, pytest/pytest-qt.

**Spec:** `docs/superpowers/specs/2026-12-01-live-kraken-mcp-design.md`

## Global Constraints

- Preserve all current project data, account permissions, and the isolated Inspector safety boundary.
- No new dependencies. No MCP tool may stop Hub, plugins, Agent, or Server.
- Only interactive Hub, Contour, and NeuralImage; Kraken Admin and headless workers excluded.
- Live control is off on startup and requires an explicit Hub UI action.
- A queued Qt event is never reported as a confirmed business outcome.

## Review Focus

- Stale registration after a process crash: list skips it and action fails clearly; covered in Task 1.
- A second process with the same app type: target IDs distinguish it and no action is routed by title alone; covered in Task 2.
- Revocation while a plugin remains open: its endpoint rejects old requests; covered in Task 3.
- A managed headless plugin launch: it does not publish an endpoint; covered in Task 4.
- An MCP client disconnect: all app windows stay running; covered in Task 5.

---

### Task 1: Live session discovery and authenticated request routing

**Files:**
- Create: `src/kraken_inspector/live_registry.py` (per-user descriptor, endpoint registration and validation)
- Create: `src/kraken_inspector/live_client.py` (authenticated `QLocalSocket` request, discovery, window and process selection)
- Test: `tests/test_live_inspector_registry.py`

**Interfaces:**
- `LiveRegistry.start_hub() -> LiveSession`, `register_process(kind: str, socket_name: str) -> ProcessRegistration`, `close()`; process registration uses an unguessable ID.
- `LiveClient.list_targets() -> list[dict]`, `request(process_id: str, payload: dict) -> dict`.

- [ ] Write tests for a live Hub descriptor, duplicate plugin kinds, invalid token, stale process file, missing root, and atomic cleanup.
- [ ] Run the focused tests and observe expected failures.
- [ ] Implement the minimal registry and client, using OS user data storage and random capability/socket names. Require a valid live Hub handshake before trusting a descriptor.
- [ ] Run the focused tests and confirm pass.

### Task 2: Live MCP surface

**Files:**
- Create: `src/kraken_inspector/live_mcp.py` (separate MCP dispatch)
- Create: `src/kraken_inspector/live_main.py` (stdio entry point, never owns GUI processes)
- Modify: `pyproject.toml` (new entry point)
- Test: `tests/test_live_inspector_mcp.py`

**Interfaces:**
- MCP tools: `list_windows`, `inspect_window`, `perform_action`, `capture_screenshot`, `wait_for_ui`.
- Process and window IDs are qualified; action targets use the same process generation as the preceding inspection.

- [ ] Write protocol tests for tools, process-qualified routing, ambiguous or stale targets, error replies, and no shutdown on stream close.
- [ ] Run tests and observe expected failures.
- [ ] Implement the live MCP by reusing the existing JSON-lines transport, with only the live tools above.
- [ ] Run focused tests and confirm pass.

### Task 3: Hub opt-in and revocation

**Files:**
- Create: `src/kraken_inspector/live_host.py` (start/stop bridge and registry in the Qt thread)
- Modify: `src/kraken_hub/presentation/qt/parts/run_manager_gui.py` (visible enable/disable action and lifecycle)
- Modify: `src/kraken_inspector/bridge.py` (optional live-active check and bounded request behavior)
- Test: `tests/test_live_inspector_hub.py`

- [ ] Write Qt tests proving off-by-default, enable produces an inspectable Hub, disable rejects subsequent requests, and restart does not persist enablement.
- [ ] Run tests and observe expected failures.
- [ ] Implement UI action and host with random per-session capability, one active bridge, atomic descriptor, and deterministic cleanup.
- [ ] Run focused tests and confirm pass.

### Task 4: Interactive plugin registration

**Files:**
- Modify: `src/kraken_hub/composition/app.py` (pass live session context to interactive managed plugin children)
- Modify: `plugins/contour/src/contour/application/cli.py` (bridge only after interactive Qt app creation)
- Modify: `plugins/neuralimage/src/neuralimage/main.py` and `plugins/neuralimage/src/neuralimage/kraken_bridge.py` (bridge on both interactive entry paths)
- Test: `tests/test_live_inspector_plugins.py`

- [ ] Write tests for both interactive plugin paths, headless exclusion, duplicate instances, child process exit, and revocation while child remains open.
- [ ] Run tests and observe expected failures.
- [ ] Register each plugin bridge on its Qt thread, publish a distinct process descriptor, and tear down on exit or Hub disable.
- [ ] Run focused tests and confirm pass.

### Task 5: Client configuration, real workflows, and final validation

**Files:**
- Modify: `opencode.jsonc` (separate live MCP entry; preserve isolated Inspector)
- Modify: `docs/inspector.md` or create `docs/live-mcp.md` (enablement, clients, limitations, verification semantics)
- Test: `tests/test_live_inspector_integration.py`

- [ ] Write integration tests for client disconnect without app shutdown and real Hub/Contour/NeuralImage window routing; add the three spec workflows where test fixtures permit.
- [ ] Run tests and observe expected failures.
- [ ] Complete any missing UI interactions required by the named workflows, then configure the live MCP separately in OpenCode and document a generic Codex stdio setup.
- [ ] Run focused tests, existing Inspector tests, relevant plugin tests, lint/format checks, and `graphify update .`.
- [ ] Inspect the final diff, compare each spec acceptance item to evidence, and report unverified live workflows explicitly.
