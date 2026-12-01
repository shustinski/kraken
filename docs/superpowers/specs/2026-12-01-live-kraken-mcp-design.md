# Live Kraken MCP for Hub, Contour, and NeuralImage

## Intent

Let an assistant in Codex or a local model in OpenCode inspect and perform the same interactive work as the signed-in user in the user's working Kraken session. The connection covers Kraken Hub and the interactive Contour and NeuralImage windows launched from it. Kraken Admin is outside this project. The assistant must see the result of an action before reporting that the user's goal was achieved.

## Current state and constraints

The existing `kraken_inspector` MCP starts and owns an isolated Hub, optionally with disposable Server and Agent processes. Its Qt bridge runs inside that Hub process; it cannot see plugin windows in separate processes. The current `opencode.jsonc` points to this test-only MCP. Keep this test path and its isolation guarantee intact.

Hub launches managed plugins as subprocesses. Contour and NeuralImage each create their own `QApplication`; NeuralImage has both desktop and headless paths. Only interactive paths should host a UI bridge. The running application must load the new code before it can host a bridge, so the first use after installation requires restarting Hub and already-open plugin windows. Thereafter, an enabled live connection must not create another Hub, switch account, or replace project data.

## Approaches

1. **Chosen: in-process bridges plus one live MCP.** Reuse the Qt bridge protocol in each interactive process. A separate MCP stdio server discovers the live processes, routes requests by process/window, and leaves their lifecycle alone. This gives Qt-level element inspection and works with both Codex and OpenCode. It requires a one-time application restart and explicit connection management.
2. **Windows desktop automation.** Attach to arbitrary existing windows without changing Kraken. It can work before a restart, but element targeting and modal/native window behavior are less predictable, and it introduces a separate Windows-only automation stack.
3. **Server API only.** Stable for some project operations, but cannot represent the current state of Contour/NeuralImage editors or operate their interactive tools.

## Interaction model

- Add an explicit **Enable local assistant control** action in the Hub UI. The Hub displays whether control is on, offers a stop action, and states that enabled MCP clients can act as the current user. The state is off at startup unless the user explicitly enables it again. A live MCP started while control is off reports that no live session is available.
- Enabling creates a random per-session capability and per-process local endpoint. Store a discovery descriptor under the current user's local Kraken application data, not in the repository or project. The descriptor identifies the Hub instance and available plugin endpoints; it must be replaced atomically and removed on normal shutdown. The capability is never logged. Validate a live endpoint before trusting a descriptor, so stale files cannot attach to a different session. Protect local access with the existing bridge token check and user-scoped OS storage/access where supported. Document that a program running as the same OS user with access to the capability can act as that user in Kraken.
- The Hub passes the session capability/discovery location only to interactive Contour and NeuralImage children it launches while control is enabled. Each child registers when its Qt event loop is ready and unregisters on exit. Headless workers, Kraken Admin, and unrelated plugin processes do not register. If a plugin is already running before enablement, the UI shows it as unavailable until restarted (or a later, explicitly designed attach mechanism exists).
- Give every process a stable session-scoped identity and every visible window a process-qualified identity. An MCP call must name its target process/window explicitly when more than one match exists. Element IDs remain ephemeral: inspect immediately before acting, reject IDs from an earlier process generation, and give a clear stale-target error.
- Expose a small live tool set first: list sessions/windows, inspect a selected window, perform a supported UI action, capture a screenshot, and wait for an observable UI condition. Keep development-only tools such as `start_server`, `inject_fault`, random exploration, and `stop_hub` out of the live MCP. The live MCP never owns or stops a Kraken process.
- Reuse `InspectorBridge` widget traversal and event delivery where sound, but separate transport/discovery from the isolated Inspector session. Do not pretend that `scheduled: true` means success: report dispatch separately, then re-inspect/wait and show the observed state. For operations whose effect is not observable in widget state, use a focused semantic readback through an existing application/service API, or report that the effect is unverified.
- Preserve the current user's ordinary permission checks and confirmation dialogs. Do not bypass them through privileged server credentials. File dialogs, custom canvases, drag operations, and plugin-specific editors will need targeted capabilities when the generic Qt action set cannot express the workflow. Add those against real workflows, not as speculative universal commands.

## Boundaries and failure behavior

- A stale descriptor, token mismatch, closed process, disconnected server, or disabled Hub is a visible error; do not silently launch a new session or retry against another user/project.
- Do not expose passwords or other masked fields in inspection, screenshots, recordings, or action payloads. The existing bridge already redacts masked line edits and rejects typing into them; extend coverage only where real fields reveal a gap.
- Keep request sizes, response sizes, timeouts, and concurrent connections bounded so an MCP client cannot freeze the GUI by sending large or indefinite requests. UI access stays on each process's Qt thread.
- A live MCP connection ending does not stop Hub or plugins. Turning control off invalidates the capability and closes all registered endpoints; process exit removes its registration. Concurrent MCP clients share the current UI and may interfere with each other; serialize actions per target and surface conflicts/stale state rather than promising isolation.

## Acceptance and evidence

1. Open a real signed-in Hub with existing project data, enable control, connect with an MCP client, open the current project's frame matrix, and confirm the expected project and frame list are visible. Closing the client leaves Hub and project state running.
2. In a disposable project fixture, launch Contour from a selected frame in Hub, select that frame in Contour, run its normal recognition action, and inspect the resulting frame status or contours. Launch interactive NeuralImage from Hub, select a staged input, run its normal recognition action, and inspect its result view or output status. Verify that actions target those process windows, not a second Hub or a headless worker. These workflows set the minimum capability bar for the first usable release; unsupported canvas or dialog interactions discovered here must be implemented, not marked as successful by a queued click.
3. Disable control and verify all three targets become unavailable; restart Hub and verify control is off. Verify stale descriptors, incorrect capability, duplicate windows, process restart, and disconnected plugin produce clear errors.
4. Verify that the original isolated Inspector tests still pass and cannot attach to the live session. Test protocol routing and capability checks at unit level, Qt process registration/action at integration level, and the three named workflows end to end. Distinguish event dispatch from confirmed business outcome in reported evidence.
5. Document OpenCode and Codex MCP configuration for the live server separately from the test Inspector. No dependency on a particular local model is required; any compatible MCP client uses the same interface.

## Builder decisions and limits

The builder may choose the smallest suitable on-disk descriptor format, endpoint naming, and UI menu placement consistent with current project conventions. Prefer existing PyQt and standard-library facilities; add no package solely for discovery. Determine the actual packaging location of shared bridge code and confirm packaged Contour/NeuralImage builds can import it before implementation. Do not claim literal coverage of every possible Kraken action from the initial generic tool set: demonstrate the named workflows, then extend specific unsupported interactions as they are encountered.
