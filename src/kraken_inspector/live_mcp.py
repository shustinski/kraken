"""Small MCP surface for the explicitly enabled working Kraken session."""

from __future__ import annotations

import base64
import json
import time
from typing import BinaryIO

from .live_client import LiveClient
from .mcp import PROTOCOL_VERSION, _read_message, _tool_spec, _write_message

TOOLS = [
    ("list_windows", "List live Hub, Contour, and NeuralImage windows", {}),
    ("inspect_window", "Inspect visible Qt elements in one window", {"window_id": {"type": "string"}}),
    (
        "perform_action",
        "Dispatch a Qt action to a previously inspected element and return observed UI; business outcome requires verification",
        {
            "element_id": {"type": "string"},
            "action": {"type": "string"},
            "value": {"type": "string"},
            "x": {"type": "number"},
            "y": {"type": "number"},
            "modifier": {"type": "string", "enum": ["", "Ctrl", "Shift"]},
        },
    ),
    ("capture_screenshot", "Capture a selected live Qt window", {"window_id": {"type": "string"}}),
    (
        "wait_for_ui",
        "Wait for visible exact text in a selected window",
        {"window_id": {"type": "string"}, "text": {"type": "string"}, "timeout": {"type": "number"}},
    ),
]

REQUIRED = {
    "inspect_window": ["window_id"],
    "perform_action": ["element_id", "action"],
    "capture_screenshot": ["window_id"],
    "wait_for_ui": ["window_id", "text"],
}


def _split_id(qualified_id: str) -> tuple[str, str]:
    process_id, separator, local_id = qualified_id.partition("|")
    if not separator or not process_id or not local_id:
        raise ValueError("Expected a process-qualified ID from list_windows or inspect_window")
    return process_id, local_id


def _signature(node: dict, window: dict) -> tuple:
    return (
        window.get("instance_id"),
        window.get("title"),
        node.get("instance_id"),
        node.get("class"),
        node.get("object_name"),
        node.get("text"),
        node.get("visible"),
        node.get("enabled"),
    )


class LiveMCP:
    def __init__(self, client: LiveClient) -> None:
        self.client = client
        self._last_nodes: dict[str, tuple] = {}

    def dispatch(self, request: object) -> dict | None:
        if not isinstance(request, dict):
            return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid request"}}
        request_id = request.get("id")
        if request_id is None:
            return None
        method = request.get("method")
        if method == "initialize":
            return self._success(
                request_id,
                {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "kraken-live", "version": "0.1.0"},
                },
            )
        if method == "ping":
            return self._success(request_id, {})
        if method == "tools/list":
            return self._success(
                request_id,
                {
                    "tools": [
                        {
                            **_tool_spec(*item),
                            "inputSchema": {
                                **_tool_spec(*item)["inputSchema"],
                                "required": REQUIRED.get(item[0], []),
                            },
                        }
                        for item in TOOLS
                    ]
                },
            )
        if method != "tools/call":
            return {"jsonrpc": "2.0", "id": request_id, "error": {"code": -32601, "message": "Method not found"}}
        params = request.get("params", {})
        if not isinstance(params, dict) or not isinstance(params.get("arguments", {}), dict):
            return {"jsonrpc": "2.0", "id": request_id, "error": {"code": -32602, "message": "Invalid arguments"}}
        name = params.get("name", "")
        args = params.get("arguments", {})
        if name not in REQUIRED and name != "list_windows" or any(key not in args for key in REQUIRED.get(name, [])):
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "error": {"code": -32602, "message": "Unknown tool or missing argument"},
            }
        try:
            result = self._call(name, args)
            if name == "capture_screenshot":
                png = result.pop("png_base64")
                return self._success(
                    request_id,
                    {
                        "content": [{"type": "image", "data": png, "mimeType": "image/png"}],
                        "structuredContent": result,
                    },
                )
            return self._success(
                request_id,
                {
                    "content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}],
                    "structuredContent": result,
                },
            )
        except (ValueError, TypeError, KeyError, RuntimeError, ConnectionError, TimeoutError, OSError) as exc:
            return self._success(
                request_id,
                {
                    "content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}],
                    "isError": True,
                },
            )

    @staticmethod
    def _success(request_id: object, value: dict) -> dict:
        return {"jsonrpc": "2.0", "id": request_id, "result": value}

    def _window(self, window_id: str) -> tuple[str, str, dict]:
        process_id, tagged_id = _split_id(window_id)
        _local_id, separator, instance_id = tagged_id.partition("@")
        if not separator or not instance_id:
            raise ValueError("Use a window ID returned by list_windows")
        response = self.client.request(process_id, {"op": "inspect"})
        window = next((item for item in response.get("windows", []) if item.get("instance_id") == instance_id), None)
        if window is None:
            raise ValueError("Window is unavailable or its ID changed")
        return process_id, window["id"], window

    def _inspect_window(self, window_id: str) -> dict:
        process_id, local_id, window = self._window(window_id)
        nodes = []
        for node in window["nodes"]:
            qualified = f"{process_id}|{node['id']}@{window['instance_id']}:{node['instance_id']}"
            self._last_nodes[qualified] = _signature(node, window)
            nodes.append({**node, "id": qualified})
        return {"id": f"{process_id}|{local_id}@{window['instance_id']}", "title": window["title"], "nodes": nodes}

    def _call(self, name: str, args: dict) -> dict:
        if name == "list_windows":
            windows = [
                {
                    "id": f"{target['process_id']}|{window['id']}@{window['instance_id']}",
                    "process_id": target["process_id"],
                    "kind": target["kind"],
                    "pid": target["pid"],
                    "title": window["title"],
                }
                for target in self.client.list_targets()
                for window in target["windows"]
            ]
            return {"windows": windows}
        if name == "inspect_window":
            return self._inspect_window(str(args["window_id"]))
        if name == "perform_action":
            element_id = str(args["element_id"])
            process_id, tagged_id = _split_id(element_id)
            _local_id, separator, identity = tagged_id.partition("@")
            if not separator:
                raise ValueError("Use an element ID returned by inspect_window")
            window_instance_id, separator, node_instance_id = identity.partition(":")
            if not separator or not window_instance_id or not node_instance_id:
                raise ValueError("Use an element ID returned by inspect_window")
            expected = self._last_nodes.get(element_id)
            if expected is None:
                raise ValueError("Inspect the element before acting")
            current = self.client.request(process_id, {"op": "inspect"})
            match = next(
                (
                    (node, window)
                    for window in current.get("windows", [])
                    for node in window["nodes"]
                    if window.get("instance_id") == window_instance_id and node.get("instance_id") == node_instance_id
                ),
                None,
            )
            if match is None or _signature(*match) != expected:
                raise ValueError("Element changed since inspection; inspect again")
            response = self.client.request(
                process_id,
                {
                    "op": "action",
                    "id": match[0]["id"],
                    "instance_id": node_instance_id,
                    "action": str(args["action"]),
                    "value": str(args.get("value", "")),
                    "x": float(args.get("x", 0.5)),
                    "y": float(args.get("y", 0.5)),
                    "modifier": str(args.get("modifier", "")),
                },
            )
            if not response.get("ok"):
                raise ValueError(str(response.get("error", "Action was rejected")))
            window_id = f"{process_id}|{match[1]['id']}@{match[1]['instance_id']}"
            try:
                observed = self._inspect_window(window_id)
            except (ConnectionError, TimeoutError, ValueError) as exc:
                observed = {"error": f"{type(exc).__name__}: {exc}"}
            return {"dispatched": True, "business_outcome_verified": False, "observed_after": observed}
        if name == "capture_screenshot":
            process_id, local_id, _window = self._window(str(args["window_id"]))
            response = self.client.request(process_id, {"op": "screenshot", "window": int(local_id[1:])})
            if "png_base64" not in response:
                raise ValueError(str(response.get("error", "Screenshot failed")))
            base64.b64decode(response["png_base64"], validate=True)
            return {"window_id": args["window_id"], "png_base64": response["png_base64"]}
        if name == "wait_for_ui":
            window_id = str(args["window_id"])
            text = str(args["text"])
            timeout = float(args.get("timeout", 10))
            if not text or not 0 < timeout <= 60:
                raise ValueError("Text is required and timeout must be between 0 and 60 seconds")
            deadline = time.monotonic() + timeout
            while True:
                window = self._inspect_window(window_id)
                if any(node["text"] == text and node["visible"] for node in window["nodes"]):
                    return {"found": True, "window_id": window_id, "text": text}
                if time.monotonic() >= deadline:
                    return {"found": False, "window_id": window_id, "text": text}
                time.sleep(0.05)
        raise ValueError(f"Unknown tool: {name}")


def serve_live(server: LiveMCP, input_stream: BinaryIO, output_stream: BinaryIO) -> None:
    while (request := _read_message(input_stream)) is not None:
        response = server.dispatch(request)
        if response is not None:
            _write_message(output_stream, response)
