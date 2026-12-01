"""Serve live Kraken UI tools over MCP stdio without owning any GUI process."""

from __future__ import annotations

import sys

from .live_client import LiveClient
from .live_mcp import LiveMCP, serve_live


def main() -> None:
    serve_live(LiveMCP(LiveClient()), sys.stdin.buffer, sys.stdout.buffer)


if __name__ == "__main__":
    main()
