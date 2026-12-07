"""Command line entry point for Kraken Agent."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import threading
from pathlib import Path


def _default_data_dir() -> Path:
    override = os.environ.get("KRAKEN_AGENT_DATA")
    if override:
        return Path(override)
    return Path.home() / ".kraken" / "agent"


def main() -> int:
    from kraken_core.process_lifetime import bind_child_process_lifetime

    parser = argparse.ArgumentParser(description="Kraken durable local plugin agent")
    parser.add_argument("--independent", action="store_true", help="Keep working after Hub exits")
    parser.add_argument("--data-dir", type=Path, default=_default_data_dir())
    parser.add_argument("--host", default="127.0.0.1", choices=("127.0.0.1", "::1"))
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--token", help="One-time control token; generated when omitted")
    parser.add_argument("--plugins-config", type=Path, help="JSON operation-to-command registry")
    parser.add_argument("--connection-file", type=Path)
    parser.add_argument("--server-url", help="Kraken Server URL for remote worker mode")
    parser.add_argument("--server-token", help="Revocable machine token (or KRAKEN_AGENT_TOKEN)")
    parser.add_argument("--lease-seconds", type=int, default=60)
    parser.add_argument("--daemon", choices=("contour", "neuralimage"), help="Run this plugin's machine worker")
    parser.add_argument("--profile", type=Path, help="Local JSON profile for the plugin daemon")
    parser.add_argument("--autostart", choices=("enable", "disable"), help="Configure Windows sign-in startup")
    parser.add_argument("--execute-lease", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.daemon:
        from .compute_daemon import daemon_main

        if not args.profile:
            parser.error("--daemon requires --profile")
        return daemon_main(args)
    if args.profile or args.autostart or args.execute_lease:
        parser.error("--profile, --autostart and --execute-lease require --daemon")
    bind_child_process_lifetime(independent=args.independent)
    from .runner import PluginRegistry, SubprocessPluginRunner
    from .service import AgentControlServer

    args.data_dir.mkdir(parents=True, exist_ok=True)
    if args.server_url:
        if args.plugins_config is None:
            raise SystemExit("--plugins-config is required in server worker mode")
        token = (args.server_token or os.environ.get("KRAKEN_AGENT_TOKEN") or "").strip()
        if not token:
            raise SystemExit("--server-token or KRAKEN_AGENT_TOKEN is required")
        from .server_worker import ServerAgentWorker

        worker = ServerAgentWorker(
            server_url=args.server_url,
            token=token,
            data_dir=args.data_dir,
            registry=PluginRegistry.from_json(args.plugins_config),
            lease_seconds=args.lease_seconds,
        )
        try:
            worker.run_forever()
        except KeyboardInterrupt:
            worker.stop()
        return 0

    control = AgentControlServer.create(args.data_dir / "jobs.sqlite3", token=args.token)
    control.host = args.host
    control.port = args.port
    recovered = control.store.resume_interrupted()
    httpd = control.build_http_server()
    runner = None
    runner_thread = None
    if args.plugins_config is not None:
        runner = SubprocessPluginRunner(
            control.store,
            args.data_dir / "staging",
            PluginRegistry.from_json(args.plugins_config),
        )
        runner_thread = threading.Thread(
            target=runner.run_forever,
            name="kraken-agent-worker",
            daemon=True,
        )
        runner_thread.start()
    if args.connection_file is not None:
        args.connection_file.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{args.connection_file.name}.",
            suffix=".tmp",
            dir=args.connection_file.parent,
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                json.dump(
                    {
                        "api_version": "v1",
                        "pid": os.getpid(),
                        "url": f"http://{args.host}:{control.port}",
                        "token": control.token,
                    },
                    stream,
                    ensure_ascii=False,
                )
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_name, args.connection_file)
            try:
                os.chmod(args.connection_file, 0o600)
            except OSError:
                pass
        finally:
            Path(temporary_name).unlink(missing_ok=True)
    print(f"Kraken Agent listening on http://{args.host}:{control.port}; recovered={recovered}")
    try:
        httpd.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        if runner is not None:
            runner.stop()
        if runner_thread is not None:
            runner_thread.join(timeout=10)
        httpd.server_close()
        if args.connection_file is not None:
            args.connection_file.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
