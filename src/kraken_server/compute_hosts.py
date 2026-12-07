"""Registration and admission rules shared by the two compute profiles."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
import re
from typing import Any

import sqlalchemy as sa

from kraken_core.compute_resources import ComputeResources, PLUGIN_OPERATIONS

from .agent_auth import AgentIdentity
from kraken_manager.domain.pipeline import PipelineResources

PROFILE_TTL = timedelta(seconds=90)


def _validate_host_id(value: Any) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", value):
        raise ValueError("Invalid compute host ID")
    return value


def validate_host_selection(value: Any) -> tuple[str, ...]:
    if not isinstance(value, (tuple, list)) or not 1 <= len(value) <= 1024:
        raise ValueError("Select between 1 and 1024 compute hosts")
    selected = tuple(_validate_host_id(item) for item in value)
    if len(set(selected)) != len(selected):
        raise ValueError("Duplicate compute host ID")
    return selected


def profile_identity(host_id: Any, plugin_id: Any, agent: AgentIdentity) -> tuple[str, str]:
    host = _validate_host_id(host_id)
    if not isinstance(plugin_id, str) or plugin_id not in PLUGIN_OPERATIONS:
        raise ValueError("Unknown compute plugin")
    if agent.token_id.startswith("desktop:") or agent.capabilities.isdisjoint(PLUGIN_OPERATIONS[plugin_id]):
        raise PermissionError("Machine token does not grant the compute plugin")
    return host, plugin_id


def profile_table(metadata: sa.MetaData) -> sa.Table:
    return sa.Table(
        "compute_host_profiles",
        metadata,
        sa.Column("host_id", sa.Text, primary_key=True),
        sa.Column("plugin_id", sa.Text, primary_key=True),
        sa.Column("token_id", sa.Text, nullable=False),
        sa.Column("hostname", sa.Text, nullable=False),
        sa.Column("hardware", sa.JSON, nullable=False),
        sa.Column("resources", sa.JSON, nullable=False),
        sa.Column("capabilities", sa.JSON, nullable=False),
        sa.Column("last_seen", sa.DateTime(timezone=True), nullable=False),
    )


def lock_host(connection: sa.Connection, host_id: str, *, token_id: str | None = None) -> None:
    if connection.dialect.name == "postgresql":
        lock = sa.text("SELECT pg_advisory_xact_lock(hashtextextended(current_schema() || :key, 0))")
        if token_id is not None:
            connection.execute(lock, {"key": f":compute-token:{token_id}"})
        connection.execute(lock, {"key": f":compute-host:{host_id}"})
    elif connection.dialect.name == "sqlite":
        # SQLite fixtures have a single writer and no row or advisory locks.
        connection.exec_driver_sql("BEGIN IMMEDIATE")


def _hardware(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("Expected a compute hardware report")

    def text(item: Any) -> bool:
        return isinstance(item, str) and len(item) <= 256 and (not item or item.isprintable())

    cpu_count = value.get("cpu_count")
    ram = value.get("memory_total_bytes")
    name = value.get("cpu_name")
    if name is not None and not text(name):
        raise ValueError("Invalid reported CPU name")
    if cpu_count is not None and (type(cpu_count) is not int or not 0 < cpu_count <= 2**20):
        raise ValueError("Invalid reported CPU count")
    if ram is not None and (type(ram) not in (int, float) or not 0 < ram < 2**63):
        raise ValueError("Invalid reported physical memory")
    gpus = value.get("gpus")
    if gpus is not None:
        if not isinstance(gpus, list) or len(gpus) > 64:
            raise ValueError("Invalid reported GPU list")
        normalized = []
        for gpu in gpus:
            if not isinstance(gpu, dict) or not all(text(gpu.get(k)) for k in ("uuid", "name")):
                raise ValueError("Invalid reported GPU identity")
            memory = gpu.get("memory_total_mib")
            if memory is not None and (type(memory) not in (int, float) or not 0 <= memory < 2**53):
                raise ValueError("Invalid reported GPU memory")
            normalized.append({"uuid": gpu["uuid"], "name": gpu["name"], "memory_total_mib": memory})
        gpus = normalized
    return {"cpu_name": name, "cpu_count": cpu_count, "memory_total_bytes": ram, "gpus": gpus}


def register_profile(
    connection: sa.Connection,
    table: sa.Table,
    agent: AgentIdentity,
    payload: dict[str, Any],
    *,
    tokens: sa.Table | None,
) -> list[str]:
    host_id, plugin_id = profile_identity(payload.get("host_id"), payload.get("plugin_id"), agent)
    hostname = payload.get("hostname")
    if not isinstance(hostname, str) or not hostname.strip() or len(hostname) > 255 or not hostname.isprintable():
        raise ValueError("Invalid compute hostname")
    hardware = _hardware(payload.get("hardware"))
    resources = ComputeResources.parse(payload.get("resources"), plugin_id).payload()
    supported = PLUGIN_OPERATIONS[plugin_id]
    reported = payload.get("capabilities", list(supported))
    if not isinstance(reported, list) or len(reported) > len(supported) or any(op not in supported for op in reported):
        raise ValueError("Invalid plugin operations")
    capabilities = sorted(agent.capabilities.intersection(reported))
    if not capabilities:
        raise PermissionError("Machine token grants no installed plugin operation")
    lock_host(connection, host_id, token_id=agent.token_id)
    bound_elsewhere = connection.scalar(
        sa.select(table.c.host_id)
        .where(
            table.c.token_id == agent.token_id,
            table.c.host_id != host_id,
        )
        .limit(1)
    )
    if bound_elsewhere:
        raise PermissionError("Machine credential is already bound to another computer")
    key = sa.and_(table.c.host_id == host_id, table.c.plugin_id == plugin_id)
    owner = connection.scalar(sa.select(table.c.token_id).where(key))
    values = dict(
        hostname=hostname,
        hardware=hardware,
        resources=resources,
        capabilities=capabilities,
        last_seen=datetime.now(UTC),
    )
    if owner is None:
        connection.execute(
            table.insert().values(host_id=host_id, plugin_id=plugin_id, token_id=agent.token_id, **values)
        )
    else:
        if owner != agent.token_id:
            revoked = tokens is not None and connection.scalar(
                sa.select(tokens.c.revoked_at).where(tokens.c.token_id == owner)
            )
            if not revoked:
                raise PermissionError("Compute profile belongs to a different machine credential")
        connection.execute(table.update().where(key).values(token_id=agent.token_id, **values))
    return capabilities


def utc_timestamp(value: datetime) -> datetime:
    return value if value.tzinfo else value.replace(tzinfo=UTC)


def capacity(resources: dict[str, Any]) -> PipelineResources:
    return PipelineResources(resources["cpu_threads"], int(resources["device"] != "cpu"), resources["memory_mb"])
