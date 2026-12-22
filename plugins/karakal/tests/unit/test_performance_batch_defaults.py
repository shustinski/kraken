"""Defaults and env wiring for batch / io workers after speed plan."""

from __future__ import annotations

from karakal.core.performance import PerformanceConfig, load_performance_config


def test_default_batch_size_is_sixteen() -> None:
    assert PerformanceConfig().batch_size == 16


def test_io_workers_env_override() -> None:
    config = load_performance_config({}, {"KARAKAL_IO_WORKERS": "8"})
    assert config.io_workers == 8


def test_batch_size_env_override() -> None:
    config = load_performance_config({}, {"KARAKAL_BATCH_SIZE": "32"})
    assert config.batch_size == 32
