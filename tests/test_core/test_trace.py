from __future__ import annotations

import os

import pytest

from app.core import trace as trace_mod


def test_configure_tracing_disabled_without_key(monkeypatch):
    monkeypatch.setattr(trace_mod.settings.langsmith, "langsmith_api_key", "")
    monkeypatch.setattr(trace_mod, "_initialized", False)
    assert trace_mod.configure_tracing() is False
    assert os.environ["LANGCHAIN_TRACING_V2"] == "false"


def test_configure_tracing_enabled(monkeypatch):
    monkeypatch.setattr(trace_mod.settings.langsmith, "langsmith_api_key", "ls-test-key")
    monkeypatch.setattr(trace_mod.settings.langsmith, "langchain_tracing_v2", True)
    monkeypatch.setattr(trace_mod.settings.langsmith, "langchain_project", "test-project")
    monkeypatch.setattr(trace_mod, "_initialized", False)
    assert trace_mod.configure_tracing() is True
    assert os.environ["LANGCHAIN_TRACING_V2"] == "true"
    assert os.environ["LANGCHAIN_PROJECT"] == "test-project"


def test_configure_tracing_idempotent(monkeypatch):
    monkeypatch.setattr(trace_mod.settings.langsmith, "langsmith_api_key", "k")
    monkeypatch.setattr(trace_mod, "_initialized", False)
    first = trace_mod.configure_tracing()
    second = trace_mod.configure_tracing()
    assert first is True and second is True


def test_trace_config_metadata():
    cfg = trace_mod.trace_config("t1", "u1", extra_key="v")
    assert cfg["configurable"]["thread_id"] == "t1"
    assert cfg["metadata"]["user_id"] == "u1"
    assert cfg["metadata"]["extra_key"] == "v"
    assert "thread:t1" in cfg["tags"]


def test_trace_config_minimal():
    cfg = trace_mod.trace_config()
    assert cfg["configurable"]["thread_id"] == "default"
    assert "metadata" not in cfg


def test_tracing_status():
    status = trace_mod.tracing_status()
    assert set(status) == {"enabled", "project", "has_api_key"}
