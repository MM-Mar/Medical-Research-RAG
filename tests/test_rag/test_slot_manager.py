from __future__ import annotations

import pytest

from app.rag.prompt.slot_manager import AGENT, WORKFLOW, AgentPromptSlot, SlotManager


def test_resolve_by_mode():
    manager = SlotManager()
    workflow_slots = [s.name for s in manager.resolve(WORKFLOW)]
    agent_slots = [s.name for s in manager.resolve(AGENT)]
    assert "SYSTEM_CHAT" in workflow_slots
    assert "AGENT_MAIN" not in workflow_slots
    assert "AGENT_MAIN" in agent_slots


def test_render_missing_slot_returns_empty():
    assert SlotManager().render("NOPE", WORKFLOW) == ""


def test_render_wrong_mode_returns_empty():
    assert SlotManager().render("AGENT_MAIN", WORKFLOW) == ""


def test_render_slot_without_template_returns_empty():
    slots = {"X": AgentPromptSlot("X", "desc", [WORKFLOW], template_path=None)}
    assert SlotManager(slots).render("X", WORKFLOW) == ""


def test_render_slot_template_missing_file_returns_empty():
    slots = {"X": AgentPromptSlot("X", "desc", [WORKFLOW], template_path="not_exist_tpl")}
    assert SlotManager(slots).render("X", WORKFLOW) == ""


def test_render_slot_success(monkeypatch):
    import app.rag.prompt.loader as loader_mod

    class _Loader:
        def render(self, path, values):
            return f"rendered:{path}:{values.get('n')}"

    monkeypatch.setattr(loader_mod, "get_prompt_loader", lambda: _Loader())
    slots = {"X": AgentPromptSlot("X", "desc", [WORKFLOW], template_path="tpl")}
    assert SlotManager(slots).render("X", WORKFLOW, {"n": 1}) == "rendered:tpl:1"
