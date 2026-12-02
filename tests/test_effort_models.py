"""Tests for picking each sub-agent's model by effort (``STRIX_EFFORT_LLMS``)."""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING, Any, cast

import pytest
from agents import RunConfig
from agents.tool_context import ToolContext

from strix.agents import factory
from strix.config import loader
from strix.config.models import resolve_effort_models
from strix.config.settings import LlmSettings, Settings
from strix.core import execution
from strix.core.agents import AgentCoordinator
from strix.core.execution import ChildModel, respawn_subagents, spawn_child_agent
from strix.core.hooks import LLM_MODEL_KEY, SUBAGENT_CONTEXT_KEY
from strix.interface import scan_setup
from strix.tools.agents_graph.tools import create_agent, create_agent_with_effort


if TYPE_CHECKING:
    from pathlib import Path


MAIN = "openai/gpt-5-mini"
LOW = "openai/gpt-5-nano"
HIGH = "openai/gpt-5"


def _settings(effort_models: Any, main: str = MAIN, api_base: str | None = None) -> Settings:
    return Settings(
        llm=LlmSettings(STRIX_LLM=main, STRIX_EFFORT_LLMS=effort_models, LLM_API_BASE=api_base)
    )


@pytest.mark.parametrize(
    ("configured", "expected"),
    [
        (None, []),
        ("", []),
        (f"{LOW},{HIGH}", [LOW, HIGH]),
        (f" {LOW} , ,{HIGH}, ", [LOW, HIGH]),
        (json.dumps([LOW, HIGH]), [LOW, HIGH]),
        ([LOW, f" {HIGH} "], [LOW, HIGH]),
        (LOW, [LOW]),
    ],
)
def test_effort_models_are_a_comma_separated_list_or_a_json_array(
    configured: Any, expected: list[str]
) -> None:
    assert _settings(configured).llm.effort_models == expected


def test_effort_models_are_read_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STRIX_EFFORT_LLMS", f"{LOW},{HIGH}")

    assert LlmSettings().effort_models == [LOW, HIGH]


def test_effort_models_keep_their_order_repeats_and_the_main_model() -> None:
    names = [LOW, MAIN, MAIN, HIGH]

    assert resolve_effort_models(MAIN, _settings(names)) == names
    assert resolve_effort_models(MAIN, _settings(names), [HIGH]) == [HIGH]
    assert resolve_effort_models(MAIN, _settings(names), []) == []


def test_an_effort_model_on_another_provider_is_refused() -> None:
    names = [LOW, "anthropic/claude-sonnet-4-5"]

    with pytest.raises(ValueError, match=r"STRIX_EFFORT_LLMS=anthropic/.* different provider"):
        resolve_effort_models(MAIN, _settings(names))
    # One LLM_API_BASE serves every model.
    assert resolve_effort_models(MAIN, _settings(names, api_base="https://gw.example/v1")) == names


def test_openrouter_effort_model_can_use_any_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    main = "openrouter/openai/gpt-5"
    names = ["any-llm/openrouter/openai/gpt-5-nano"]

    assert resolve_effort_models(main, _settings(names, main=main)) == names


def test_any_llm_adapter_does_not_make_different_providers_equivalent() -> None:
    main = "any-llm/openrouter/openai/gpt-5"
    names = ["any-llm/anthropic/claude-sonnet-4-5"]

    with pytest.raises(ValueError, match="different provider"):
        resolve_effort_models(main, _settings(names, main=main))


def test_a_changed_connection_drops_the_stored_effort_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "cli-config.json"
    target.write_text(
        json.dumps({"env": {"STRIX_LLM": "file-model", "STRIX_EFFORT_LLMS": f"{LOW},{HIGH}"}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(loader, "_cached", None)
    monkeypatch.setattr(loader, "_override", target)

    assert loader.load_settings().llm.effort_models == [LOW, HIGH]

    monkeypatch.setattr(loader, "_cached", None)
    monkeypatch.setenv("STRIX_LLM", "env-model")

    assert loader.load_settings().llm.effort_models == []


# --- the tool the root sees ------------------------------------------------------


async def _call(tool: Any, spawner: Any, **args: Any) -> dict[str, Any]:
    context = {"coordinator": AgentCoordinator(), "agent_id": "root", "spawn_child_agent": spawner}
    args = {"name": "Recon", "task": "map it", "inherit_context": False, "skills": None, **args}
    ctx = ToolContext(
        context=context, tool_name=tool.name, tool_call_id="call-1", tool_arguments="{}"
    )
    return cast("dict[str, Any]", json.loads(await tool.on_invoke_tool(ctx, json.dumps(args))))


def test_the_effort_tool_shows_a_scale_and_no_model() -> None:
    tool = create_agent_with_effort(3)
    properties = tool.params_json_schema["properties"]

    assert tool.name == "create_agent"
    assert properties["effort"]["enum"] == [1, 2, 3]
    assert "effort" in tool.params_json_schema["required"]
    assert tool.description.startswith(create_agent.description)
    assert "from 1 to 3" in tool.description
    for name, spec in create_agent.params_json_schema["properties"].items():
        assert properties[name]["description"] == spec["description"]
    # Without the setting no agent is asked for an effort.
    assert "effort" not in create_agent.params_json_schema["properties"]
    assert "effort" not in create_agent.description.lower()


def test_only_an_agent_built_with_effort_levels_gets_the_effort_tool() -> None:
    def spawn_tool(agent: Any) -> Any:
        return next(tool for tool in agent.tools if tool.name == "create_agent")

    with_effort = spawn_tool(factory.build_strix_agent(is_root=True, effort_levels=2))

    assert with_effort.params_json_schema["properties"]["effort"]["enum"] == [1, 2]
    for agent in (
        factory.build_strix_agent(is_root=True),
        factory.make_child_factory()(name="child", skills=[]),
    ):
        assert "effort" not in spawn_tool(agent).params_json_schema["properties"]


@pytest.mark.asyncio
async def test_the_effort_reaches_the_spawner_and_the_reply_names_no_model() -> None:
    seen: list[dict[str, Any]] = []

    async def spawner(**kwargs: Any) -> dict[str, Any]:
        seen.append(kwargs)
        return {"success": True, "agent_id": "c1"}

    result = await _call(create_agent_with_effort(3), spawner, effort=2)
    await _call(create_agent, spawner)

    assert result == {"success": True, "agent_id": "c1"}
    assert seen[0]["effort"] == 2
    assert "effort" not in seen[1]


@pytest.mark.asyncio
@pytest.mark.parametrize("effort", [0, 4, -1])
async def test_an_effort_outside_the_scale_spawns_nothing(effort: int) -> None:
    async def spawner(**_kwargs: Any) -> dict[str, Any]:
        raise AssertionError("must not spawn")

    result = await _call(create_agent_with_effort(3), spawner, effort=effort)

    assert result["success"] is False
    assert "from 1 to 3" in result["error"]


# --- running a child on its model ------------------------------------------------


def _child_model(name: str) -> ChildModel:
    return ChildModel(
        factory=lambda **_kwargs: f"agent-on-{name}",
        run_config=RunConfig(model=name),
        context={LLM_MODEL_KEY: name, "supports_images": name == HIGH},
    )


class _Scan:
    """A coordinator with a root, and every child run recorded instead of started."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.started: dict[str, dict[str, Any]] = {}
        self.coordinator = AgentCoordinator()
        self.sessions: list[Any] = []
        self.root_ctx: dict[str, Any] = {
            "agent_id": "root",
            LLM_MODEL_KEY: "openai/root-model",
            "supports_images": True,
            SUBAGENT_CONTEXT_KEY: {LLM_MODEL_KEY: MAIN, "supports_images": False},
        }
        self.shared: dict[str, Any] = {
            "coordinator": self.coordinator,
            "factory": lambda **_kwargs: "agent-on-main",
            "agents_db_path": tmp_path / "agents.db",
            "sessions_to_close": self.sessions,
            "run_config": RunConfig(model=MAIN),
            "max_turns": 5,
            "interactive": False,
            "child_models": {LOW: _child_model(LOW), HIGH: _child_model(HIGH)},
        }

        async def _run_agent_loop(**kwargs: Any) -> None:
            self.started[kwargs["agent_id"]] = kwargs

        monkeypatch.setattr(execution, "run_agent_loop", _run_agent_loop)

    async def spawn(self, parent_ctx: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        result = await spawn_child_agent(
            **self.shared,
            parent_ctx=parent_ctx,
            name="child",
            task="do it",
            skills=[],
            parent_history=[],
            **kwargs,
        )
        return await self.ran(result["agent_id"])

    async def ran(self, agent_id: str) -> dict[str, Any]:
        task = self.coordinator.runtimes[agent_id].task
        assert task is not None
        await task
        return self.started[agent_id]

    def close(self) -> None:
        for session in self.sessions:
            session.close()


@pytest.fixture
async def scan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    scan = _Scan(tmp_path, monkeypatch)
    await scan.coordinator.register("root", "strix", parent_id=None)
    yield scan
    scan.close()


@pytest.mark.asyncio
async def test_a_child_runs_on_its_effort_model_and_its_own_child_inherits_it(
    scan: _Scan,
) -> None:
    child = await scan.spawn(scan.root_ctx, model=HIGH)
    grandchild = await scan.spawn(child["context"])

    for run in (child, grandchild):
        assert run["agent"] == f"agent-on-{HIGH}"
        assert run["run_config"].model == HIGH
        assert run["context"][LLM_MODEL_KEY] == HIGH
        assert run["context"]["supports_images"] is True
        assert scan.coordinator.metadata[run["agent_id"]]["model"] == HIGH


@pytest.mark.asyncio
@pytest.mark.parametrize("model", [None, MAIN])
async def test_a_child_with_no_effort_model_runs_on_the_main_model(
    scan: _Scan, model: str | None
) -> None:
    run = await scan.spawn(scan.root_ctx, model=model)

    assert run["agent"] == "agent-on-main"
    assert run["run_config"].model == MAIN
    assert run["context"][LLM_MODEL_KEY] == MAIN
    assert "model" not in scan.coordinator.metadata[run["agent_id"]]


@pytest.mark.asyncio
async def test_a_resumed_child_goes_back_on_its_model_unless_it_was_removed(scan: _Scan) -> None:
    for agent_id, model in (("low", LOW), ("gone", "openai/removed"), ("main", None)):
        await scan.coordinator.register(agent_id, agent_id, "root", model=model)

    await respawn_subagents(**scan.shared, parent_ctx=scan.root_ctx, root_id="root")

    models = {aid: (await scan.ran(aid))["run_config"].model for aid in ("low", "gone", "main")}
    assert models == {"low": LOW, "gone": MAIN, "main": MAIN}
    assert scan.started["low"]["agent"] == f"agent-on-{LOW}"
    assert scan.started["low"]["context"][LLM_MODEL_KEY] == LOW
    assert scan.started["gone"]["context"][LLM_MODEL_KEY] == MAIN


# --- preflight -------------------------------------------------------------------


def test_each_effort_model_is_checked_once_before_the_scan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checked: list[str] = []

    async def fake_request(_model: Any, *, model_name: str, **_kwargs: Any) -> None:
        checked.append(model_name)
        if model_name == HIGH:
            raise RuntimeError("no such model")

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(scan_setup, "preflight_request", fake_request)
    settings = _settings([LOW, MAIN, LOW, HIGH])

    with pytest.raises(scan_setup.ModelConnectionError) as excinfo:
        asyncio.run(scan_setup.preflight_model_connection(MAIN, settings=settings))

    assert excinfo.value.model_name == HIGH
    assert sorted(checked) == sorted([MAIN, LOW, HIGH])
