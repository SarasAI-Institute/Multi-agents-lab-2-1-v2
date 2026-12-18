"""
Lab 2.1 — Test Suite
=====================

Black-box behavioural tests for the PM Agent.
All LLM calls are mocked — no API key or network access required.

Run with:
    pytest tests/test_lab21.py -v

Test categories
---------------
1. _build_tech_spec   — return type, LLM call made, exception propagation
2. _decompose_into_tasks — schema, ordering, JSON parse, exception propagation
3. pm_node            — state outputs, progress log, routing, error path
4. graph (end-to-end) — full graph invocation with mocked LLM
"""

import json
import pytest
from unittest.mock import MagicMock, patch, call


# ─────────────────────────────────────────────────────────────────────────────
# Shared fixtures and mock builders
# ─────────────────────────────────────────────────────────────────────────────

TECH_SPEC = """\
## Overview
A small Flask REST API.

## Functional Requirements
- GET /health returns {"status": "ok", "version": "1.0"}
- GET /items returns a list of five item objects

## Non-Functional Requirements
- Runs on port 8080
- Response time under 200 ms

## File Structure
- src/app.py      — Flask application entry point
- src/items.py    — items data and /items route handler

## Constraints & Assumptions
- Python 3.11+, Flask 3.x
- No database; hardcoded data is acceptable
"""

TASKS_JSON = json.dumps({
    "tasks": [
        {
            "task_id": "task_1",
            "title": "Create Flask app with /health endpoint",
            "description": (
                "Create src/app.py. Initialise a Flask app listening on port 8080. "
                "Add a GET /health route that returns JSON: "
                "{\"status\": \"ok\", \"version\": \"1.0\"} with HTTP 200."
            ),
            "acceptance_criteria": [
                "GET /health returns HTTP 200",
                "Response body is valid JSON",
                "JSON contains keys 'status' and 'version'",
            ],
            "status": "pending",
            "file_path": "src/app.py",
        },
        {
            "task_id": "task_2",
            "title": "Add /items endpoint",
            "description": (
                "In src/items.py, define a list of five item dicts, each with "
                "'id' (int) and 'name' (str). Register a GET /items route in "
                "src/app.py that imports this list and returns it as JSON."
            ),
            "acceptance_criteria": [
                "GET /items returns HTTP 200",
                "Response body is a JSON array of exactly 5 objects",
                "Each object has 'id' (integer) and 'name' (string) keys",
            ],
            "status": "pending",
            "file_path": "src/items.py",
        },
    ]
})


def _chat_response(content: str) -> MagicMock:
    """Return a minimal mock openai ChatCompletion response."""
    msg = MagicMock()
    msg.content = content
    choice = MagicMock()
    choice.message = msg
    resp = MagicMock()
    resp.choices = [choice]
    return resp


def _base_state(**overrides) -> dict:
    state = {
        "user_requirement": "Build a Flask REST API with /health and /items.",
        "tech_spec": "",
        "tasks": [],
        "work_in_progress": [],
        "routing": "",
        "error": "",
    }
    state.update(overrides)
    return state


# ─────────────────────────────────────────────────────────────────────────────
# 1. _build_tech_spec
# ─────────────────────────────────────────────────────────────────────────────

class TestBuildTechSpec:

    @patch("agents.pm_agent.get_llm_client")
    def test_raises_not_implemented_before_student_code(self, mock_get_client):
        mock_get_client.return_value.chat.completions.create.return_value = _chat_response(TECH_SPEC)
        from agents.pm_agent import _build_tech_spec
        try:
            _build_tech_spec("Build an API")
        except NotImplementedError:
            pytest.skip("_build_tech_spec not yet implemented")

    @patch("agents.pm_agent.get_llm_client")
    def test_returns_string(self, mock_get_client):
        mock_get_client.return_value.chat.completions.create.return_value = (
            _chat_response(TECH_SPEC)
        )
        from agents.pm_agent import _build_tech_spec
        result = _build_tech_spec("Build a Flask API")
        assert isinstance(result, str), (
            "_build_tech_spec must return a str, "
            f"got {type(result).__name__}"
        )

    @patch("agents.pm_agent.get_llm_client")
    def test_returns_non_empty_string(self, mock_get_client):
        mock_get_client.return_value.chat.completions.create.return_value = (
            _chat_response(TECH_SPEC)
        )
        from agents.pm_agent import _build_tech_spec
        result = _build_tech_spec("Build a Flask API")
        assert result.strip(), "_build_tech_spec must return a non-empty string"

    @patch("agents.pm_agent.get_llm_client")
    def test_makes_exactly_one_llm_call(self, mock_get_client):
        mock_get_client.return_value.chat.completions.create.return_value = (
            _chat_response(TECH_SPEC)
        )
        from agents.pm_agent import _build_tech_spec
        _build_tech_spec("Build a Flask API")
        assert mock_get_client.return_value.chat.completions.create.call_count == 1, (
            "_build_tech_spec must make exactly one LLM call"
        )

    @patch("agents.pm_agent.get_llm_client")
    def test_passes_requirement_to_llm(self, mock_get_client):
        mock_get_client.return_value.chat.completions.create.return_value = (
            _chat_response(TECH_SPEC)
        )
        from agents.pm_agent import _build_tech_spec
        requirement = "Build a unique test requirement XYZ123"
        _build_tech_spec(requirement)
        call_args = mock_get_client.return_value.chat.completions.create.call_args
        # The requirement must appear somewhere in the messages sent to the LLM
        messages = call_args.kwargs.get("messages") or call_args.args[0]
        full_prompt = " ".join(m["content"] for m in messages if "content" in m)
        assert requirement in full_prompt, (
            "The requirement must be included in the messages sent to the LLM"
        )

    @patch("agents.pm_agent.get_llm_client")
    def test_returns_llm_response_text(self, mock_get_client):
        mock_get_client.return_value.chat.completions.create.return_value = (
            _chat_response(TECH_SPEC)
        )
        from agents.pm_agent import _build_tech_spec
        result = _build_tech_spec("Build a Flask API")
        assert result == TECH_SPEC, (
            "_build_tech_spec must return the LLM response text unchanged"
        )

    @patch("agents.pm_agent.get_llm_client")
    def test_api_exception_propagates(self, mock_get_client):
        mock_get_client.return_value.chat.completions.create.side_effect = (
            Exception("Simulated API failure")
        )
        from agents.pm_agent import _build_tech_spec
        with pytest.raises(Exception, match="Simulated API failure"):
            _build_tech_spec("Build a Flask API")


# ─────────────────────────────────────────────────────────────────────────────
# 2. _decompose_into_tasks
# ─────────────────────────────────────────────────────────────────────────────

class TestDecomposeIntoTasks:

    @patch("agents.pm_agent.get_llm_client")
    def test_raises_not_implemented_before_student_code(self, mock_get_client):
        mock_get_client.return_value.chat.completions.create.return_value = _chat_response(TASKS_JSON)
        from agents.pm_agent import _decompose_into_tasks
        try:
            _decompose_into_tasks(TECH_SPEC)
        except NotImplementedError:
            pytest.skip("_decompose_into_tasks not yet implemented")

    @patch("agents.pm_agent.get_llm_client")
    def test_returns_list(self, mock_get_client):
        mock_get_client.return_value.chat.completions.create.return_value = (
            _chat_response(TASKS_JSON)
        )
        from agents.pm_agent import _decompose_into_tasks
        result = _decompose_into_tasks(TECH_SPEC)
        assert isinstance(result, list), (
            f"_decompose_into_tasks must return a list, got {type(result).__name__}"
        )

    @patch("agents.pm_agent.get_llm_client")
    def test_returns_at_least_two_tasks(self, mock_get_client):
        mock_get_client.return_value.chat.completions.create.return_value = (
            _chat_response(TASKS_JSON)
        )
        from agents.pm_agent import _decompose_into_tasks
        result = _decompose_into_tasks(TECH_SPEC)
        assert len(result) >= 2, (
            f"Must return at least 2 tasks, got {len(result)}"
        )

    @patch("agents.pm_agent.get_llm_client")
    def test_returns_at_most_four_tasks(self, mock_get_client):
        mock_get_client.return_value.chat.completions.create.return_value = (
            _chat_response(TASKS_JSON)
        )
        from agents.pm_agent import _decompose_into_tasks
        result = _decompose_into_tasks(TECH_SPEC)
        assert len(result) <= 4, (
            f"Must return at most 4 tasks, got {len(result)}"
        )

    @patch("agents.pm_agent.get_llm_client")
    def test_each_task_has_required_fields(self, mock_get_client):
        mock_get_client.return_value.chat.completions.create.return_value = (
            _chat_response(TASKS_JSON)
        )
        from agents.pm_agent import _decompose_into_tasks
        tasks = _decompose_into_tasks(TECH_SPEC)
        required = {
            "task_id", "title", "description",
            "acceptance_criteria", "status", "file_path"
        }
        for i, task in enumerate(tasks):
            missing = required - set(task.keys())
            assert not missing, (
                f"Task {i} is missing fields: {missing}"
            )

    @patch("agents.pm_agent.get_llm_client")
    def test_all_tasks_have_status_pending(self, mock_get_client):
        mock_get_client.return_value.chat.completions.create.return_value = (
            _chat_response(TASKS_JSON)
        )
        from agents.pm_agent import _decompose_into_tasks
        tasks = _decompose_into_tasks(TECH_SPEC)
        for task in tasks:
            assert task["status"] == "pending", (
                f"Task '{task['task_id']}' has status '{task['status']}'; "
                "all tasks must start as 'pending'"
            )

    @patch("agents.pm_agent.get_llm_client")
    def test_task_ids_are_unique(self, mock_get_client):
        mock_get_client.return_value.chat.completions.create.return_value = (
            _chat_response(TASKS_JSON)
        )
        from agents.pm_agent import _decompose_into_tasks
        tasks = _decompose_into_tasks(TECH_SPEC)
        ids = [t["task_id"] for t in tasks]
        assert len(ids) == len(set(ids)), (
            f"task_id values must be unique, got: {ids}"
        )

    @patch("agents.pm_agent.get_llm_client")
    def test_file_paths_are_unique(self, mock_get_client):
        mock_get_client.return_value.chat.completions.create.return_value = (
            _chat_response(TASKS_JSON)
        )
        from agents.pm_agent import _decompose_into_tasks
        tasks = _decompose_into_tasks(TECH_SPEC)
        paths = [t["file_path"] for t in tasks]
        assert len(paths) == len(set(paths)), (
            f"file_path values must be unique, got: {paths}"
        )

    @patch("agents.pm_agent.get_llm_client")
    def test_acceptance_criteria_is_list(self, mock_get_client):
        mock_get_client.return_value.chat.completions.create.return_value = (
            _chat_response(TASKS_JSON)
        )
        from agents.pm_agent import _decompose_into_tasks
        tasks = _decompose_into_tasks(TECH_SPEC)
        for task in tasks:
            assert isinstance(task["acceptance_criteria"], list), (
                f"acceptance_criteria must be a list in task '{task['task_id']}'"
            )
            assert len(task["acceptance_criteria"]) >= 1, (
                f"acceptance_criteria must have at least 1 item in task '{task['task_id']}'"
            )

    @patch("agents.pm_agent.get_llm_client")
    def test_strips_markdown_fences_before_parsing(self, mock_get_client):
        """LLM sometimes wraps JSON in markdown code fences — must be stripped."""
        fenced = f"```json\n{TASKS_JSON}\n```"
        mock_get_client.return_value.chat.completions.create.return_value = (
            _chat_response(fenced)
        )
        from agents.pm_agent import _decompose_into_tasks
        # Should not raise — if fences aren't stripped json.loads will fail
        result = _decompose_into_tasks(TECH_SPEC)
        assert isinstance(result, list)

    @patch("agents.pm_agent.get_llm_client")
    def test_makes_exactly_one_llm_call(self, mock_get_client):
        mock_get_client.return_value.chat.completions.create.return_value = (
            _chat_response(TASKS_JSON)
        )
        from agents.pm_agent import _decompose_into_tasks
        _decompose_into_tasks(TECH_SPEC)
        assert mock_get_client.return_value.chat.completions.create.call_count == 1

    @patch("agents.pm_agent.get_llm_client")
    def test_json_parse_failure_propagates(self, mock_get_client):
        mock_get_client.return_value.chat.completions.create.return_value = (
            _chat_response("This is not JSON.")
        )
        from agents.pm_agent import _decompose_into_tasks
        with pytest.raises(Exception):
            _decompose_into_tasks(TECH_SPEC)

    @patch("agents.pm_agent.get_llm_client")
    def test_api_exception_propagates(self, mock_get_client):
        mock_get_client.return_value.chat.completions.create.side_effect = (
            Exception("Simulated API failure")
        )
        from agents.pm_agent import _decompose_into_tasks
        with pytest.raises(Exception, match="Simulated API failure"):
            _decompose_into_tasks(TECH_SPEC)


# ─────────────────────────────────────────────────────────────────────────────
# 3. pm_node
# ─────────────────────────────────────────────────────────────────────────────

class TestPMNode:

    @patch("agents.pm_agent.get_llm_client")
    def test_raises_not_implemented_before_student_code(self, mock_get_client):
        mock_get_client.return_value.chat.completions.create.side_effect = [_chat_response(TECH_SPEC), _chat_response(TASKS_JSON)]
        from agents.pm_agent import pm_node
        try:
            pm_node(_base_state())
        except NotImplementedError:
            pytest.skip("pm_node not yet implemented")

    # ── Success path ──────────────────────────────────────────────────────────

    @patch("agents.pm_agent.get_llm_client")
    def test_returns_dict(self, mock_get_client):
        mock_get_client.return_value.chat.completions.create.side_effect = [
            _chat_response(TECH_SPEC),
            _chat_response(TASKS_JSON),
        ]
        from agents.pm_agent import pm_node
        result = pm_node(_base_state())
        assert isinstance(result, dict), (
            f"pm_node must return a dict, got {type(result).__name__}"
        )

    @patch("agents.pm_agent.get_llm_client")
    def test_returns_non_empty_tech_spec(self, mock_get_client):
        mock_get_client.return_value.chat.completions.create.side_effect = [
            _chat_response(TECH_SPEC),
            _chat_response(TASKS_JSON),
        ]
        from agents.pm_agent import pm_node
        result = pm_node(_base_state())
        assert result.get("tech_spec"), (
            "pm_node must return a non-empty 'tech_spec' string"
        )

    @patch("agents.pm_agent.get_llm_client")
    def test_tech_spec_is_string(self, mock_get_client):
        mock_get_client.return_value.chat.completions.create.side_effect = [
            _chat_response(TECH_SPEC),
            _chat_response(TASKS_JSON),
        ]
        from agents.pm_agent import pm_node
        result = pm_node(_base_state())
        assert isinstance(result["tech_spec"], str), (
            f"'tech_spec' must be a str, got {type(result['tech_spec']).__name__}"
        )

    @patch("agents.pm_agent.get_llm_client")
    def test_returns_task_list(self, mock_get_client):
        mock_get_client.return_value.chat.completions.create.side_effect = [
            _chat_response(TECH_SPEC),
            _chat_response(TASKS_JSON),
        ]
        from agents.pm_agent import pm_node
        result = pm_node(_base_state())
        assert isinstance(result.get("tasks"), list), (
            "'tasks' must be a list"
        )
        assert len(result["tasks"]) >= 2, (
            f"'tasks' must have at least 2 items, got {len(result['tasks'])}"
        )

    @patch("agents.pm_agent.get_llm_client")
    def test_routing_is_done_on_success(self, mock_get_client):
        mock_get_client.return_value.chat.completions.create.side_effect = [
            _chat_response(TECH_SPEC),
            _chat_response(TASKS_JSON),
        ]
        from agents.pm_agent import pm_node
        result = pm_node(_base_state())
        assert result.get("routing") == "done", (
            f"'routing' must be 'done' on success, got '{result.get('routing')}'"
        )

    @patch("agents.pm_agent.get_llm_client")
    def test_error_is_empty_string_on_success(self, mock_get_client):
        mock_get_client.return_value.chat.completions.create.side_effect = [
            _chat_response(TECH_SPEC),
            _chat_response(TASKS_JSON),
        ]
        from agents.pm_agent import pm_node
        result = pm_node(_base_state())
        assert result.get("error") == "", (
            f"'error' must be '' on success, got '{result.get('error')}'"
        )

    @patch("agents.pm_agent.get_llm_client")
    def test_error_cleared_when_state_had_stale_error(self, mock_get_client):
        mock_get_client.return_value.chat.completions.create.side_effect = [
            _chat_response(TECH_SPEC),
            _chat_response(TASKS_JSON),
        ]
        from agents.pm_agent import pm_node
        result = pm_node(_base_state(error="stale error from a previous run"))
        assert result.get("error") == "", (
            "A successful run must clear a stale error field"
        )

    # ── work_in_progress log ──────────────────────────────────────────────────

    @patch("agents.pm_agent.get_llm_client")
    def test_work_in_progress_is_list(self, mock_get_client):
        mock_get_client.return_value.chat.completions.create.side_effect = [
            _chat_response(TECH_SPEC),
            _chat_response(TASKS_JSON),
        ]
        from agents.pm_agent import pm_node
        result = pm_node(_base_state())
        wip = result.get("work_in_progress")
        assert isinstance(wip, list), (
            f"'work_in_progress' must be a list, got {type(wip).__name__}. "
            "Returning a plain string will break the operator.add reducer."
        )

    @patch("agents.pm_agent.get_llm_client")
    def test_work_in_progress_has_three_entries(self, mock_get_client):
        mock_get_client.return_value.chat.completions.create.side_effect = [
            _chat_response(TECH_SPEC),
            _chat_response(TASKS_JSON),
        ]
        from agents.pm_agent import pm_node
        result = pm_node(_base_state())
        wip = result.get("work_in_progress", [])
        assert len(wip) == 3, (
            f"pm_node must produce exactly 3 progress log entries, got {len(wip)}:\n"
            f"  {wip}"
        )

    @patch("agents.pm_agent.get_llm_client")
    def test_work_in_progress_entries_are_strings(self, mock_get_client):
        mock_get_client.return_value.chat.completions.create.side_effect = [
            _chat_response(TECH_SPEC),
            _chat_response(TASKS_JSON),
        ]
        from agents.pm_agent import pm_node
        result = pm_node(_base_state())
        for i, entry in enumerate(result.get("work_in_progress", [])):
            assert isinstance(entry, str), (
                f"work_in_progress[{i}] must be a str, got {type(entry).__name__}"
            )

    @patch("agents.pm_agent.get_llm_client")
    def test_third_log_entry_mentions_task_count(self, mock_get_client):
        mock_get_client.return_value.chat.completions.create.side_effect = [
            _chat_response(TECH_SPEC),
            _chat_response(TASKS_JSON),
        ]
        from agents.pm_agent import pm_node
        result = pm_node(_base_state())
        wip = result.get("work_in_progress", [])
        if len(wip) >= 3:
            # The third entry should mention how many tasks were created
            tasks_count = len(result.get("tasks", []))
            assert str(tasks_count) in wip[2], (
                f"The third log entry should mention the task count ({tasks_count}). "
                f"Got: '{wip[2]}'"
            )

    # ── Two LLM calls ─────────────────────────────────────────────────────────

    @patch("agents.pm_agent.get_llm_client")
    def test_makes_exactly_two_llm_calls(self, mock_get_client):
        mock_get_client.return_value.chat.completions.create.side_effect = [
            _chat_response(TECH_SPEC),
            _chat_response(TASKS_JSON),
        ]
        from agents.pm_agent import pm_node
        pm_node(_base_state())
        assert mock_get_client.return_value.chat.completions.create.call_count == 2, (
            "pm_node must make exactly 2 LLM calls "
            "(one for spec, one for decomposition)"
        )

    # ── Error path ────────────────────────────────────────────────────────────

    @patch("agents.pm_agent.get_llm_client")
    def test_spec_api_failure_sets_error(self, mock_get_client):
        mock_get_client.return_value.chat.completions.create.side_effect = (
            Exception("Simulated spec failure")
        )
        from agents.pm_agent import pm_node
        result = pm_node(_base_state())
        assert result.get("error"), (
            "An API failure in _build_tech_spec must set a non-empty 'error' field"
        )

    @patch("agents.pm_agent.get_llm_client")
    def test_spec_api_failure_sets_routing_done(self, mock_get_client):
        mock_get_client.return_value.chat.completions.create.side_effect = (
            Exception("Simulated spec failure")
        )
        from agents.pm_agent import pm_node
        result = pm_node(_base_state())
        assert result.get("routing") == "done", (
            "A failure must set routing='done' so the graph reaches END cleanly"
        )

    @patch("agents.pm_agent.get_llm_client")
    def test_spec_api_failure_returns_empty_tasks(self, mock_get_client):
        mock_get_client.return_value.chat.completions.create.side_effect = (
            Exception("Simulated spec failure")
        )
        from agents.pm_agent import pm_node
        result = pm_node(_base_state())
        assert result.get("tasks") == [], (
            "On failure, 'tasks' must be an empty list"
        )

    @patch("agents.pm_agent.get_llm_client")
    def test_decompose_json_failure_sets_error(self, mock_get_client):
        mock_get_client.return_value.chat.completions.create.side_effect = [
            _chat_response(TECH_SPEC),
            _chat_response("This is not JSON."),
        ]
        from agents.pm_agent import pm_node
        result = pm_node(_base_state())
        assert result.get("error"), (
            "A JSON parse failure in _decompose_into_tasks must set 'error'"
        )

    @patch("agents.pm_agent.get_llm_client")
    def test_error_work_in_progress_is_list(self, mock_get_client):
        mock_get_client.return_value.chat.completions.create.side_effect = (
            Exception("Simulated failure")
        )
        from agents.pm_agent import pm_node
        result = pm_node(_base_state())
        wip = result.get("work_in_progress")
        assert isinstance(wip, list), (
            "work_in_progress must be a list even on the error path"
        )
        assert len(wip) >= 1, (
            "At least one log entry must be present on the error path"
        )


# ─────────────────────────────────────────────────────────────────────────────
# 4. Graph end-to-end
# ─────────────────────────────────────────────────────────────────────────────

class TestGraphEndToEnd:

    @patch("agents.pm_agent.get_llm_client")
    def test_raises_not_implemented_before_student_code(self, mock_get_client):
        mock_get_client.return_value.chat.completions.create.side_effect = [_chat_response(TECH_SPEC), _chat_response(TASKS_JSON)]
        from orchestration.graph import graph
        from state import PMState
        initial: PMState = {
            "user_requirement": "Build an API",
            "tech_spec": "",
            "tasks": [],
            "work_in_progress": [],
            "routing": "",
            "error": "",
        }
        try:
            graph.invoke(initial)
        except NotImplementedError:
            pytest.skip("pm_node not yet implemented")

    @patch("agents.pm_agent.get_llm_client")
    def test_graph_produces_tech_spec(self, mock_get_client):
        mock_get_client.return_value.chat.completions.create.side_effect = [
            _chat_response(TECH_SPEC),
            _chat_response(TASKS_JSON),
        ]
        from orchestration.graph import graph
        final = graph.invoke(_base_state())
        assert final.get("tech_spec"), "Graph final state must contain a tech_spec"

    @patch("agents.pm_agent.get_llm_client")
    def test_graph_produces_task_list(self, mock_get_client):
        mock_get_client.return_value.chat.completions.create.side_effect = [
            _chat_response(TECH_SPEC),
            _chat_response(TASKS_JSON),
        ]
        from orchestration.graph import graph
        final = graph.invoke(_base_state())
        assert len(final.get("tasks", [])) >= 2

    @patch("agents.pm_agent.get_llm_client")
    def test_graph_no_error_on_success(self, mock_get_client):
        mock_get_client.return_value.chat.completions.create.side_effect = [
            _chat_response(TECH_SPEC),
            _chat_response(TASKS_JSON),
        ]
        from orchestration.graph import graph
        final = graph.invoke(_base_state())
        assert not final.get("error"), (
            f"Graph final state must have no error on success, got: '{final.get('error')}'"
        )

    @patch("agents.pm_agent.get_llm_client")
    def test_graph_work_in_progress_accumulates(self, mock_get_client):
        mock_get_client.return_value.chat.completions.create.side_effect = [
            _chat_response(TECH_SPEC),
            _chat_response(TASKS_JSON),
        ]
        from orchestration.graph import graph
        final = graph.invoke(_base_state())
        assert len(final.get("work_in_progress", [])) == 3, (
            "Graph final state must have exactly 3 work_in_progress entries"
        )

    @patch("agents.pm_agent.get_llm_client")
    def test_graph_propagates_error_to_final_state(self, mock_get_client):
        mock_get_client.return_value.chat.completions.create.side_effect = (
            Exception("Simulated failure")
        )
        from orchestration.graph import graph
        final = graph.invoke(_base_state())
        assert final.get("error"), (
            "A failure inside pm_node must appear in the graph's final state 'error' field"
        )

    @patch("agents.pm_agent.get_llm_client")
    def test_graph_user_requirement_unchanged_in_final_state(self, mock_get_client):
        mock_get_client.return_value.chat.completions.create.side_effect = [
            _chat_response(TECH_SPEC),
            _chat_response(TASKS_JSON),
        ]
        from orchestration.graph import graph
        req = "Build a Flask REST API with /health and /items."
        final = graph.invoke(_base_state(user_requirement=req))
        assert final.get("user_requirement") == req, (
            "pm_node must never overwrite user_requirement"
        )
