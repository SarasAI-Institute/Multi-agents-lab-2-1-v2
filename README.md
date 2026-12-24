# Lab 2.1 — PM Agent

**Module 2 · Lab 2.1**
Build Autonomous Multi-Agent Systems · Saras AI Institute

---

> **Python version:** Use **Python 3.11–3.13** (Python 3.14+ is not yet supported by all dependencies such as `chromadb`/`onnxruntime`).

## What you are building

The Product Manager (PM) agent is the first node in the multi-agent
software development team you will complete over the next three labs.

The PM agent is a **pure reasoning node**. It never writes files or
executes code. It runs exactly once per pipeline invocation and produces
two things that every downstream agent depends on:

1. A **technical specification** — a structured markdown document derived
   from the raw user requirement.
2. A **task list** — the spec decomposed into 2–4 concrete `CodingTask`
   dicts, each targeting a specific file, with explicit acceptance criteria.

By the end of this lab the PM agent runs as a single-node LangGraph
graph. In Lab 2.2 you build the Coder agent in isolation, and in Lab 2.3
you wire them together into the full pipeline.

---

## Repo structure

```
lab2.1/
├── .devcontainer/
│   └── devcontainer.json       # Codespaces config — do not modify
├── agents/
│   └── pm_agent.py             # ← YOUR WORK
├── orchestration/
│   └── graph.py                # Pre-provided graph wiring — do not modify
├── tests/
│   └── test_lab21.py           # Test suite — do not modify
├── llm_client.py               # Shared OpenRouter client — do not modify
├── state.py                    # PMState TypedDict — do not modify
├── main.py                     # Entry point — do not modify
└── requirements.txt
```

**You only edit `agents/pm_agent.py`.**

---

## Setup

Your Codespace is pre-configured. Dependencies install automatically on
container start. The `OPENROUTER_API_KEY` secret is injected automatically
— you do not handle API keys.

Verify your environment:

```bash
python -c "from llm_client import get_llm_client; print('Client OK')"
```

---

## Your tasks

All three functions are in `agents/pm_agent.py`. Read each docstring
fully before writing any code — the specification is complete.

### Task 1 — `_build_tech_spec(requirement)`

Call the LLM once with a system prompt that instructs it to produce a
structured technical specification. Ask for five sections: Overview,
Functional Requirements, Non-Functional Requirements, File Structure,
and Constraints & Assumptions. Return the response text as-is.

### Task 2 — `_decompose_into_tasks(tech_spec)`

Call the LLM once with a system prompt that instructs it to decompose
the spec into a JSON task list. Parse the response with `json.loads()`
— strip markdown fences first. Extract the list from `parsed["tasks"]`
and return it.

### Task 3 — `pm_node(state)`

Orchestrate Tasks 1 and 2. Write three progress notes to
`work_in_progress`. Return the partial state update dict. Catch all
exceptions and return them in `state["error"]` — never let the node
raise out of the graph.

---

## Running the tests

```bash
pytest tests/test_lab21.py -v
```

Tests are fully mocked — no API calls are made. All 45 tests should
pass when your implementation is correct.

---

## Running the full agent

```bash
python main.py
```

Or supply your own requirement:

```bash
python main.py "Build a CLI tool that counts word frequency in a text file"
```

---

## Success criteria

- `pytest tests/test_lab21.py` passes all 45 tests with no failures
- `python main.py` prints a tech spec preview and a task list with 2–4
  entries, each showing a `task_id`, `title`, and `file_path`
- Introducing a deliberate API failure (e.g. invalid key) causes the
  graph to reach END cleanly with a non-empty `error` field rather than
  crashing

---

## Key concepts this lab teaches

**TypedDict state and partial updates.** Every LangGraph node receives
the full state and returns only the keys it wants to update. LangGraph
merges them. Look at `state.py` to see how `PMState` is defined.

**The `operator.add` reducer.** `work_in_progress` uses
`Annotated[list[str], operator.add]`. This means returning a list from
your node *appends* to the existing list rather than overwriting it.
If you return a string instead of a list, the reducer can't add it to the
list, and the run stops with `TypeError: can only concatenate list (not "str")
to list` — a common bug worth understanding.

**Two LLM calls, not one.** Going from a raw requirement directly to a
task list in a single prompt produces poor decompositions. The spec-first
step forces the model to reason about scope before breaking it down.
This is the pattern used in real PM workflows and is worth two API calls.

**Nodes must not raise.** A node that raises an unhandled exception
crashes the graph. Catch exceptions, write the error to state, and set
`routing="done"` so the graph reaches END gracefully. Downstream agents
check `state["error"]` before proceeding.

---

## Common errors

| Symptom | Likely cause |
|---------|-------------|
| `JSONDecodeError` in `_decompose_into_tasks` | Markdown fences not stripped — print the raw response first |
| `KeyError: 'tasks'` | Returning `json.loads()` result directly instead of `parsed["tasks"]` |
| `work_in_progress` test fails despite correct log messages | Returned a `str` instead of `list[str]` — `operator.add` can only add a list to a list |
| Error path test fails | Exception swallowed inside a helper — helpers must re-raise |
