"""
Lab 2.1 — PM Agent
===================

The Product Manager agent is a *pure reasoning node*. It never writes
files, never executes code, and never loops. It runs exactly once and
produces two things that every downstream agent depends on:

  1. A structured **technical specification** from the raw requirement.
  2. A **decomposed task list** — the spec broken into ordered, concrete
     coding tasks, each targeting a specific file.

This lab has three tasks. Read each docstring carefully before writing
any code — the specification is complete enough that you should not need
to guess.

────────────────────────────────────────────────────────────────────────
OVERVIEW OF THE THREE FUNCTIONS
────────────────────────────────────────────────────────────────────────

  _build_tech_spec(requirement)   →  str
      One LLM call. Raw requirement in, structured spec out.

  _decompose_into_tasks(tech_spec)  →  list[CodingTask]
      One LLM call. Spec in, ordered task list out.

  pm_node(state)  →  dict
      Orchestrates the two calls above. Writes progress notes.
      Returns the partial state update LangGraph will merge.

────────────────────────────────────────────────────────────────────────
TASK 1 — _build_tech_spec
────────────────────────────────────────────────────────────────────────

Produce a structured markdown technical specification from a raw
natural-language requirement.

Steps
-----
1. Call the LLM (MODEL_PM) with a system prompt instructing it to write
   a technical specification. Ask the LLM to include these sections:

       ## Overview
       ## Functional Requirements
       ## Non-Functional Requirements
       ## File Structure
       ## Constraints & Assumptions

2. Return the LLM's response text as a plain string.
   Do not post-process it — the raw markdown is the spec.

3. On any exception, re-raise so pm_node can catch it.

Signature
---------
def _build_tech_spec(requirement: str) -> str

Prompting note
--------------
The spec is consumed by a Coder agent that will act on it without asking
follow-up questions. Instruct the LLM to be concrete and unambiguous —
no "TBD" sections, no open questions left unanswered.

────────────────────────────────────────────────────────────────────────
TASK 2 — _decompose_into_tasks
────────────────────────────────────────────────────────────────────────

Break the technical specification into 2–4 ordered CodingTask dicts.

Steps
-----
1. Call the LLM (MODEL_PM) with a system prompt instructing it to
   decompose the spec into tasks and return ONLY valid JSON — no
   markdown fences, no surrounding text.

2. Parse the response with json.loads(). Strip markdown fences first
   in case the model wraps them anyway:

       text = text.strip()
       text = text.lstrip("```json").lstrip("```").rstrip("```").strip()

3. Extract the task list from the parsed object:

       tasks = parsed["tasks"]   # always a dict with a "tasks" key

4. Return the list. Do not validate individual fields here — the test
   suite checks the schema.

5. On json.JSONDecodeError or any other exception, re-raise.

Signature
---------
def _decompose_into_tasks(tech_spec: str) -> list[CodingTask]

JSON schema the LLM must return
--------------------------------
{
  "tasks": [
    {
      "task_id":             "task_1",
      "title":               "<short imperative title>",
      "description":         "<full self-contained spec — Coder sees ONLY this>",
      "acceptance_criteria": ["<check 1>", "<check 2>"],
      "status":              "pending",
      "file_path":           "<e.g. src/app.py>"
    },
    ...
  ]
}

Prompting rules to include in the system prompt
------------------------------------------------
- Between 2 and 4 tasks only.
- Order tasks so later tasks can safely import from earlier ones
  (i.e. foundation files come first).
- Each description must be fully self-contained: the Coder reads only
  one task at a time and cannot ask questions.
- Every task must have a unique file_path.
- status must be exactly "pending" for every task.
- Return ONLY the JSON object — no markdown, no explanation.

────────────────────────────────────────────────────────────────────────
TASK 3 — pm_node
────────────────────────────────────────────────────────────────────────

Orchestrate the two helper functions and return a partial state update.

Steps
-----
1. Append "PM Agent: analysing requirement." to work_in_progress.
2. Call _build_tech_spec(state["user_requirement"]).
3. Append "PM Agent: spec complete — decomposing into tasks." to
   work_in_progress.
4. Call _decompose_into_tasks(tech_spec).
5. Append f"PM Agent: {len(tasks)} tasks created — handoff ready."
   to work_in_progress.
6. Return the partial state update (see Return dict below).

Return dict (success path)
--------------------------
{
    "tech_spec":           <str>        the spec text,
    "tasks":               <list>       the CodingTask list,
    "work_in_progress":    <list[str]>  all three log messages as a list,
    "routing":             "done",
    "error":               "",
}

Return dict (error path — any exception from either helper)
-----------------------------------------------------------
{
    "tech_spec":           "",
    "tasks":               [],
    "work_in_progress":    [f"PM Agent: failed — {exc}"],
    "routing":             "done",
    "error":               str(exc),
}

Important: work_in_progress must always be a list[str], never a plain
string. The operator.add reducer concatenates lists; if you return a
string, LangGraph raises a TypeError when it merges the update.

Signature
---------
def pm_node(state: PMState) -> dict
"""

import json
from state import PMState, CodingTask
from llm_client import get_llm_client, MODEL_PM


# ── Task 1 ───────────────────────────────────────────────────────────────────

def _build_tech_spec(requirement: str) -> str:
    """
    Produce a structured technical specification from the raw requirement.

    Parameters
    ----------
    requirement : str
        The original user requirement.

    Returns
    -------
    str
        Markdown-formatted technical specification.

    Raises
    ------
    Exception
        Any LLM API failure — caller (pm_node) handles it.
    """
    raise NotImplementedError(
        "TODO: implement _build_tech_spec — see Task 1 in the docstring above."
    )


# ── Task 2 ───────────────────────────────────────────────────────────────────

def _decompose_into_tasks(tech_spec: str) -> list[CodingTask]:
    """
    Break the technical specification into an ordered list of CodingTask dicts.

    Parameters
    ----------
    tech_spec : str
        The full technical specification produced by _build_tech_spec.

    Returns
    -------
    list[CodingTask]
        2–4 tasks in dependency order.

    Raises
    ------
    json.JSONDecodeError
        If the LLM response cannot be parsed as JSON.
    Exception
        Any other LLM API failure — caller (pm_node) handles it.
    """
    raise NotImplementedError(
        "TODO: implement _decompose_into_tasks — see Task 2 in the docstring above."
    )


# ── Task 3 ───────────────────────────────────────────────────────────────────

def pm_node(state: PMState) -> dict:
    """
    Product Manager node — analyses requirement, produces spec and task list.

    This is the LangGraph node function. LangGraph calls it with the
    current state and merges the returned dict back into state.

    Parameters
    ----------
    state : PMState
        Current graph state. Read state["user_requirement"].

    Returns
    -------
    dict
        Partial state update. Keys: tech_spec, tasks, work_in_progress,
        routing, error.
    """
    raise NotImplementedError(
        "TODO: implement pm_node — see Task 3 in the docstring above."
    )
