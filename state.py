"""
Shared state schema for the PM Agent (Lab 2.1).

This is the first version of ProjectState. It will grow in Labs 2.2
and 2.3 as the Coder agent and the combined pipeline are added.

You do not need to modify this file.

Reading guide
-------------
LangGraph passes this TypedDict through the graph automatically. Every
node receives the full state and returns a *partial* dict — only the
keys it wants to update. LangGraph merges those partial updates back
into the state before calling the next node.

The Annotated[list, operator.add] fields use a *reducer*: instead of
overwriting the list, LangGraph appends whatever the node returns.
This means two nodes can both write to work_in_progress without
clobbering each other — essential once the Coder agent is added in
Lab 2.3.
"""

import operator
from typing import Annotated
from typing_extensions import TypedDict


class CodingTask(TypedDict):
    """A single unit of coding work the PM hands off to the Coder."""
    task_id: str                       # "task_1", "task_2", …
    title: str                         # Short title for display
    description: str                   # Full self-contained spec for the Coder
    acceptance_criteria: list[str]     # Concrete pass/fail checks
    status: str                        # "pending" (set by PM; Coder will update)
    file_path: str                     # Target file, e.g. "src/app.py"


class PMState(TypedDict):
    """
    State for the PM agent graph (Lab 2.1).

    Fields
    ------
    user_requirement : str
        The raw requirement from the user. Written once at entry; never
        modified by any node.

    tech_spec : str
        The structured technical specification produced by the PM.
        Empty string until the PM node writes it.

    tasks : list[CodingTask]
        The decomposed task list produced by the PM. Empty list until
        the PM node writes it. Replaced wholesale (no reducer) because
        the PM produces the definitive task list in one shot.

    work_in_progress : Annotated[list[str], operator.add]
        Chronological log of progress notes. Each node appends a list
        of strings; operator.add concatenates them so no entry is lost.
        Intentionally uses a reducer here so this field is compatible
        with the combined state in Lab 2.3.

    routing : str
        Controls graph flow after the PM node runs.
        "done"  — normal completion or unrecoverable error (→ END).
        No other values are used in Lab 2.1 (single-node graph).

    error : str
        Empty string on success. Set to a non-empty error message by
        any node that fails unrecoverably.
    """
    user_requirement: str
    tech_spec: str
    tasks: list[CodingTask]
    work_in_progress: Annotated[list[str], operator.add]
    routing: str
    error: str
