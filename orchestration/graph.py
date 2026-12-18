"""
Lab 2.1 — LangGraph Graph Definition
======================================

Wires the PM node into a single-node StateGraph.
You do not need to modify this file.

Graph structure
---------------

    [START]
       │
       ▼
   [pm_node]   ← your implementation in agents/pm_agent.py
       │
       ▼
     [END]

There is no conditional routing in Lab 2.1 — the PM node always
transitions to END regardless of success or failure (it signals
failure through state["error"] and state["routing"] instead of
raising an exception out of the graph).

This single-node pattern is intentional: the goal of Lab 2.1 is to
learn how to build and test an agent node in isolation before wiring
it together with other agents in Labs 2.2 and 2.3.
"""

from langgraph.graph import StateGraph, START, END

from state import PMState
from agents.pm_agent import pm_node


def build_graph() -> StateGraph:
    """Construct and compile the PM agent graph."""
    builder = StateGraph(PMState)
    builder.add_node("pm_node", pm_node)
    builder.add_edge(START, "pm_node")
    builder.add_edge("pm_node", END)
    return builder.compile()


# Compiled graph — import this in main.py and tests.
graph = build_graph()
