"""
Lab 2.1 — Entry Point
======================

Runs the PM agent against the default requirement, or a custom one
supplied via the command line.

Usage
-----
    python main.py
    python main.py "Build a CLI tool that counts word frequency in a file"
"""

import sys
from dotenv import load_dotenv

load_dotenv()

from orchestration.graph import graph
from state import PMState


DEFAULT_REQUIREMENT = (
    "Build a small Flask REST API with two endpoints: "
    "GET /health that returns {\"status\": \"ok\", \"version\": \"1.0\"}, "
    "and GET /items that returns a hardcoded JSON list of five item objects, "
    "each with an 'id' (integer) and a 'name' (string) field. "
    "The app should run on port 8080."
)


def run(requirement: str) -> None:
    initial: PMState = {
        "user_requirement": requirement,
        "tech_spec": "",
        "tasks": [],
        "work_in_progress": [],
        "routing": "",
        "error": "",
    }

    print(f"\n{'='*70}")
    print(f"REQUIREMENT:\n{requirement}")
    print(f"{'='*70}\n")

    final = graph.invoke(initial)

    # Progress log
    print("[PROGRESS LOG]")
    for note in final.get("work_in_progress", []):
        print(f"  {note}")

    if final.get("error"):
        print(f"\n[ERROR] {final['error']}")
        return

    # Tech spec preview
    spec_lines = final.get("tech_spec", "").splitlines()
    preview = "\n".join(spec_lines[:8])
    print(f"\n[TECH SPEC — first 8 lines]\n{preview}")
    if len(spec_lines) > 8:
        print(f"  ... ({len(spec_lines) - 8} more lines)")

    # Task list
    tasks = final.get("tasks", [])
    print(f"\n[TASKS — {len(tasks)} total]")
    for task in tasks:
        print(f"  {task['task_id']}  {task['title']}")
        print(f"        file: {task['file_path']}")
        print(f"        criteria: {len(task['acceptance_criteria'])} checks")

    print(f"\n{'='*70}")
    print("PM Agent complete.")


if __name__ == "__main__":
    requirement = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_REQUIREMENT
    run(requirement)
