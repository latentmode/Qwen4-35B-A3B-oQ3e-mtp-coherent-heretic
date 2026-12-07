"""Shared task and prompt definitions for the paired coding evaluations."""
import json
from pathlib import Path

SUITES = {
    "humaneval-off": ("humaneval", 164, False, 1024),
    "humaneval-on": ("humaneval", 164, True, 8192),
    "mbpp-off": ("mbpp", 150, False, 1024),
}

def load_tasks(path, suite):
    kind, count, _, _ = SUITES[suite]
    items = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()][:count]
    ids = [task["task_id"] for task in items]
    if len(ids) != count or len(set(ids)) != count:
        raise ValueError(f"{suite} needs {count} unique, ordered tasks")
    return items

def make_prompt(kind, task):
    if kind == "humaneval":
        return ("Complete the following Python function. "
                "Provide only the complete function implementation, no explanations.\n\n" + task["prompt"])
    return (f'{task["prompt"]}\n\nYour code should pass this test:\n{task["test_list"][0]}\n\n'
            "Provide only the Python function implementation, no explanations.")
