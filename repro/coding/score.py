"""Score complete HumanEval and MBPP runs with an isolated macOS test worker."""
import argparse
import ast
import ctypes
import hashlib
import json
import platform
import re
import subprocess
import sys
import textwrap
import time
from pathlib import Path

from benchdata import SUITES, load_tasks

HERE = Path(__file__).resolve().parent


def snippet(raw):
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", raw, re.S | re.I)
    return blocks[-1].strip("\n") if blocks else raw.strip("\n")


def assemble(item, raw):
    code = textwrap.dedent(snippet(raw)).strip("\n")
    prompt = item["prompt"]
    try:
        tree = ast.parse(code)
    except SyntaxError:
        tree = None
    if tree and any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == item["entry_point"]
                    for node in tree.body):
        # Include the original imports and helpers but exclude the docstring-only target stub.
        definitions = ast.parse(prompt).body
        target = next(n for n in definitions if isinstance(n, ast.FunctionDef) and n.name == item["entry_point"])
        prefix = "".join(prompt.splitlines(keepends=True)[:target.lineno - 1])
        return prefix + "\n" + code
    if re.search(r"(?m)^\s*(?:async\s+)?def\s+" + re.escape(item["entry_point"]) + r"\b", code):
        return code  # A malformed complete definition remains a syntax failure.
    return prompt.rstrip() + "\n" + textwrap.indent(code, "    ")


if sys.platform == "darwin":
    _rusage = ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage
    _rusage.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_void_p)


def grade(payload):
    command = [sys.executable, "-I", "-S", "-B", str(HERE / "worker.py")]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                          text=True, env={"PATH": "/usr/bin", "LC_ALL": "C"}, cwd="/", close_fds=True) as child:
        # Bound resident memory from the parent even for extension-module allocations.
        # Darwin rusage_info_v0 contains ri_resident_size after a UUID and six uint64 values.
        rusage = (ctypes.c_uint64 * 12)()
        deadline = time.monotonic() + 6
        child.stdin.write(json.dumps(payload))
        child.stdin.close()
        while child.poll() is None:
            status = _rusage(child.pid, 0, ctypes.byref(rusage))
            # Offset 16 bytes UUID + 6 uint64 fields (user/system/wakeups/interrupts/pageins/wired).
            exceeded = status == 0 and rusage[8] > 512 * 1024**2
            if exceeded or time.monotonic() > deadline:
                child.kill()
                child.wait()
                return {"passed": False, "reason": "memory-limit" if exceeded else "wall-timeout"}
            time.sleep(0.025)
        result = child.stdout.read(4096).strip()
        if not result:
            return {"passed": False, "reason": f"worker exit {child.returncode} without score"}
        return json.loads(result)


def preflight():
    r = grade({"preflight": True, "solution": "from typing import List\nimport math\ndef f(a: List): return math.prod(a)",
               "entry_point": "f", "tests": "def check(f): assert f([2,3])==6"})
    if r != {"passed": True}:
        raise RuntimeError(f"OS sandbox preflight failed: {r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path, help="Generated JSONL responses or an archived JSON object with a records list.")
    ap.add_argument("--suite", choices=SUITES, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    if platform.system() != "Darwin":
        ap.error("This evaluator requires macOS for OS-enforced Seatbelt isolation.")
    items = load_tasks(args.data, args.suite)
    kind, _, thinking, max_tokens = SUITES[args.suite]
    if args.input.suffix == ".jsonl":
        data = [json.loads(l) for l in args.input.read_text().splitlines() if l]
    else:
        data = json.loads(args.input.read_text())["records"]
    if len(items) != len(data):
        raise ValueError("All task results are required, including empty or truncated completions")
    check_ids = [i['task_id'] for i in items]
    if check_ids != [r["task_id"] for r in data]:
        raise ValueError("Task IDs or order do not match the dataset")
    digest = hashlib.sha256(args.data.read_bytes()).hexdigest()
    if any(r.get("suite", args.suite) != args.suite or r.get("dataset_sha256", digest) != digest for r in data):
        raise ValueError("Input completion metadata does not match the suite and dataset")
    preflight()
    rows = []
    for item, record in zip(items, data):
        if not record["raw"].strip():
            result = {"passed": False, "reason": "empty answer"}
        elif kind == "humaneval":
            result = grade({"solution": assemble(item, record["raw"]), "tests": item["test"], "entry_point": item["entry_point"]})
        else:
            program = (item.get("test_setup_code") or "") + "\n\n" + snippet(record["raw"]).strip()
            result = grade({"solution": program, "tests": "\n".join(item["test_list"])})
        rows.append({"task_id": item["task_id"], **result, "finish_reason": record["finish_reason"],
                     "raw_sha256": hashlib.sha256(record["raw"].encode()).hexdigest()})
    scored = {"suite": args.suite, "temperature": 0, "thinking": thinking, "max_tokens": max_tokens,
              "dataset_sha256": digest, "total": len(rows),
              "passed": sum(r["passed"] for r in rows), "truncated": sum(r["finish_reason"] == "length" for r in rows),
              "tasks": rows}
    args.output.write_text(json.dumps(scored, indent=2)+"\n")
    print("Passed:", scored["passed"], "Truncated:", scored["truncated"])
    print("Failures:", [(r["task_id"], r["reason"]) for r in rows if not r["passed"]])


if __name__ == "__main__":
    main()
