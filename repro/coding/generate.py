"""Capture a localhost completion for each task. Supports resuming an interrupted run."""
import argparse
import hashlib
import json
import os
import time
import urllib.parse
import urllib.request
from pathlib import Path
from benchdata import SUITES, load_tasks, make_prompt


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--suite", choices=SUITES, required=True)
    parser.add_argument("--data", type=Path, required=True, help="HumanEval or MBPP JSONL from oMLX.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    args = parser.parse_args()
    url = urllib.parse.urlsplit(args.base_url)
    if url.scheme != "http" or url.hostname not in ("127.0.0.1", "::1", "localhost") or url.username or url.password:
        parser.error("Please use the local oMLX server URL.")
    api_key = os.environ.get("OMLX_API_KEY")
    http = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    endpoint = args.base_url.rstrip("/") + "/chat/completions"
    tasks = load_tasks(args.data, args.suite)
    kind, _, thinking, max_tokens = SUITES[args.suite]
    digest = hashlib.sha256(args.data.read_bytes()).hexdigest()
    previous = [json.loads(line) for line in args.out.read_text().splitlines() if line] if args.out.exists() else []
    if [r["task_id"] for r in previous] != [t["task_id"] for t in tasks[:len(previous)]]:
        raise ValueError("Output contains a different set or order of tasks")
    for row in previous:
        if (row["model"], row["suite"], row["dataset_sha256"]) != (args.model, args.suite, digest):
            raise ValueError("Existing output uses a different model, suite, or dataset")
    with args.out.open("a", encoding="utf-8", buffering=1) as out:
        for n, task in enumerate(tasks[len(previous):], start=len(previous)+1):
            prompt = make_prompt(kind, task)
            payload = {"model": args.model, "messages": [{"role": "user", "content": prompt}],
                       "temperature": 0, "max_tokens": max_tokens, "chat_template_kwargs": {"enable_thinking": thinking}}
            headers = {"Content-Type": "application/json"}
            if api_key:
                headers["Authorization"] = "Bearer " + api_key
            start = time.monotonic()
            req = urllib.request.Request(endpoint, data=json.dumps(payload).encode(), headers=headers)
            with http.open(req, timeout=1800) as resp:
                data = json.load(resp)
            elapsed = time.monotonic() - start
            choice = data["choices"][0]
            usage = data.get("usage") or {}
            if data.get("model") != args.model:
                raise RuntimeError("Server responded with a different model ID")
            final = choice["message"].get("content") or ""
            if "</think>" in final:
                final = final.rsplit("</think>", 1)[1].lstrip()
            elif final.lstrip().startswith("<think>"):
                final = ""
            record = {"task_id":task["task_id"], "model":args.model, "suite":args.suite,
                      "dataset_sha256":digest,"raw":final,
                      "finish_reason":choice["finish_reason"], "completion_tokens":usage.get("completion_tokens"),
                      "reasoning_tokens":(usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                      "decode_tps":usage.get("generation_tokens_per_second"), "elapsed_s":round(elapsed,3)}
            print(json.dumps(record, ensure_ascii=False), file=out)
            if n % 16 == 0 or n == len(tasks):
                print(f"{args.suite}: {n}/{len(tasks)}", flush=True)

if __name__ == "__main__":
    main()
