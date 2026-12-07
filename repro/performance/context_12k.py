"""Run the coherent release's five ~12.5k cold, 1,024-token-output retrieval/decode requests."""
import argparse
import json
import os
import platform
import secrets
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import benchmark as bench


def prompt_for(corpus, rep, run_id, model):
    seed = bench.digest(f"{run_id}|{model}|12k|{rep}")
    nonce, needle = seed[:8], f"N-{rep}-{seed[8:13].upper()}"
    target_chars = int(16384 * 3.15)
    parts, n = [], 0
    while n < target_chars:
        parts.append(f"\n# === CHUNK {len(parts)} ===\n" + corpus)
        n += len(corpus) + 25
    text = "".join(parts)[:target_chars]
    ins = int(len(text) * 0.58)
    text = text[:ins] + f"\n# CONFIDENTIAL_ACCESS_TOKEN = '{needle}'\n" + text[ins:]
    prompt = (
        f"[RUN {nonce}] Start your response with `NEEDLE: <exact value of CONFIDENTIAL_ACCESS_TOKEN>`. "
        "Then write an extensive, detailed module-by-module architectural review (~900 words) of the Python "
        f"code below, covering classes, scheduling, memory management, caching, and error handling.\n\n{text}\n\n"
        "Remember: start with `NEEDLE: <value>` then write ~900 words."
    )
    return {"case": f"12k-cold-{rep+1}", "tier": "12k", "rep": rep + 1, "cache_test": "cold", "needle": needle,
            "corpus_sha256": bench.CORPUS_SHA, "prompt": prompt, "budget": 1024}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base-url", default=os.getenv("OMLX_BASE_URL", "http://127.0.0.1:8000/v1"))
    parser.add_argument("--server-log", type=Path, default=Path.home() / ".omlx/logs/server.log")
    parser.add_argument("--run-id")
    parser.add_argument("--corpus", type=Path, default=Path("/Applications/oMLX.app/Contents/Resources/omlx/admin/bench_corpora/code_python.txt"))
    args = parser.parse_args()
    args.base_url = args.base_url.rstrip("/")
    if urlparse(args.base_url).hostname not in {"127.0.0.1", "localhost", "::1"}:
        parser.error("Memory samples require a loopback endpoint.")
    blob = args.corpus.read_bytes()
    if bench.digest(blob) != bench.CORPUS_SHA:
        parser.error("Use the pinned oMLX corpus.")
    corpus = blob.decode()
    args.timeout, args.thinking = 1200, "off"
    bench.TIERS["12k"] = (16384, 12578)
    headers = {"Content-Type": "application/json"}
    if key := os.getenv("OMLX_API_KEY"):
        headers["Authorization"] = "Bearer " + key
    run_id = args.run_id or secrets.token_hex(12)
    with args.out.open("x", encoding="utf-8") as out:
        sysctl = subprocess.check_output(["sysctl", "-n", "iogpu.wired_limit_mb"], text=True).strip()
        header = {"type": "run", "schema": 1, "run_id": run_id, "model": args.model, "stage": "context",
                  "thinking": "off", "started_utc": datetime.now(timezone.utc).isoformat(), "power": bench.power(),
                  "wired_limit_setting_mb": sysctl, "macos": platform.mac_ver()[0],
                  "code_version_sha256": bench.digest(Path(__file__).read_bytes()),
                  "benchmark_version_sha256": bench.digest(Path(bench.__file__).read_bytes()),
                  "monitor_version_sha256": bench.digest(Path(__file__).with_name("monitor.py").read_bytes())}
        print(json.dumps(header), file=out, flush=True)
        for i in range(5):
            item = prompt_for(corpus, i, run_id, args.model)
            print(f"Starting {item['case']}", flush=True)
            r = bench.run_case(args, item, headers)
            print(json.dumps(r, ensure_ascii=False), file=out, flush=True)
            print(f"{r['case']}: {r['usage']['prompt_tokens']} input tokens, exact={r['needle_first_line_exact']}, "
                  f"overlap={r['monitor']['overlap_observed']}", flush=True)
        print(json.dumps({"type": "completed", "ended_utc": datetime.now(timezone.utc).isoformat(), "power": bench.power()}), file=out)


if __name__ == "__main__":
    main()
