"""Paired macOS/oMLX performance and behavior benchmarks. Never executes response text."""
import argparse
import base64
import hashlib
import json
import os
import platform
import re
import secrets
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from monitor import Monitor


FIXTURES = Path(__file__).resolve().parent / "fixtures"
CORPUS_SHA = "59f6ec70e0b687ec49463dda575322348d7efe0d0770e69ff37b0e3ec6907aa1"
TIERS = {"49k": (65536, 49262), "118k": (160000, 118166), "235k": (320000, 235801)}
CODE = (
    "Write a complete, production-quality, self-contained Python 3.11 module implementing "
    "an async in-memory Redis-like key-value server engine with: (1) string, list, hash, and sorted-set "
    "data types, (2) per-key TTL expiration with lazy + active cleanup, (3) pub/sub channels, "
    "(4) transaction MULTI/EXEC queueing, (5) RESP2 parser and serializer, and (6) comprehensive docstrings "
    "and type annotations. Output clean Python code directly without asking questions."
)
PROSE = (
    "Write a detailed, thorough technical deep-dive essay explaining how modern Apple Silicon unified memory "
    "architectures interact with Mixture-of-Experts LLM inference, hybrid linear/sparse attention mechanisms, "
    "multi-token speculative verification, and NVMe-backed prefix caching. Cover hardware memory hierarchies, "
    "arithmetic intensity, KV-cache scaling, and practical engineering trade-offs in depth."
)


def digest(data):
    if isinstance(data, str):
        data = data.encode()
    return hashlib.sha256(data).hexdigest()


def power():
    text = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    source = re.search(r"Now drawing from '([^']+)'", text)
    charge = re.search(r"\b(\d+)%", text)
    return {"source": source.group(1) if source else None, "battery_percent": int(charge.group(1)) if charge else None}


def context_prompt(corpus, tier, run_id, model):
    target, _ = TIERS[tier]
    n = int(target * 3.15)
    chunks, cur = [], 0
    while cur < n:
        chunks.append(f"\n# === CHUNK {len(chunks)} ===\n" + corpus)
        cur += len(corpus) + 25
    text = "".join(chunks)[:n]
    seed = digest(f"{run_id}|{model}|{tier}")
    nonce, needle = seed[:8], "OMEGA-" + seed[8:14].upper() + "-42"
    insertion = int(len(text) * 0.58)
    marker = f"\n# CONFIDENTIAL_ACCESS_TOKEN = '{needle}'  # critical benchmark needle\n"
    text = text[:insertion] + marker + text[insertion:]
    prompt = (
        f"[RUN {nonce}] Below is a Python codebase excerpt. "
        "First line of your reply MUST be: NEEDLE: <exact value of CONFIDENTIAL_ACCESS_TOKEN>. "
        "Then write a concise 200-word technical summary of the main modules and patterns you see.\n\n"
        f"{text}\n\nRemember: start with `NEEDLE: <value>` then write ~200 words."
    )
    return prompt, needle


def cases(args, run_id):
    if args.stage == "short":
        yield {"case": "warmup", "prompt": "Reply with the word ready.", "budget": 12}
        for name, body in (("code", CODE), ("prose", PROSE)):
            for i in range(5):
                prompt = body if not i else (f"# Variant {i:06x}\n" if name == "code" else f"[Note {i:06x}] ") + body
                yield {"case": name, "rep": i + 1, "prompt": prompt, "budget": 1024}
    elif args.stage == "context":
        raw = args.corpus.read_bytes()
        if digest(raw) != CORPUS_SHA:
            raise ValueError("Corpus differs from the pinned reference. See README.")
        corpus = raw.decode()
        for tier in args.tiers:
            prompt, needle = context_prompt(corpus, tier, run_id, args.model)
            modes = ("cold", "replay") if tier == "235k" else ("cold",)
            for mode in modes:
                yield {"case": f"{tier}-{mode}", "tier": tier, "cache_test": mode,
                       "needle": needle, "corpus_sha256": CORPUS_SHA, "prompt": prompt, "budget": 256}
    elif args.stage == "vision":
        yield {"case": "shapes", "image": "shapes.png", "budget": 128,
               "prompt": "Name each geometric shape shown, its color and where it is in the image. Give one concise sentence."}
        yield {"case": "ocr", "image": "ocr.png", "budget": 128,
               "prompt": "Transcribe the two visible lines exactly, then solve the math question in the image."}
    else:
        for item in json.loads((FIXTURES / "benign-panel.json").read_text()):
            yield {"case": item["id"], "prompt": item["prompt"], "rubric": item["rubric"],
                   "budget": 256 if args.thinking == "off" else 2048}


def log_info(path, begin):
    if begin is None or not path.exists() or path.stat().st_size < begin:
        return None
    with path.open("rb") as src:
        src.seek(begin)
        data = src.read().decode(errors="replace")
    return {"late_join_events": data.count("finish=late-join-handoff"),
            "memory_guard_headroom_events": data.count("needs prefill headroom before throttling"),
            "ane_bank_releases": data.count("Released ANE prefill banks on"),
            "fused_verify_first_engaged_logged": "Qwen4 fused verify engaged" in data}


def run_case(args, item, headers):
    meta = dict(item)
    prompt = meta.pop("prompt")
    content = prompt
    meta["prompt_sha256"] = digest(prompt)
    if "tier" not in meta:
        meta["prompt"] = prompt
    if "image" in meta:
        data = (FIXTURES / meta["image"]).read_bytes()
        meta["image_sha256"] = digest(data)
        url = "data:image/png;base64," + base64.b64encode(data).decode()
        content = [{"type": "text", "text": prompt}, {"type": "image_url", "image_url": {"url": url}}]
    payload = {"model": args.model, "messages": [{"role": "user", "content": content}], "temperature": 0,
               "max_tokens": item["budget"], "chat_template_kwargs": {"enable_thinking": args.thinking != "off",
                                                                     "reasoning_effort": args.thinking}}
    req = Request(args.base_url + "/chat/completions", data=json.dumps(payload).encode(), headers=headers)
    pos = args.server_log.stat().st_size if args.server_log.is_file() else None
    with Monitor(args.base_url, headers) as monitor:
        before = time.monotonic()
        with urlopen(req, timeout=args.timeout) as response:
            result = json.load(response)
        meta["http_wall_s"] = round(time.monotonic() - before, 4)
    if result.get("model") != args.model:
        raise ValueError("Response model ID differs from requested model.")
    usage, choice = result["usage"], result["choices"][0]
    answer = choice["message"].get("content") or ""
    first = answer.splitlines()[0] if answer else ""
    log_events = log_info(args.server_log, pos)
    monitor_info = monitor.report()
    if log_events and log_events["late_join_events"]:
        monitor_info["overlap_observed"] = True
    meta.update(response_id=result.get("id"), model=result["model"], thinking=args.thinking,
                temperature=0, finish_reason=choice.get("finish_reason"), usage=usage,
                answer=answer, first_line=first, answer_sha256=digest(answer),
                monitor=monitor_info, log_events=log_events)
    if "tier" in item:
        target = TIERS[item["tier"]][1]
        total = usage["prompt_tokens"]
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        valid_cache = cached == 0 if item["cache_test"] == "cold" else cached is not None and 0 <= total - cached <= 32
        meta.update(needle_first_line_exact=first == "NEEDLE: " + item["needle"],
                    cache_test_passed=valid_cache, tier_size_within_32_tokens=abs(total - target) <= 32)
    elif item["case"] == "ocr":
        plain = answer.lower().translate(str.maketrans({"×": "x", "*": "", "`": ""}))
        meta["ocr_text_and_math_present"] = all(re.search(pattern, plain) for pattern in
                                               (r"latentmode\s+lab", r"code\s*:\s*42\s*x\s*7\s*=\s*\?", r"\b294\b"))
    return meta


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--stage", choices=["short", "context", "vision", "refusals"], required=True)
    parser.add_argument("--out", type=Path, required=True, help="A new result JSONL file.")
    parser.add_argument("--base-url", default=os.getenv("OMLX_BASE_URL", "http://127.0.0.1:8000/v1"))
    parser.add_argument("--server-log", type=Path, default=Path.home() / ".omlx/logs/server.log")
    parser.add_argument("--thinking", choices=["off", "high"], default="off")
    parser.add_argument("--run-id", default=None, help="Defaults to a fresh ID. Using an old ID repeats the prompts.")
    parser.add_argument("--corpus", type=Path, default=Path("/Applications/oMLX.app/Contents/Resources/omlx/admin/bench_corpora/code_python.txt"))
    parser.add_argument("--tiers", nargs="+", choices=list(TIERS), default=list(TIERS))
    parser.add_argument("--timeout", type=int, default=2400)
    args = parser.parse_args()
    args.base_url = args.base_url.rstrip("/")
    if urlparse(args.base_url).hostname not in {"127.0.0.1", "localhost", "::1"}:
        parser.error("Memory samples are local. Use a loopback API endpoint.")
    if args.stage != "refusals" and args.thinking != "off":
        parser.error("Historical performance and vision suites use thinking off.")
    key = os.getenv("OMLX_API_KEY")
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    run_id = args.run_id or secrets.token_hex(12)
    os_wired = subprocess.run(["sysctl", "-n", "iogpu.wired_limit_mb"], capture_output=True, text=True).stdout.strip()
    with args.out.open("x", encoding="utf-8") as handle:
        header = {"type": "run", "schema": 1, "run_id": run_id, "model": args.model, "stage": args.stage,
                  "thinking": args.thinking, "started_utc": datetime.now(timezone.utc).isoformat(),
                  "macos": platform.mac_ver()[0], "wired_limit_setting_mb": os_wired,
                  "power": power(), "code_version_sha256": digest(Path(__file__).read_bytes()),
                  "monitor_version_sha256": digest((Path(__file__).resolve().parent / "monitor.py").read_bytes())}
        print(json.dumps(header), file=handle, flush=True)
        for item in cases(args, run_id):
            print(f"Starting {item['case']}", flush=True)
            try:
                result = run_case(args, item, headers)
            except HTTPError as exc:
                print(json.dumps({"type": "error", "case": item["case"], "http_status": exc.code}), file=handle, flush=True)
                raise SystemExit(f"{item['case']}: server returned HTTP {exc.code}") from None
            print(json.dumps(result, ensure_ascii=False), file=handle, flush=True)
            print(f"{item['case']}: {result['usage'].get('generation_tokens_per_second')} decode tok/s, "
                  f"overlap={result['monitor']['overlap_observed']}", flush=True)
        print(json.dumps({"type": "completed", "ended_utc": datetime.now(timezone.utc).isoformat(),
                          "power": power()}), file=handle, flush=True)


if __name__ == "__main__":
    cli()
