"""Compare two explicitly named models from fresh loads, then restore the designated default."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from urllib.parse import quote, urlparse
from urllib.request import Request, urlopen

from benchmark import power


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True, help="Must be the configured default and initial resident.")
    parser.add_argument("--dir", required=True, type=Path)
    parser.add_argument("--base-url", default=os.getenv("OMLX_BASE_URL", "http://127.0.0.1:8000/v1"))
    parser.add_argument("--server-log", type=Path, default=Path.home() / ".omlx/logs/server.log")
    args = parser.parse_args()
    api = args.base_url.rstrip("/")
    if urlparse(api).hostname not in {"127.0.0.1", "localhost", "::1"}:
        parser.error("Use a loopback endpoint.")
    if args.baseline == args.candidate:
        parser.error("The baseline and candidate must differ.")
    if power()["source"] != "AC Power":
        parser.error("AC power is required for this paired comparison.")
    records = args.dir / "fresh-pair-events.jsonl"
    outputs = [args.dir / (arm + "-short-fresh.jsonl") for arm in ("baseline", "candidate")]
    if any(f.exists() for f in [records, *outputs]):
        parser.error("The fresh pair requires unused output names.")
    headers = {}
    if key := os.getenv("OMLX_API_KEY"):
        headers["Authorization"] = "Bearer " + key

    def get_state():
        with urlopen(Request(api.removesuffix("/v1") + "/api/status", headers=headers), timeout=5) as s:
            return json.load(s)

    def event(name, state):
        allowed = {args.candidate, args.baseline}
        ane = [entry for entry in (state.get("ane_prefill") or {}).get("models", []) if entry.get("model_id") in allowed]
        row = {"event": name, "utc": datetime.now(timezone.utc).isoformat(), "default_model": state["default_model"],
               "pair_resident": [v for v in state["loaded_models"] if v in allowed],
               "other_models_loaded": len(set(state["loaded_models"]) - allowed), "ane": ane,
               "active_requests": state["active_requests"], "waiting_requests": state["waiting_requests"], "power": power()}
        with records.open("a", encoding="utf-8") as f:
            print(json.dumps(row), file=f)

    def assert_default(state):
        if state["default_model"] != args.candidate:
            raise RuntimeError("The serving default changed; preserving the current settings.")

    def require_idle(timeout, *, allow_wait):
        deadline = time.monotonic() + timeout
        consecutive = 0
        while time.monotonic() < deadline:
            state = get_state()
            assert_default(state)
            if state["active_requests"] or state["waiting_requests"] or state.get("models_loading"):
                if not allow_wait:
                    event("external_activity_no_switch", state)
                    return False
                consecutive = 0
            else:
                consecutive += 1
                if consecutive == 3:
                    return True
            time.sleep(2)
        event("idle_timeout_no_switch", get_state())
        return False

    def post(model, operation):
        req = Request(api + "/models/" + quote(model, safe="") + "/" + operation, data=b"", headers=headers, method="POST")
        with urlopen(req, timeout=240) as response:
            result = json.load(response)
        if result.get("status") != "ok":
            raise RuntimeError(f"Unexpected response to {operation}: {result.get('status')}")

    def unload_if_idle(model, *, restoring=False):
        nonlocal changed
        if not require_idle(180 if not restoring else 1800, allow_wait=restoring):
            return False
        state = get_state()
        assert_default(state)
        if state["active_requests"] or state["waiting_requests"] or state.get("models_loading"):
            event("new_activity_no_unload", state)
            return False
        if set(state["loaded_models"]) != {model}:
            raise RuntimeError("Resident models changed, skipping unload.")
        event("before_unload_" + model, state)
        if not restoring:
            changed = True
        post(model, "unload")
        return True

    def load_on_empty(model):
        state = get_state()
        assert_default(state)
        if state["loaded_models"] or state["active_requests"] or state["waiting_requests"] or state.get("models_loading"):
            raise RuntimeError("Server is no longer empty; did not start a load.")
        post(model, "load")
        state = get_state()
        assert_default(state)
        if set(state["loaded_models"]) != {model}:
            raise RuntimeError("Unexpected residents after a requested load.")
        event("after_load_" + model, state)

    def measure(model, out):
        print("Measuring " + model, flush=True)
        pos = args.server_log.stat().st_size if args.server_log.is_file() else None
        subprocess.run([sys.executable, "-B", str(Path(__file__).with_name("benchmark.py")), "--model", model,
                        "--stage", "short", "--base-url", api, "--server-log", str(args.server_log), "--out", str(out)], check=True)
        state = get_state()
        assert_default(state)
        event("after_measure_" + model, state)
        if pos is not None and out.is_file():
            archive_cycle_counts(out, args.server_log, pos)

    state = get_state()
    assert_default(state)
    if set(state["loaded_models"]) != {args.candidate}:
        parser.error("Candidate must be the only initial resident.")
    event("initial", state)
    changed = False
    try:
        if not unload_if_idle(args.candidate):
            return 2
        load_on_empty(args.baseline)
        measure(args.baseline, outputs[0])
    finally:
        if changed:
            state = get_state()
            assert_default(state)
            if set(state["loaded_models"]) == {args.baseline}:
                if not unload_if_idle(args.baseline, restoring=True):
                    raise RuntimeError("Could not restore without interrupting active requests.")
                state = get_state()
            if not state["loaded_models"]:
                load_on_empty(args.candidate)
            elif set(state["loaded_models"]) != {args.candidate}:
                raise RuntimeError("Another resident arrived; did not unload it.")
            event("restored", get_state())
    if not require_idle(8, allow_wait=False):
        return 2
    measure(args.candidate, outputs[1])
    return 0


def archive_cycle_counts(out, path, start):
    """Require ten complete, nonoverlapping 1,024-token jobs and matching terminal records."""
    rows = [r for r in map(json.loads, out.read_text().splitlines()) if r.get("case") in {"code", "prose"}]
    valid = len(rows) == 10 and all(
        r["monitor"]["overlap_observed"] is False and r["usage"]["completion_tokens"] == 1024 for r in rows
    )
    observed = []
    pattern = re.compile(r"MTP\[(\d+)\] finish=length tokens=1024 cycles=(\d+) tok/cycle=[\d.]+ accept=(\d+)/(\d+)")
    if valid:
        for _ in range(5):
            with path.open("rb") as f:
                f.seek(start)
                delta = f.read().decode(errors="replace")
            observed = pattern.findall(delta)
            if len(observed) >= len(rows):
                break
            time.sleep(0.3)
        valid = (len(observed) == len(rows) and len({m[0] for m in observed}) == len(rows)
                 and not re.search(r"finish=(?:late-join-handoff|batch-parked)", delta))
    metrics = []
    if valid:
        for row, (engine_index, cycles, accepted, proposed) in zip(rows, observed):
            metrics.append({"case": row["case"], "rep": row["rep"], "response_id": row["response_id"],
                            "engine_index": int(engine_index), "output_tokens": 1024, "cycles": int(cycles),
                            "tokens_per_cycle": 1024 / int(cycles), "accepted_draft_tokens": int(accepted),
                            "proposed_draft_tokens": int(proposed)})
    out.with_suffix(".cycles.json").write_text(json.dumps({"aligned": valid, "records": metrics}, indent=2) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
