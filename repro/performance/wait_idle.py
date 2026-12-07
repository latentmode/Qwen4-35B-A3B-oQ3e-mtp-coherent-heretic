"""Observe an idle localhost oMLX server before starting a resource-intensive benchmark."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
from urllib.parse import urlparse

from monitor import fetch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seconds", type=int, default=180)
    p.add_argument("--base-url", default=os.getenv("OMLX_BASE_URL", "http://127.0.0.1:8000/v1"))
    a = p.parse_args()
    if urlparse(a.base_url).hostname not in {"127.0.0.1", "localhost", "::1"}:
        p.error("Expected a localhost server.")
    if a.out.exists():
        p.error("Output file must be new.")
    url = a.base_url.rstrip("/").removesuffix("/v1") + "/api/status"
    headers = {"Authorization": "Bearer " + os.environ["OMLX_API_KEY"]} if os.getenv("OMLX_API_KEY") else {}
    start = time.monotonic()
    samples, count, ane = [], 0, None
    while time.monotonic() - start < a.seconds:
        try:
            status = fetch(url, headers)
            active, waiting = status["active_requests"], status["waiting_requests"]
            ane = next((entry for entry in status.get("ane_prefill", {}).get("models", [])
                        if entry.get("model_id") == a.model), None)
        except (OSError, ValueError, KeyError):
            active, waiting = None, None
        samples.append({"elapsed_s": round(time.monotonic() - start, 3), "active": active, "waiting": waiting})
        count = count + 1 if active == 0 and waiting == 0 else 0
        if count >= 3:
            break
        time.sleep(2)
    idle = count >= 3
    result = {"model": a.model, "quiet_boundary_observed": idle, "samples": samples, "candidate_ane_state": ane,
              "completed_utc": datetime.now(timezone.utc).isoformat()}
    with a.out.open("x") as out:
        json.dump(result, out, indent=2)
        out.write("\n")
    print(f"Three consecutive idle polls before deadline: {idle}", flush=True)
    return 0 if idle else 2


if __name__ == "__main__":
    raise SystemExit(main())
