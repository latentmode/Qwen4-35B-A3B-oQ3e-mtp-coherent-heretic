"""Sample macOS process/system memory and oMLX server concurrency without changing them."""
import ctypes
import json
import re
import subprocess
import threading
import time
from urllib.request import Request, urlopen


def fetch(url, headers):
    with urlopen(Request(url, headers=headers), timeout=3) as response:
        return json.load(response)


def vm_bytes():
    data = subprocess.check_output(["vm_stat"], text=True, timeout=2)
    page = int(re.search(r"page size of (\d+) bytes", data).group(1))
    return {
        "system_wired_bytes": page * int(re.search(r"Pages wired down:\s+(\d+)", data).group(1)),
        "system_active_bytes": page * int(re.search(r"Pages active:\s+(\d+)", data).group(1)),
    }


class UsageV0(ctypes.Structure):
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [
        (name, ctypes.c_uint64) for name in (
            "user_time", "system_time", "package_wakeups", "interrupt_wakeups", "pageins",
            "wired", "resident", "footprint", "start_time", "exit_time",
        )
    ]


class Monitor:
    def __init__(self, base_url, headers):
        self.base = base_url.removesuffix("/v1")
        self.headers = headers
        self.pid = fetch(self.base + "/health", headers)["pid"]
        self.lib = ctypes.CDLL("/usr/lib/libproc.dylib")
        self.lib.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        self.samples = []
        self.errors = 0
        self.done = threading.Event()
        self.thread = threading.Thread(target=self.loop, daemon=True)

    def sample(self):
        result = {"monotonic_s": time.monotonic()}
        try:
            result.update(vm_bytes())
        except (OSError, ValueError, AttributeError, subprocess.SubprocessError):
            self.errors += 1
        usage = UsageV0()
        if self.lib.proc_pid_rusage(self.pid, 0, ctypes.byref(usage)) == 0:
            result["process_physical_footprint_bytes"] = usage.footprint
            result["process_resident_bytes"] = usage.resident
        try:
            state = fetch(self.base + "/api/status", self.headers)
            for key in ("active_requests", "waiting_requests", "total_requests"):
                result[key] = state[key]
            result["pool_model_memory_bytes"] = state["model_memory_used"]
            result["guard_ceiling_bytes"] = state["model_memory_max"]
        except (OSError, ValueError, KeyError):
            self.errors += 1
        self.samples.append(result)

    def loop(self):
        while not self.done.wait(0.75):
            self.sample()

    def __enter__(self):
        self.sample()
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.done.set()
        self.thread.join()
        self.sample()

    def report(self):
        first, last = self.samples[0], self.samples[-1]
        keys = [key for key in {k for sample in self.samples for k in sample} if key.endswith("_bytes")]
        memory = {key: {"start": first.get(key), "sampled_peak": max(s[key] for s in self.samples if key in s),
                        "end": last.get(key)} for key in sorted(keys)}
        active = max((s["active_requests"] for s in self.samples if "active_requests" in s), default=None)
        waiting = max((s["waiting_requests"] for s in self.samples if "waiting_requests" in s), default=None)
        delta = last["total_requests"] - first["total_requests"] if "total_requests" in first and "total_requests" in last else None
        intervals = [b["monotonic_s"] - a["monotonic_s"] for a, b in zip(self.samples, self.samples[1:])]
        overlap = ((active is not None and active > 1) or (delta is not None and delta > 1)
                   or first.get("active_requests", 0) > 0)
        return {"memory": memory, "sample_count": len(self.samples), "sample_errors": self.errors,
                "max_sample_interval_s": round(max(intervals), 3), "max_active_requests": active,
                "max_waiting_requests": waiting, "completed_request_count_delta": delta,
                "overlap_observed": overlap if active is not None or delta is not None else None}
