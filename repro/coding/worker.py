"""One private stdlib-only Python interpreter per completion, restricted by macOS Seatbelt."""
import ctypes
import errno
import json
import os
import random
import resource
import socket
import subprocess
import sys
import sysconfig
from pathlib import Path


def isolate():
    lib = ctypes.CDLL("/usr/lib/libsandbox.1.dylib")
    lib.sandbox_init.argtypes = (ctypes.c_char_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_char_p))
    stdlib = Path(sysconfig.get_path("stdlib")).resolve()
    policy = f'(version 1)(deny default)(allow file-read* file-map-executable (subpath {json.dumps(str(stdlib))}))'
    error = ctypes.c_char_p()
    if lib.sandbox_init(policy.encode(), 0, ctypes.byref(error)):
        raise RuntimeError(f"Sandbox profile rejected: {error.value!r}")


def check_isolation():
    checks = [
        lambda: open("/etc/hosts"),
        lambda: os.open("/tmp/qwen-review-no-write-probe", os.O_WRONLY | os.O_CREAT | os.O_EXCL),
        lambda: socket.socket(socket.AF_INET, socket.SOCK_STREAM).connect(("127.0.0.1", 1)),
        lambda: subprocess.run(["/usr/bin/true"]),
        lambda: os.fork(),
    ]
    for check in checks:
        try:
            check()
        except OSError as exc:
            if exc.errno not in (errno.EPERM, errno.EACCES):
                raise RuntimeError(f"Unverified sandbox gate: {exc}")
        else:
            raise RuntimeError("Sandbox gate open")


def main():
    # Bind the stdio redirection target before applying Seatbelt. All test output is discarded.
    data = json.load(sys.stdin)
    devnull = open(os.devnull, "w")
    result_fd = os.dup(1)
    os.dup2(devnull.fileno(), 1)
    os.dup2(devnull.fileno(), 2)
    for cap, val in [(resource.RLIMIT_CPU, 3), (resource.RLIMIT_FSIZE, 0), (resource.RLIMIT_CORE, 0),
                     (resource.RLIMIT_NOFILE, 48)]:
        soft, hard = resource.getrlimit(cap)
        if hard != resource.RLIM_INFINITY:
            val = min(val, hard)
        resource.setrlimit(cap, (val, val))
    random.seed(0)
    isolate()
    if data.get("preflight"):
        check_isolation()
    ns = {"__name__": "__main__"}
    try:
        exec(compile(data["solution"], "<solution>", "exec"), ns)
        exec(compile(data["tests"], "<HumanEval>", "exec"), ns)
        if data.get("entry_point"):
            ns["check"](ns[data["entry_point"]])
    except BaseException as exc:
        result = {"passed": False, "reason": type(exc).__name__}
    else:
        result = {"passed": True}
    os.write(result_fd, json.dumps(result).encode())


if __name__ == "__main__":
    main()
