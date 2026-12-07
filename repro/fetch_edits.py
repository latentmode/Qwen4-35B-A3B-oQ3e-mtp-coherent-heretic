"""Fetch and hash-check the 31 donor BF16 tensor slices in donor_tensors.json."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import tempfile
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

REVISION = "589cbbc5b9ca330aaed92a76742048c4614c4059"
ROOT = f"https://huggingface.co/aimeri/Qwen4-35B-A3B-heretic/resolve/{REVISION}/"
MANIFEST = Path(__file__).with_name("donor_tensors.json")


def fetch(entry, out):
    name = entry["name"]
    filename = entry["file"]
    if not re.fullmatch(r"[A-Za-z0-9_.]+", name) or not re.fullmatch(r"model-\d+-of-\d+\.safetensors", filename):
        raise ValueError("Invalid tensor or shard name in donor manifest")
    dest = out / (name + ".bf16")
    expected = entry["sha256"]
    if dest.is_file() and hashlib.sha256(dest.read_bytes()).hexdigest() == expected:
        return
    start, end = entry["start"], entry["end"]
    if end - start + 1 != entry["size"] or start < 0:
        raise ValueError(f"Invalid byte range for {name}")
    url = f"{ROOT}{filename}?range={start}-{end}"
    request = Request(url, headers={"Accept-Encoding": "identity", "Range": f"bytes={start}-{end}"})
    for attempt in range(4):
        try:
            with urlopen(request, timeout=60) as response:
                span = response.headers.get("Content-Range", "")
                if response.status != 206 or not re.fullmatch(fr"bytes {start}-{end}/\d+", span):
                    raise ValueError(f"Server did not serve the requested range for {name}")
                data = response.read(entry["size"] + 1)
            if len(data) != entry["size"] or hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Incomplete or mismatched donor bytes for {name}")
            with tempfile.NamedTemporaryFile(dir=out, delete=False) as handle:
                temp = Path(handle.name)
                try:
                    handle.write(data)
                    handle.close()
                    temp.replace(dest)
                finally:
                    temp.unlink(missing_ok=True)
            return
        except (URLError, OSError, ValueError):
            if attempt == 3:
                raise
            time.sleep(1 + attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    entries = json.loads(MANIFEST.read_bytes())
    args.out.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda entry: fetch(entry, args.out), entries))
    print(f"Verified {len(entries)} BF16 donor tensors ({sum(e['size'] for e in entries):,} bytes).")


if __name__ == "__main__":
    main()
