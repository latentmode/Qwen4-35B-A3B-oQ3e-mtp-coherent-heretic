"""Encode the donor BF16 projections and patch a new copy of the coherent base."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import stat
import struct
import subprocess
import sys
import tempfile

import mlx.core as mx
import numpy as np
from omlx.oq import _weighted_affine_quantize

from verify_variant import expected_modules
from fetch_edits import MANIFEST, REVISION


def group_errors(result, target, gs):
    decoded = mx.dequantize(*result, group_size=gs, bits=8, mode="affine", dtype=mx.float32)
    return mx.sum((decoded - target).reshape(target.shape[0], -1, gs) ** 2, axis=-1)


def encode_rows(raw, gs):
    buffers = [bytearray(), bytearray(), bytearray()]
    error_sum = reference_sum = 0.0
    for start in range(0, raw.shape[0], 128):
        w = mx.array(raw[start:start + 128]).view(mx.bfloat16)
        target = w.astype(mx.float32)
        direct = mx.quantize(w, group_size=gs, bits=8, mode="affine")
        fitted = _weighted_affine_quantize(w, gs, 8, mx.ones((raw.shape[1],)))
        use_fit = group_errors(fitted, target, gs) < group_errors(direct, target, gs)
        weight, scales, biases = direct
        fit_weight, fit_scales, fit_biases = fitted
        packed_shape = (*scales.shape, gs // 4)
        packed = mx.where(use_fit[..., None], fit_weight.reshape(packed_shape),
                          weight.reshape(packed_shape)).reshape(weight.shape)
        scales = mx.where(use_fit, fit_scales, scales)
        biases = mx.where(use_fit, fit_biases, biases)
        error = group_errors((packed, scales, biases), target, gs).sum()
        reference = mx.sum(target ** 2)
        mx.eval(packed, scales, biases, error, reference)
        parts = (packed, scales.view(mx.uint16), biases.view(mx.uint16))
        for buffer, part in zip(buffers, parts):
            buffer.extend(np.asarray(part).tobytes())
        error_sum += error.item()
        reference_sum += reference.item()
    return buffers, error_sum, reference_sum


def copy_base(base, dest, index, regular_copy):
    files = {Path(shard) for shard in index.values()}
    files.update(Path(name) for name in ("LICENSE", "model.safetensors.index.json",
        "config.json", "generation_config.json", "preprocessor_config.json", "processor_config.json",
        "video_preprocessor_config.json", "tokenizer_config.json", "tiktoken.model",
        "encoding_qwen4.py", "processing_qwen4.py", "qwen4_detector.py", "tokenization_qwen4.py"))
    files.update(path.relative_to(base) for path in (base / "tokenizer-compat").rglob("*")
                 if path.is_file() and not path.name.startswith("."))
    for relative in sorted(files):
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Invalid checkpoint path: {relative}")
        src, out = base / relative, dest / relative
        out.parent.mkdir(parents=True, exist_ok=True)
        if not regular_copy and sys.platform == "darwin" and src.suffix == ".safetensors":
            subprocess.run(["cp", "-c", str(src), str(out)], check=True)
        else:
            shutil.copyfile(src, out)
        if src.samefile(out):
            raise ValueError(f"Copy aliases source: {src}")
        if src.suffix == ".safetensors":
            out.chmod(out.stat().st_mode | stat.S_IWUSR)


def build(base, donor, out, regular_copy):
    index = json.loads((base / "model.safetensors.index.json").read_bytes())["weight_map"]
    cfg = json.loads((base / "config.json").read_bytes())["quantization"]
    entries = json.loads(MANIFEST.read_bytes())
    targets = expected_modules()
    keys = [e["name"].replace("model.language_model.", "language_model.model.", 1).removesuffix(".weight")
            for e in entries]
    if len(keys) != len(targets) or set(keys) != set(targets):
        raise ValueError("The pinned donor tensor list differs from the expected 31 projections")
    copy_base(base, out, index, regular_copy)
    headers = {}
    for shard in set(index.values()):
        with (out / shard).open("rb") as stream:
            size = struct.unpack("<Q", stream.read(8))[0]
            headers[shard] = size + 8, json.loads(stream.read(size))
    mx.set_cache_limit(128 << 20)
    results = []
    error_total = power_total = 0.0
    for entry, key in zip(entries, keys):
        raw = (donor / (entry["name"] + ".bf16")).read_bytes()
        if len(raw) != entry["size"] or hashlib.sha256(raw).hexdigest() != entry["sha256"]:
            raise ValueError(f"Donor tensor verification failed for {key}")
        gs = targets[key]
        spec = cfg[key]
        if (spec["bits"], spec["group_size"], spec["mode"]) != (8, gs, "affine"):
            raise ValueError(f"Unexpected quantization format for {key}")
        rows, columns = entry["shape"]
        payloads, error, power = encode_rows(np.frombuffer(raw, dtype="<u2").reshape(rows, columns), gs)
        error_total += error
        power_total += power
        digests = {}
        for suffix, payload, dtype, width in zip(("weight", "scales", "biases"), payloads,
                ("U32", "BF16", "BF16"), (columns // 4, columns // gs, columns // gs)):
            tensor = f"{key}.{suffix}"
            shard = index[tensor]
            data_start, header = headers[shard]
            meta = header[tensor]
            start, end = meta["data_offsets"]
            if meta["dtype"] != dtype or meta["shape"] != [rows, width] or end - start != len(payload):
                raise ValueError(f"Wrong output layout for {tensor}")
            with (out / shard).open("r+b") as stream:
                stream.seek(data_start + start)
                stream.write(payload)
            digests[suffix] = hashlib.sha256(payload).hexdigest()
        results.append(dict(name=key, source_key=entry["name"], source_sha256=entry["sha256"],
                            group_size=gs, relative_rmse=(error / power)**0.5, packed_sha256=digests))
        print(f"{len(results)}/{len(entries)} {key}", flush=True)
    record = {"base": base.name, "donor": "aimeri/Qwen4-35B-A3B-heretic", "donor_revision": REVISION,
              "quantization": "8-bit affine. Per group use the lower reconstructed L2 error of native MLX affine and uniform-weight oMLX least-squares fit. Shape, packing, and group size from the coherent baseline.",
              "total_relative_rmse": (error_total / power_total)**0.5, "edits": results}
    (out / "edit_manifest.json").write_text(json.dumps(record, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--donor-dir", type=Path, required=True)
    parser.add_argument("--out", "--stage", dest="out", type=Path, required=True)
    parser.add_argument("--copy", action="store_true", help="Use ordinary copies on macOS, e.g. across volumes")
    args = parser.parse_args()
    dest = args.out.resolve()
    base = args.base.resolve()
    if dest.exists() or dest.is_relative_to(base):
        parser.error("Choose a new output directory outside the base checkpoint")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".coherent-build-") as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        build(base, args.donor_dir, stage, args.copy)
        if dest.exists():
            raise FileExistsError(dest)
        stage.rename(dest)
    print(f"Wrote {dest}")


if __name__ == "__main__":
    main()
