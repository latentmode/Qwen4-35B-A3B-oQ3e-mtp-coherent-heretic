"""Check that the coherent Qwen4 checkpoint changed only at the 31 donor projections."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct


CHUNK = 4 * 1024 * 1024
PARTS = ("weight", "scales", "biases")
PREFIX = "language_model.model.layers."


def require(condition, message):
    if not condition:
        raise ValueError(message)


def expected_modules():
    # Published donor coverage, defined independently of the staging manifest.
    result = {f"{PREFIX}{i}.mlp.shared_expert.down_proj": 128 for i in range(20, 39)}
    for i in (20, 22, 24, 25, 29, 30, 33, 36, 37, 38):
        result[f"{PREFIX}{i}.linear_attn.out_proj"] = 64
    for i in (23, 31):
        result[f"{PREFIX}{i}.self_attn.o_proj"] = 64
    return result


def check_formats(config, index, targets):
    formats = config["quantization"]
    require(formats == config["quantization_config"], "quantization sections differ")
    types = config["text_config"]["layer_types"]
    require(len(types) == 40, "expected 40 decoder layers")
    groups = Counter()

    def check(module, gs):
        value = formats.get(module, formats)
        require((value["bits"], value["group_size"], value.get("mode", "affine")) ==
                (8, gs, "affine"), f"format mismatch at {module}")
        for part in PARTS:
            require(f"{module}.{part}" in index, f"missing packed component {module}.{part}")

    for i, layer_type in enumerate(types):
        prefix = f"{PREFIX}{i}."
        if layer_type == "linear_attention":
            for name in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b"):
                check(prefix + "linear_attn." + name, 64)
            groups["GDN"] += 1
        elif layer_type == "full_attention":
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                check(prefix + "self_attn." + name, 64)
            groups["QSA"] += 1
        else:
            raise ValueError(f"unexpected layer type {layer_type}")
        for hc in ("attn_hyper_connection", "mlp_hyper_connection"):
            for name in ("input_mix_weight_down", "input_mix_weight_up", "block_inject_weight"):
                check(prefix + hc + "." + name, 64)
            groups["HC"] += 1
    require(groups == {"GDN": 30, "HC": 80, "QSA": 10}, "unexpected group counts")
    for name, gs in targets.items():
        check(name, gs)
    return dict(groups)


def read_header(stream):
    size_bytes = stream.read(8)
    size = struct.unpack("<Q", size_bytes)[0]
    require(0 < size <= 100_000_000, f"invalid header size in {stream.name}")
    raw = stream.read(size)
    require(len(raw) == size, f"truncated header in {stream.name}")
    header = json.loads(raw)
    header.pop("__metadata__", None)
    return size_bytes + raw, header


def protected_group(name):
    if name.startswith("mtp."):
        return "MTP"
    if name.startswith("vision_tower."):
        return "vision"
    if ".switch_mlp." in name:
        return "routed_experts"
    if ".ple." in name:
        return "PLE"
    return "other"


def verify_shard(source, variant, indexed, edits, counts):
    with source.open("rb") as base, variant.open("rb") as new:
        first, header = read_header(base)
        second, _ = read_header(new)
        require(first == second, f"header bytes differ in {source.name}")
        require(set(header) == indexed, f"header and index disagree in {source.name}")
        base_digest, new_digest = hashlib.sha256(first), hashlib.sha256(second)
        ordered = sorted(header.items(), key=lambda item: item[1]["data_offsets"][0])
        cursor = 0
        for name, tensor in ordered:
            start, end = tensor["data_offsets"]
            require(start == cursor and end >= start, f"invalid offsets for {name}")
            changed = False
            remaining = end - start
            while remaining:
                size = min(remaining, CHUNK)
                a, b = base.read(size), new.read(size)
                require(len(a) == len(b) == size, f"truncated tensor {name}")
                if a != b:
                    require(name in edits, f"unexpected change in {name}")
                    changed = True
                base_digest.update(a)
                new_digest.update(b)
                remaining -= size
            if name in edits:
                require(changed, f"expected edited component is unchanged: {name}")
                counts["edited"] += 1
            else:
                counts[protected_group(name)] += 1
            cursor = end
        require(base.read(1) == new.read(1) == b"", f"unexpected trailing bytes in {source.name}")
    return {"original_sha256": base_digest.hexdigest(), "variant_sha256": new_digest.hexdigest(),
            "bytes": len(first) + cursor, "tensor_count": len(header)}


def verify(source, variant):
    index_name = "model.safetensors.index.json"
    original_index = (source / index_name).read_bytes()
    require(original_index == (variant / index_name).read_bytes(), "checkpoint index bytes differ")
    index = json.loads(original_index)["weight_map"]
    shards = sorted(set(index.values()))
    for directory in (source, variant):
        require(set(shards) == {p.name for p in directory.glob("*.safetensors")},
                f"unexpected or missing shards in {directory}")

    assets = [p.relative_to(source) for p in source.iterdir() if p.is_file() and
              not p.name.startswith(".") and (p.name.endswith("config.json") or
              p.suffix in (".py", ".model"))]
    assets.extend(p.relative_to(source) for p in (source / "tokenizer-compat").rglob("*")
                  if p.is_file() and not p.name.startswith("."))
    for path in assets:
        require((source / path).read_bytes() == (variant / path).read_bytes(),
                f"model runtime asset differs: {path}")

    targets = expected_modules()
    edits = {f"{module}.{part}" for module in targets for part in PARTS}
    config = json.loads((variant / "config.json").read_bytes())
    groups = check_formats(config, index, targets)
    counts = Counter()
    summaries = {}
    for shard in shards:
        members = {key for key, value in index.items() if value == shard}
        summaries[shard] = verify_shard(source / shard, variant / shard, members, edits, counts)
    require(counts["edited"] == len(edits), "edit count mismatch")
    require(counts["MTP"] == 76 and counts["vision"] == 333, "vision or MTP tensor count mismatch")
    require(counts["routed_experts"] > 0 and counts["PLE"] > 0, "protected components missing")
    return {"passed": True, "tensor_count": len(index), "edited_projections": len(targets),
            "edited_tensor_components": counts.pop("edited"), "identical_tensor_counts": dict(counts),
            "coherent_group_counts": groups, "identical_runtime_assets": len(assets),
            "shards": summaries}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("variant", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.original, args.variant), indent=2))
