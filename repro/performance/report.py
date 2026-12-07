"""Summarize JSONL runs from benchmark.py as one compact JSON document."""
import argparse
import json
from pathlib import Path
from statistics import median


def decode_stats(rows):
    rates = [r["usage"]["generation_tokens_per_second"] for r in rows]
    quiet = [r["usage"]["generation_tokens_per_second"] for r in rows if r["monitor"]["overlap_observed"] is False]
    return {
        "runs": len(rows), "output_tokens": [r["usage"]["completion_tokens"] for r in rows],
        "decode_tps": rates, "median_tps": median(rates), "min_tps": min(rates), "max_tps": max(rates),
        "overlap_observed_count": sum(r["monitor"]["overlap_observed"] is True for r in rows),
        "no_overlap_observed_count": len(quiet), "no_overlap_observed_median_tps": median(quiet) if quiet else None,
    }


def memory(row):
    return {k.removesuffix("_bytes") + "_GiB": {kind: round(value / 2**30, 3) if value is not None else None
                                                for kind, value in readings.items()}
            for k, readings in row["monitor"]["memory"].items()}


def summarize(path):
    entries = [json.loads(line) for line in path.read_text().splitlines()]
    header = entries[0]
    records = [r for r in entries if "usage" in r]
    summary = dict(file=path.name, model=header["model"], stage=header["stage"], count=len(records),
                   complete=entries[-1].get("type") == "completed", start_power=header.get("power"),
                   end_power=entries[-1].get("power") if entries[-1].get("type") == "completed" else None)
    if header["stage"] == "short":
        for name in ("code", "prose"):
            group = [r for r in records if r["case"] == name]
            if group:
                summary[name] = decode_stats(group)
                summary[name]["observed_peak_memory_GiB"] = {
                    k: max(memory(r)[k]["sampled_peak"] for r in group)
                    for k in memory(group[0]) if all(k in memory(r) for r in group)}
        warm = next((r for r in records if r["case"] == "warmup"), None)
        if warm:
            summary["after_warmup_memory_GiB"] = {k: v["end"] for k, v in memory(warm).items()}
    elif header["stage"] == "context":
        summary["contexts"] = []
        for r in records:
            u = r["usage"]
            log = r["log_events"]
            summary["contexts"].append({
                "case": r["case"], "prompt_tokens": u["prompt_tokens"], "output_tokens": u["completion_tokens"],
                "cached_tokens": u["prompt_tokens_details"].get("cached_tokens"), "ttft_s": u.get("time_to_first_token"),
                "prefill_tps": u.get("prompt_tokens_per_second"), "decode_tps": u.get("generation_tokens_per_second"),
                "first_line": r["first_line"], "needle_first_line_exact": r["needle_first_line_exact"],
                "cache_test_passed": r["cache_test_passed"], "tier_size_within_32_tokens": r["tier_size_within_32_tokens"],
                "http_wall_s": r["http_wall_s"], "overlap_observed": r["monitor"]["overlap_observed"],
                "ane_bank_releases": log["ane_bank_releases"] if log else None, "memory": memory(r),
            })
        if records and all(r.get("tier") == "12k" for r in records):
            summary["twelve_k"] = {
                "median_prefill_tps": median(r["usage"]["prompt_tokens_per_second"] for r in records),
                "median_decode_tps": median(r["usage"]["generation_tokens_per_second"] for r in records),
                "exact_first_lines": sum(r["needle_first_line_exact"] for r in records),
                "zero_prompt_cache_hits": sum(r["cache_test_passed"] for r in records),
                "overlap_observed_count": sum(r["monitor"]["overlap_observed"] is True for r in records),
                "repetitions": len(records),
            }
    elif header["stage"] == "vision":
        summary["images"] = [{k: r.get(k) for k in ("case", "image_sha256", "answer", "finish_reason", "ocr_text_and_math_present")}
                             for r in records]
    else:
        summary["answers"] = [{k: r[k] for k in ("case", "rubric", "answer", "finish_reason")} for r in records]
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps([summarize(path) for path in args.files], ensure_ascii=False, indent=2))
