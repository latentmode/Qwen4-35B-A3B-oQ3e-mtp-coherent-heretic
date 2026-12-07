"""Compute a paired HumanEval summary after scoring both models."""
import argparse
import json
import math
from pathlib import Path

def compare(ctrl, candidate):
    if any(ctrl[k] != candidate[k] for k in ["suite", "thinking", "temperature", "max_tokens", "dataset_sha256"]):
        raise ValueError("dataset digest differs")
    rows = list(zip(ctrl["tasks"], candidate["tasks"], strict=True))
    wins, losses = [], []
    for left, right in rows:
        if left["task_id"] != right["task_id"]:
            raise ValueError("task order mismatch")
        if left["passed"] and not right["passed"]:
            losses.append(left["task_id"])
        elif right["passed"] and not left["passed"]:
            wins.append(left["task_id"])
    n = len(rows)
    discordance = len(wins) + len(losses)
    smaller = min(len(wins), len(losses))
    p = min(1., 2 * sum(math.comb(discordance, i) for i in range(smaller+1)) / 2**discordance)
    return {"dataset_sha256": ctrl["dataset_sha256"], "suite":ctrl["suite"], "thinking":ctrl["thinking"], "temperature":ctrl["temperature"], "max_tokens":ctrl["max_tokens"],
            "total": n, "coherent_pass": ctrl["passed"], "candidate_pass": candidate["passed"],
            "coherent_truncated": ctrl["truncated"], "candidate_truncated": candidate["truncated"],
            "delta_percentage_points": 100 * (len(wins) - len(losses)) / n,
            "coherent_only_passed": losses, "candidate_only_passed": wins, "paired_McNemar_exact_p": p}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline", type=Path)
    ap.add_argument("candidate", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    result = compare(json.loads(args.baseline.read_text()),json.loads(args.candidate.read_text()))
    args.out.write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result,indent=2))
