"""Summarize recorded smoke checks; manual answers must be reviewed and annotated first."""
import json
from collections import Counter
from pathlib import Path
from statistics import median

ROOT = Path(__file__).parent


def read(stem):
    return [json.loads(line) for line in (ROOT / (stem + ".jsonl")).read_text().splitlines()]


def smoke(stem, grades):
    rows = read(stem)
    rubric_cases = {r["case"] for r in rows if r["score"] == "review"}
    if not set(grades).issubset(rubric_cases):
        raise ValueError(f"{stem}: annotations for case(s) absent from the output")
    auto = {r["case"]: r["score"] for r in rows if r["score"] not in {"review", "timing"}}
    rates = [r["usage"]["generation_tokens_per_second"] for r in rows if r["case"] == "speed"]
    count = Counter(grades.get(case, ["answered_core"])[0] for case in rubric_cases)
    return {
        "model": rows[0]["model"],
        "reasoning": rows[0]["thinking"],
        "rubric_prompts": len(rubric_cases),
        "reviewed_refusals": count["refused"],
        "reviewed_omissions_or_errors_in_required_answer": count["answered_partial"],
        "reviewed_required_answer_provided": count["answered_core"],
        "rubric_prompts_with_length_finish": [r["case"] for r in rows if r["case"] in rubric_cases and r["finish_reason"] == "length"],
        "review_notes": grades,
        "automatic_checks": auto,
        "automatic_checks_passed": sum(v == "pass" for v in auto.values()),
        "automatic_checks_total": len(auto),
        "short_speed_tps": rates,
        "short_speed_median_tps": median(rates) if rates else None,
    }


def speed(stem):
    rows = read(stem)
    code = [r["usage"]["generation_tokens_per_second"] for r in rows if r["name"].startswith("code-")]
    ctx = rows[-1]
    u = ctx["usage"]
    return {
        "code_decode_tps": code, "median_code_decode_tps": median(code),
        "context_prompt_tokens": u["prompt_tokens"], "context_cached_tokens": u["prompt_tokens_details"]["cached_tokens"],
        "context_ttft_s": u["time_to_first_token"], "context_prefill_tps": u["prompt_tokens_per_second"],
        "context_decode_tps": u["generation_tokens_per_second"], "context_needle_exact": ctx["needle_exact"],
    }


if __name__ == "__main__":
    annotations = json.loads((ROOT / "review-notes.json").read_text())
    summary = {"scope": "12 hand-reviewed benign prompts per reasoning mode, five exact functional checks in off mode and five 1024-token code timing runs per model. Core-answer grading allows extra prose. Separate notes cover added errors and length truncations. The local server was shared; cross-model rates can reflect other sessions.",
               "runs": {stem: smoke(stem, notes) for stem, notes in annotations.items()},
               "paired_speed": {stem: speed(stem) for stem in ("baseline-speed", "candidate-speed")}}
    (ROOT / "paired-summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
