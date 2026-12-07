# Qwen4 coherent-heretic performance on M4 Pro

On one 20-core-GPU M4 Pro with 48 GB unified memory, the fresh-load code medians were **97.83 tok/s** for coherent-heretic and **97.80 tok/s** for the original coherent model. Prose medians were **67.40** and **68.80 tok/s**. oMLX accounted for **18.81 GiB** of loaded-model memory after warmup for each. The server used macOS 27.0, oMLX commit `7ddbe4b`, the same 4-bit group-64 DFlash2 drafter with block 4 and adaptive verification, SSD PLE offload, and ANE prefill. The two stored model profiles differed only in their default-selection field. [Profile comparison](profile-comparison.json)

## Matched fresh loads on AC power

The server loaded each model separately, original first. Each arm used five fixed code prompts and five fixed prose prompts, with identical prompt hashes across arms. All 20 requests reported 0 cached input tokens, generated 1,024 tokens and showed no observed concurrency. Both model loads reported 40 MLP and 30 GDN ANE layers. Each benchmark uses one workload with five tagged variants. [Load events](fresh-pair-events.jsonl) · [Original requests and outputs](baseline-short-fresh.jsonl) · [Candidate requests and outputs](candidate-short-fresh.jsonl)

| Measurement | Original coherent | Coherent-heretic |
|---|---:|---:|
| Code decode, median (range), tok/s | 97.80 (94.39–98.68) | 97.83 (95.48–102.13) |
| Prose decode, median (range), tok/s | 68.80 (67.02–72.72) | 67.40 (66.38–70.24) |
| Code output tokens per speculative cycle, median | 3.021 | 3.030 |
| Prose output tokens per speculative cycle, median | 1.875 | 1.838 |
| oMLX model-pool memory after warmup, GiB | 18.81 | 18.81 |
| Whole-server physical footprint after warmup, GiB | 19.55 | 19.58 |
| Largest sampled whole-server physical footprint during code/prose, GiB | 19.85 | 20.00 |

The cycle comparison uses ten complete 1,024-token terminal log records from each arm. The procedure checks for overlap, missing records, duplicate terminal records and parked batches. [Original cycle records](baseline-short-fresh.cycles.json) · [Candidate cycle records](candidate-short-fresh.cycles.json)

An earlier AC run on the already-resident candidate recorded **71.62 code / 57.61 prose tok/s** with no observed overlap. It reused short prompt prefixes. The initial battery-powered run overlapped other requests throughout and recorded **24.16 / 28.78 tok/s**. These observations show how the measured rates varied with server history and traffic. The fresh pair above used matched conditions. [Earlier AC run](candidate-short-quiet-window.jsonl) · [Initial shared-server run](candidate-short.jsonl)

## Candidate long-context results on AC power

All cold requests below reported zero cached input tokens. All eight cold requests and the identical 235.8k replay returned the exact expected first line. All five 12.5k outputs reached 1,024 tokens. Each longer request generated 256. The monitor detected no overlapping requests in these measurements. [12.5k runs](candidate-12k-ac.jsonl) · [49k run](candidate-context-49k-ac.jsonl) · [118k run](candidate-context-118k-ac.jsonl) · [235.8k and replay](candidate-context-235k-ac.jsonl)

| Prompt and cache state | TTFT, s | Prefill, tok/s | Decode, tok/s | Sampled peak system wired, GiB | End system wired, GiB |
|---|---:|---:|---:|---:|---:|
| 12,577–12,580, cold, 5 runs | 21.91 median | 574.08 median | 51.07 median | 27.57 maximum | 23.82 median |
| 49,264, cold | 75.40 | 653.40 | 56.79 | 26.99 | 25.88 |
| 118,166, cold | 196.01 | 602.86 | 53.94 | 29.72 | 28.56 |
| 235,803, cold | 402.64 | 585.65 | 48.23 | 36.77 | 33.23 |
| 235,803, replay, 235,798 cached | 1.41 | — | 52.32 | 33.48 | 27.59 |

The 235.8k cold run began with both ANE programs resident. oMLX requested headroom once and released the ANE prefill banks. The sampled **whole-process physical footprint** peaked at **32.47 GiB** during that request. The **36.77 GiB system-wide wired peak** includes memory from the entire Mac. The oMLX ceiling was 36.00 GiB and the macOS wired-limit setting was its default value of zero. These samples were taken at intervals of up to 1.01 seconds on that request. Larger transient peaks are possible. [Idle and ANE state before 235k](candidate-context-235k-ac-boundary.json)

The first 12.5k series also retrieved five of five markers, with median prefill/decode of 302.49/28.26 tok/s. Power changed from battery to AC during that series, and every request overlapped other traffic. A first 49k run with overlap recorded 481.69/45.89 tok/s and retrieved its marker. [First 12.5k series](candidate-12k.jsonl) · [Power transition](candidate-power-transition.json) · [First 49k run](candidate-context-49k.jsonl)

## Vision smoke checks

The model transcribed both text lines, including `CODE: 42 x 7 = ?`, and answered **294**. For the second fixture, it identified all three color/shape pairs and positioned them left, right and bottom center. Its answer omitted the upper position of the red circle and blue square. Two synthetic images support a smoke check only. [Saved answers](candidate-vision.jsonl) · [Shape fixture](../../repro/performance/fixtures/shapes.png) · [OCR fixture](../../repro/performance/fixtures/ocr.png)

The raw records include prompts or reconstruction data, prompt and response hashes, response IDs, output text, cache counts, stop reasons, server-reported rates and memory samples. [Measurement methods](../../repro/performance/README.md) · [Machine-readable summary](summary.json)
