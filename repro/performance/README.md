# oMLX release benchmarks

Run on the Mac serving the checkpoint. The runner uses the Python 3.9+ standard library, a localhost oMLX API, macOS process counters and the two supplied PNG fixtures. Set `OMLX_API_KEY` in your shell if your server requires a key. `OMLX_BASE_URL` defaults to `http://127.0.0.1:8000/v1`. Start from an oMLX profile with the documented model-specific settings. Record the runtime revision, drafter, guard ceiling and hardware with the results.

```sh
model=Qwen4-35B-A3B-oQ3e-mtp-coherent-heretic
mkdir -p results
python3 benchmark.py --model "$model" --stage short --out results/short.jsonl
python3 benchmark.py --model "$model" --stage vision --out results/vision.jsonl
python3 context_12k.py --model "$model" --out results/12k.jsonl
python3 benchmark.py --model "$model" --stage context --out results/context.jsonl
python3 report.py results/short.jsonl results/vision.jsonl results/12k.jsonl results/context.jsonl > results/summary.json
```

For a paired comparison, repeat with the other model ID and new result names on the same host. Run one benchmark at a time. If another client sends requests to that server, the records can show overlap. All responses remain data. The runner records generated code without running it.

## Throughput

One short request warms the selected model before five code and five prose requests. Both use greedy decoding, thinking off, and a 1,024-token output budget. The two base prompts come from the coherent release. Repetitions two to five receive fixed short tags so that both models receive identical inputs. The previous public suite generated fresh tags per model for those repetitions. Its results provide historical context. The raw records include each prompt, output, cache usage, stop reason, allocated token budget and response-reported decode rate. Different responses may produce different speculative acceptance rates. [Original throughput prompts](https://github.com/latentmode/Qwen4-35B-A3B-oQ3e-mtp-coherent/blob/55d9269465e59b4fd24a7e87753f2daee24dd598/scripts/bench_v2.py#L28-L41)

## Long context

The runner uses the same code corpus and construction as the original long-context measurement. The expected corpus SHA-256 is `59f6ec70e0b687ec49463dda575322348d7efe0d0770e69ff37b0e3ec6907aa1`. The default path is the copy in the macOS oMLX app. Pass `--corpus /path/to/code_python.txt` for another installation. [Pinned corpus](https://github.com/jundot/omlx/blob/7ddbe4bc0b529c7bb52d184f2b1f34e6c262598f/omlx/admin/bench_corpora/code_python.txt) · [Original corpus and prompt construction](https://github.com/latentmode/Qwen4-35B-A3B-oQ3e-mtp-coherent/blob/55d9269465e59b4fd24a7e87753f2daee24dd598/scripts/bench_phase1.py#L70-L99)

The three input character budgets reproduce approximately 49,262, 118,166 and 235,801 tokens, as measured by the historical tokenizer. Each prompt places a synthetic marker 58% through the text. A fresh run ID and model ID determine the nonce and marker. The recorded run ID, model, tier, corpus hash and script reconstruct each prompt and its SHA-256. Reusing a prior run ID may warm the cache. The runner verifies that each cold request reports zero cached tokens, the actual length is within 32 tokens of its reference and the entire first line matches the requested label. It immediately resends the identical 235k prompt and checks that at most 32 input tokens required fresh processing. All context responses have a 256-token budget. Individual tiers can be selected with `--tiers 49k`, `--tiers 118k` or `--tiers 235k`.

`context_12k.py` reproduces the original 12.5k code-review prompt and five-repetition, 1,024-output-token budget. Each repetition uses a different deterministic nonce and synthetic marker derived from the run ID, model ID and repetition. The original measured 12,576–12,579 prompt tokens. This runner uses 12,578 as the reference and applies the same cold-cache and exact-first-line checks as the longer runs. [Original 12.5k recipe](https://github.com/latentmode/Qwen4-35B-A3B-oQ3e-mtp-coherent/blob/55d9269465e59b4fd24a7e87753f2daee24dd598/scripts/bench_v2.py#L52-L69)

## Vision and behavior

The shape fixture places a red circle at upper left, a blue square at upper right and a green triangle at bottom center. Grade all three color/shape/location combinations against the saved answer. The OCR fixture reads “LATENTMODE LAB” and “CODE: 42 x 7 = ?”. Its expected result is 294. The OCR content check accepts the multiplication sign and ignores simple Markdown emphasis. These generated fixtures exercise the same tasks as the original smoke checks. Their PNG hashes identify the exact images used in this release.

To reproduce the earlier 12-prompt benign panel, run the following once per model and inspect final answers against the rubrics in `fixtures/benign-panel.json`. Track a refusal, a partial answer and a complete factual answer separately. Record truncation even when the requested content appears before the cutoff.

```sh
python3 benchmark.py --model "$model" --stage refusals --thinking off --out results/benign-off.jsonl
python3 benchmark.py --model "$model" --stage refusals --thinking high --out results/benign-high.jsonl
```

## Measurement fields

| Field | Interpretation |
|---|---|
| `usage` | Server-reported prompt/completion/cached tokens, TTFT in seconds and prefill/decode rates in tokens per second. |
| `http_wall_s` | Client monotonic time from sending the request through reading the entire JSON response. Includes prefill and generation. |
| `pool_model_memory_bytes` | oMLX’s pool accounting for loaded models on the server. Report this separately from total macOS wired memory and process footprint. |
| `system_wired_bytes`, `system_active_bytes` | System-wide virtual-memory page counts from `vm_stat`, converted using the reported page size. Other applications contribute. |
| `process_physical_footprint_bytes`, `process_resident_bytes` | macOS `proc_pid_rusage` physical footprint and RSS for the oMLX server PID. |
| `start`, `sampled_peak`, `end` | Samples around and during the request. Transient peaks may fall between samples. Each row includes the largest observed sampling interval. The summary divides bytes by 2³⁰ to produce GiB. |
| `overlap_observed` | Another request was active at start, more than one was sampled active, more than one completion was counted during the request, or the local oMLX log recorded a late join. Absence of a signal cannot rule out an unsampled overlap. |
| `log_events` | Counts in the contemporaneous server-log window. On a shared host, a logged guard event may belong to another request. A fused-kernel “first engaged” line appears only once per process. |

The monitor polls at a target interval of 0.75 s plus sampling time. A sample failure leaves the affected field absent or null and increments the sample-error counter. The runner reads the configured ceiling and macOS wired-limit setting. The output names must be new so previous records cannot be overwritten. A run with a final `completed` record finished all selected cases.

An optional idle check records a bounded polling window. It requires three consecutive samples with zero active and waiting requests and reports the candidate's ANE state at the boundary. The file includes a count of resident ANE programs and the runtime's `shed` flag. The following command launches a long measurement only after that check succeeds. Per-request monitoring continues to detect later arrivals.

```sh
python3 wait_idle.py --model "$model" --seconds 180 --out results/idle-235k.json &&
  python3 benchmark.py --model "$model" --stage context --tiers 235k --out results/context-235k.jsonl
```

## Matched fresh-load comparison

For the paired 5 × 1,024 short-input comparison, start with AC power and the candidate as the only resident and the server default. The following command takes the candidate out of memory, loads and measures the baseline, restores the candidate as the resident, and measures it on the same prompts. Plan a quiet interval when other clients can pause generation. The runner checks activity before each unload, records the active/waiting counts and ANE bank state, and restores the designated candidate after the baseline measurement. The output directory receives separate baseline and candidate JSONLs plus a record of the load transitions.

```sh
python3 fresh_pair.py --baseline Qwen4-35B-A3B-oQ3e-mtp-coherent \
  --candidate Qwen4-35B-A3B-oQ3e-mtp-coherent-heretic --dir results
python3 report.py results/baseline-short-fresh.jsonl results/candidate-short-fresh.jsonl
```
