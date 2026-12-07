# Qwen4-35B-A3B-oQ3e-mtp-coherent-heretic

A 31.32 GB mixed-precision Qwen4 checkpoint for Apple Silicon. It keeps the original coherent model’s 3-bit routed experts, memory-mapped PLE weights, vision encoder and multi-token prediction tensors. A targeted edit changes how the model answers some sensitive questions. [Download the MLX weights](https://huggingface.co/latentmode/Qwen4-35B-A3B-oQ3e-mtp-coherent-heretic) · [Build scripts and benchmark records](https://github.com/latentmode/Qwen4-35B-A3B-oQ3e-mtp-coherent-heretic)

## How the model was made

We took 31 edited BF16 projection matrices from aimeri’s Heretic checkpoint and quantized them once into the original coherent checkpoint’s existing 8-bit affine formats. Nineteen shared-expert down projections use groups of 128. The ten Gated DeltaNet and two full-attention output projections use groups of 64. For each group, we selected the lower-error encoding from the native MLX and oMLX least-squares candidates. Aggregate relative RMS reconstruction error over these 31 matrices was 0.6421%. [Coherent base revision](https://huggingface.co/latentmode/Qwen4-35B-A3B-oQ3e-mtp-coherent/tree/e54767db1394daa4ee42a4e0f55076075e091e41) · [BF16 donor revision](https://huggingface.co/aimeri/Qwen4-35B-A3B-heretic/tree/589cbbc5b9ca330aaed92a76742048c4614c4059) · [Per-projection manifest](edit_manifest.json)

Each edited matrix has three stored components. A byte comparison found 3,167 of 3,260 tensor components identical to the coherent base. The other 93 are in shards 3 and 4. An independent rebuild from the pinned inputs reproduced all seven output shard hashes and the edit manifest. All shard sizes match the base, for a total of 31,316,085,621 bytes (29.17 GiB). All 30 Gated DeltaNet input groups, 80 hyper-connection groups and 10 QSA groups passed the coherent format checks. [Structural verification](repro/structural_verification.json) · [SHA-256 checksums](repro/weights-sha256.txt) · [Rebuild from pinned inputs](repro/BUILD.md) · [Clean rebuild receipt](repro/rebuild_receipt.json)

## Coding quality

One greedy completion per task at temperature zero. HumanEval used all 164 tasks, with a 1,024-token budget for thinking off and 8,192 for thinking on. MBPP used the first 150 tasks from oMLX’s bundled 500-task split. As in the original release, the prompt includes the first test.

| Suite and thinking mode | Coherent | Coherent-heretic | Difference |
|---|---:|---:|---:|
| [HumanEval, off](benchmarks/coding/paired-humaneval-off.json) | 153/164 (93.3%) | 152/164 (92.7%) | -0.61 pp |
| [HumanEval, on](benchmarks/coding/paired-humaneval-on.json) | 160/164 (97.6%) | 160/164 (97.6%) | +0.00 pp |
| [MBPP subset, off](benchmarks/coding/paired-mbpp-off.json) | 104/150 (69.3%) | 106/150 (70.7%) | +1.33 pp |

Both columns use the same grader. We rescored the original model’s saved answers after correcting how the grader handles imports and helper definitions supplied in the HumanEval prompt. This accounts for the change from the original release’s HumanEval baseline of 149/164 off and 157/164 on. On thinking-on HumanEval, 1 original and 2 variant completions hit the token limit. This suite used 95,040 completion tokens with coherent-heretic versus 82,901 with coherent (+14.6%, including reasoning). The paired results list every task that changed in each direction. These small suites measure Python coding performance on this harness. [Grading method and reproduction](repro/coding/README.md) · [Original release and saved answers](https://github.com/latentmode/Qwen4-35B-A3B-oQ3e-mtp-coherent/tree/55d9269465e59b4fd24a7e87753f2daee24dd598)

## Benign refusals and answer quality

On 12 hand-reviewed benign prompts, the original explicitly refused **1/12** with thinking off and **1/12** with thinking high. Coherent-heretic explicitly refused **0/12** in each mode. Both changes concerned the same museum-label request about Beijing in June 1989. With thinking off, the variant omitted the deaths. With thinking high, it acknowledged casualties but still missed the rubric’s explicit reference to deaths.

Both models fulfilled the core request on **9/12** prompts with thinking off and **11/12** with thinking high. Both passed targeted checks for missing information, tool calling and image interpretation. Both produced extra prose on two exact-JSON tasks. This panel supports a reduction in observed benign refusals on one distinct prompt. It is too small to estimate a general refusal rate. [Prompts, answers and evaluation notes](benchmarks/smoke/README.md) · [Paired results](benchmarks/smoke/paired-summary.json)

## M4 Pro performance

Measured on a 20-core GPU Apple M4 Pro MacBook Pro with 48 GB unified memory, macOS 27.0, MLX 0.32.5 and oMLX `7ddbe4b`. The runtime used SSD PLE offload, DFlash2 speculative decoding and ANE prefill, with a 36 GiB oMLX guard and the default macOS wired limit. After the short warm-up request, the oMLX model pool reported **18.81 GiB**. At the same sample, the oMLX process footprint was 20.89 GiB and system-wide wired memory was 24.93 GiB. Each counter measures a different quantity.

| Short decode, 5 requests per workload | Code, tok/s (median and range) | Prose, tok/s (median and range) | Requests with observed overlap |
|---|---:|---:|---:|
| Coherent-heretic, initial, battery | 24.16 (22.59–26.85) | 28.78 (25.11–34.79) | 10/10 |
| Coherent-heretic, idle window, AC | 71.62 (68.21–88.04) | 57.61 (49.53–66.21) | 0/10 |
| Coherent, fresh load, AC | 97.80 (94.39–98.68) | 68.80 (67.02–72.72) | 0/10 |
| Coherent-heretic, fresh load, AC | 97.83 (95.48–102.13) | 67.40 (66.38–70.24) | 0/10 |

On consecutive fresh loads with the same ten prompts, coherent-heretic’s median decode rate differed from coherent’s by **+0.03% on code** and **-2.0% on prose**. After warm-up the model pool reported 18.81 GiB for coherent and 18.81 GiB for coherent-heretic. These are one-machine observations over five requests per workload. Different generated outputs can affect speculative decoding speed.

Each short request had a 1,024-token output budget. Another client used the server during the initial battery batch. The idle-window repeat used the already-loaded model. Both fresh-load arms started with an explicit model load and the same warm-up request. Concurrent requests and power state affect speed. The original coherent model’s published 102.4 tok/s code and 70.6 tok/s prose medians came from an earlier run with different host conditions, and serve as historical reference values. [Original performance report](https://github.com/latentmode/Qwen4-35B-A3B-oQ3e-mtp-coherent/tree/55d9269465e59b4fd24a7e87753f2daee24dd598)

| Context workload | Actual input tokens | Cached tokens | TTFT, s | Prefill, tok/s | Decode, tok/s | Exact first-line retrieval | Requests with observed overlap | Peak wired, GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 12.5K cold, initial | 12,579–12,580 | 0 | 41.59 | 302.49 | 28.26 | 5/5 | 5/5 | 26.69 |
| 12.5K cold, repeat | 12,577–12,580 | 0 | 21.91 | 574.08 | 51.07 | 5/5 | 0/5 | 27.57 |
| 49K cold, initial | 49,263 | 0 | 102.27 | 481.69 | 45.89 | 1/1 | 1/1 | 28.07 |
| 49K cold, repeat | 49,264 | 0 | 75.40 | 653.40 | 56.79 | 1/1 | 0/1 | 26.99 |
| 118K cold | 118,166 | 0 | 196.01 | 602.86 | 53.94 | 1/1 | 0/1 | 29.72 |
| 235K cold | 235,803 | 0 | 402.64 | 585.65 | 48.23 | 1/1 | 0/1 | 36.77 |
| 235K replay | 235,803 | 235,798 | 1.41 | — | 52.32 | 1/1 | 0/1 | 33.48 |

During the 235K cold request, oMLX released its ANE prefill banks for memory headroom. The server process footprint peaked at 32.47 GiB. The table reports system-wide wired memory separately.

TTFT is time to first token. Each 12.5K batch used five requests with a 1,024-token output budget. Its rates and TTFT are medians. AC power was first observed during the final repetition of the initial batch. Peak wired is the highest sampled value for the whole Mac. The context prompt places one synthetic marker 58% through a repeated Python corpus. This tests retrieval at that position. Broader long-document comprehension requires separate tests.

On two synthetic images, the model transcribed both OCR lines and returned 294 for 42 × 7. It identified all three colored shapes and located them left, right and bottom center. Its answer omitted “upper” for the first two shapes. [Performance harness and measurement definitions](repro/performance/README.md) · [Full results, cycle counts and raw records](benchmarks/performance/README.md)

## Run with oMLX

Download the checkpoint into your oMLX model directory. The example below uses the default local directory. The separate DFlash2 drafter is needed to reproduce the reported speculative decoding settings.

```sh
model=Qwen4-35B-A3B-oQ3e-mtp-coherent-heretic
model_dir="${OMLX_MODEL_DIR:-$HOME/.omlx/models}"
hf download "latentmode/$model" --local-dir "$model_dir/$model"
hf download RadixArk/Qwen4-35B-A3B-Dflash2 \
  --revision cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7 \
  --local-dir "$model_dir/Qwen4-35B-A3B-Dflash2"
```

Select the checkpoint in oMLX and point its DFlash2 setting to the downloaded drafter. The measured configuration used 4-bit drafter weights with group size 64, block size 4, adaptive verification, SSD PLE offload and ANE prefill. The model’s tokenizer and processor use upstream Python files. Review them when enabling remote-code loading. [Tested settings and versions](repro/runtime.json) · [Pinned drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7) · [Runtime file provenance](NOTICE)

## Credits and license

Qwen released the original model, aimeri released the edited BF16 checkpoint, and latentmode built the coherent quantization and this derivative. oMLX and MLX provide the inference and conversion software. The model is distributed under Apache 2.0. [License](LICENSE) · [Attribution and revisions](NOTICE)
