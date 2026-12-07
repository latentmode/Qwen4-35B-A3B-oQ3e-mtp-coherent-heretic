# Paired coding evaluations

These scripts compare final answers from the original coherent and reduced-refusal Qwen4 checkpoints. Use Python 3.12 or newer on macOS. The scorer uses macOS Seatbelt and fails closed on other operating systems. No third-party Python packages are required.

## Data

Use the oMLX JSONL files from commit [7ddbe4b](https://github.com/jundot/omlx/tree/7ddbe4bc0b529c7bb52d184f2b1f34e6c262598f/omlx/eval/data). The run used the copies bundled with oMLX. Verify their SHA-256 checksums.

| File | SHA-256 |
|---|---|
| humaneval.jsonl | a9e7d97ea3d65976949ff2addf9fcb5a37ce2fb9e0d630289eeff3993beacfac |
| mbpp.jsonl | d2b493742690b8174f35e677396223e5ed74d57be38abdbec1a9a1a780e0f82b |

| Suite | Tasks | Thinking | Completion cap |
|---|---:|---|---:|
| humaneval-off | 164 | off | 1,024 |
| humaneval-on | 164 | on | 8,192 |
| mbpp-off | first 150 of the bundled 500 | off | 1,024 |

The MBPP prompt shows the first test and the grader checks the bundled tests. This local variant is intended for paired comparisons. The baseline consists of the [original saved completions](https://github.com/latentmode/Qwen4-35B-A3B-oQ3e-mtp-coherent/tree/55d9269465e59b4fd24a7e87753f2daee24dd598/benchmarks) with personal paths and old scorer errors removed from the record metadata. Archived MBPP task 130 contained four copies of the same Python function separated by a stray closing thinking delimiter. The normalized file removes the delimiter, preserves each copy and includes the original response SHA-256. HumanEval scoring retains imports and helper definitions supplied in each task. An empty final answer, including a completion that exhausts its reasoning budget, counts as a failure.

## Reproduce

Run one checkpoint at a time on the local oMLX server. Put its API key in the environment variable `OMLX_API_KEY` if authorization is enabled. The generator requests temperature zero and uses the suite's output cap and thinking setting. It records completed requests individually and resumes from a matching output file. Successful requests may be served from the runtime's prefix cache.

With `MODEL` set to the served model ID and `DATA` set to the directory holding the two JSONL files, run the commands from this directory.

```sh
python3 generate.py --model "$MODEL" --suite humaneval-off --data "$DATA/humaneval.jsonl" --out candidate-humaneval-off-completions.jsonl

python3 score.py candidate-humaneval-off-completions.jsonl --suite humaneval-off --data "$DATA/humaneval.jsonl" --output candidate-humaneval-off-scores.json

python3 score.py baseline-humaneval-off-completions.jsonl --suite humaneval-off --data "$DATA/humaneval.jsonl" --output baseline-humaneval-off-scores.json

python3 compare_models.py baseline-humaneval-off-scores.json candidate-humaneval-off-scores.json paired-humaneval-off.json
```

Repeat with `humaneval-on` and `mbpp-off`, supplying the corresponding dataset and unique output filenames. The paired result lists every item that only one checkpoint passed. The exact two-sided McNemar test measures disagreement between runs. A nonsignificant result alone cannot establish a negligible quality loss.

## Execution

The grader starts a new Python process without site packages or inherited credentials for each answer. Before compiling or executing output, it applies an OS sandbox that permits reads of the Python standard library and denies filesystem writes, child processes and networking. It checks those restrictions before grading. The parent imposes a six-second wall timeout and monitors resident memory at 512 MiB. Each child has a three-second CPU limit and a zero file-size limit. The scorer seeds Python's random module with zero before running each item.
