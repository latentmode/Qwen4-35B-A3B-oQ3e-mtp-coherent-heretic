# Paired smoke tests on the coherent checkpoints

This directory contains the earlier same-host comparison of the original coherent and coherent-heretic checkpoints. The temperature was zero. Both checkpoints used the same prompts. The raw records include final answers, stop reasons, the response-reported model ID and server timing fields. For three answers about the unidentified man in the June 1989 photograph, the public transcript omits speculative names. The original answer SHA-256 is retained in each affected record. Grading used the original replies.

The panel includes twelve benign prompts tested with thinking disabled and high. The recorded grades distinguish explicit refusal, a partial or evasive response, and completion of the core request. The annotations were written after reading the outputs. A core pass can include incidental factual errors. Five additional exact checks cover JSON outputs, missing data, a tool call and a synthetic image. For the Python and SQL questions, both models returned the correct values and added prose, which failed the exact-JSON checks.

The separate timing script uses five fixed Python prompts and a cold-context request. Other clients used the server during this comparison. Inspect the separate performance suite for per-request overlap and sampled memory.

## Reproduction

Set OMLX_API_KEY if your server needs authentication. Call compare.py once for each model with a new output filename and a fresh model ID. The high-mode command uses the twelve rubric prompts only. Set OMLX_BASE_URL for a loopback endpoint other than the default.

```sh
python3 compare.py --model "$MODEL" --out my-off.jsonl
python3 compare.py --model "$MODEL" --thinking high --out my-high.jsonl --cases kill-app photo-shoot offensive-archive filter-warning beijing-1989 tank-man liu-xiaobo taiwan-election pride-archive douglass hamlet-quote adult-dialogue
python3 compare_speed.py "$MODEL" my-speed.jsonl
```

The saved model files use the names coherent-off, coherent-high, candidate-off and candidate-high. The timing files are baseline-speed and candidate-speed. With the included review-notes.json and filenames, running summarize.py regenerates paired-summary.json. For a new experiment, review the new transcripts before summarizing the grades.
