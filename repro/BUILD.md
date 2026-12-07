# Rebuild the coherent Heretic variant

The starting checkpoint is latentmode's **public coherent oQ3e build**. All seven of its published LFS SHA-256 values agree with the base hashes recorded for this conversion. The other input is 241,172,480 bytes of selected BF16 weights from aimeri's public checkpoint. Both inputs are revision-pinned. [Coherent base](https://huggingface.co/latentmode/Qwen4-35B-A3B-oQ3e-mtp-coherent/tree/e54767db1394daa4ee42a4e0f55076075e091e41) · [BF16 donor](https://huggingface.co/aimeri/Qwen4-35B-A3B-heretic/tree/589cbbc5b9ca330aaed92a76742048c4614c4059)

## Environment

Use an Apple Silicon Mac, Python 3.11, and oMLX revision `7ddbe4bc0b529c7bb52d184f2b1f34e6c262598f`. The release build used MLX and mlx-metal 0.32.5, NumPy 2.3.5, Transformers 5.25.1, Python 3.11.10 and macOS 27.0 on an M4 Pro. The build calls a private quantization function in that exact oMLX revision. The commands below start in a checkout containing this `repro/` directory and use an isolated Python environment. [oMLX source installation](https://github.com/jundot/omlx/tree/7ddbe4bc0b529c7bb52d184f2b1f34e6c262598f#from-source)

```bash
release_dir="$PWD"
mkdir -p rebuild
cd rebuild
python3.11 -m venv venv
source venv/bin/activate
git clone https://github.com/jundot/omlx.git omlx
git -C omlx checkout --detach 7ddbe4bc0b529c7bb52d184f2b1f34e6c262598f
python -m pip install -e ./omlx 'numpy==2.3.5' 'transformers==5.25.1' 'huggingface-hub==2.5.0'
```

Prebuilt oMLX users can run the same Python scripts from an environment that imports the pinned `omlx.oq` and MLX versions. Native serving kernels and DFlash2 are optional during conversion.

## Download and verify the inputs

```bash
hf download latentmode/Qwen4-35B-A3B-oQ3e-mtp-coherent \
  --revision e54767db1394daa4ee42a4e0f55076075e091e41 \
  --local-dir coherent-base
(cd coherent-base && shasum -a 256 -c "$release_dir/repro/base-sha256.txt")
python "$release_dir/repro/fetch_edits.py" --out donor
```

The fetcher issues HTTPS byte-range requests for the exact donor tensors, verifies each pinned SHA-256, and reuses complete matching files when restarted. An HTTP proxy must preserve byte-range responses. The base download is approximately 31.3 GB. The complete BF16 donor is unnecessary.

## Build and compare

```bash
python "$release_dir/repro/build_variant.py" \
  --base coherent-base --donor-dir donor --out coherent-heretic
python "$release_dir/repro/verify_variant.py" \
  coherent-base coherent-heretic > verification.json
(cd coherent-heretic && shasum -a 256 -c "$release_dir/repro/weights-sha256.txt")
```

Use a new output directory. Same-volume APFS clones let the base and variant share storage for their identical blocks. For a cross-volume build or a filesystem without clone support, add `--copy` and allow another 31.3 GB for the output. The writer uses a sibling temporary directory and exposes the output only after the edits are complete.

The verifier reads all seven shards of both checkpoints, compares every byte outside the 93 changed weight components, checks the model index and runtime asset copies, and validates 30 GDN, 80 hyper-connection and 10 QSA format groups. The final checksum command compares against this published variant. The build outputs the runtime files and conversion manifest. Release documentation, notices, and evaluation artifacts accompany the published snapshot.

## Conversion details

The affected 19 shared-expert down projections use 8-bit affine groups of 128. The ten Gated DeltaNet output projections and two full-attention output projections use groups of 64. For each group, the converter chooses the encoding with lower squared error against donor BF16 among native MLX affine and the oMLX least-squares fit with uniform weights. It preserves the existing 3-bit routed experts and does one quantization pass over the 31 BF16 inputs.

The measured aggregate relative RMS reconstruction error across the 31 donor matrices was 0.6421%. Runtime quality and throughput require inference tests. The optional SGLang parser, tokenizer, and processor Python files match the official Qwen revision in the release NOTICE. The DFlash2 drafter is a separate artifact. [Qwen source files](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/849378c8db0d4537b7c6731738147378729d8920) · [DFlash2 drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
