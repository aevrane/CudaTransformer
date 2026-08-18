# CudaTransformer

Standalone CUDA implementation of a dense Transformer with RoPE positional encoding,
RMSNorm, SwiGLU-style FFN, tied embeddings, and 8-bit blockwise Adam optimizer.
Extracted from a private training codebase. Includes a double-precision CPU reference,
GPU-resident forward/backward pass, gradient accumulation (microbatching), and a
corpus-backed training runner.

## Architecture

Dense decoder-only Transformer. Config is runtime-specified via CLI:

| Hyperparameter   | Default  | CLI flag            |
|------------------|----------|---------------------|
| Layers           | 2        | `--layers`          |
| Model dim        | 256      | `--model-dim`       |
| FF dim           | 1024     | `--ff-dim`          |
| Heads            | 4        | `--heads`           |
| Vocab size       | 32000    | `--vocab-size`      |

## Requirements

- CUDA Toolkit 12.x
- CMake 3.20+
- MSVC 2022 or GCC 12+ (C++20)
- GPU: sm_86+ (Ampere/Ada) recommended
- SentencePiece (optional — only needed for `TransformerTokenizer`; not required for
  binary-shard corpus training)

## Build

```bash
cmake -B build -DCUDA_TRANSFORMER_ARCHITECTURES="86" -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```

## Training

Requires a binary token shard corpus (uint16-le sequences). See
`include/training/TokenShardReader.h` for format details.

```bash
./build/transformer_train \
  --shard-file corpus_manifest.json \
  --sequence-length 512 --batch-size 4 \
  --microbatches-per-step 2 --steps 1000 \
  --lr 1e-4 --checkpoint-dir checkpoints/run1
```

## License

See LICENSE file.
