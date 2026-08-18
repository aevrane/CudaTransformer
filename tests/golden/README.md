# Transformer Golden Fixtures

These fixtures are the CPU oracle inputs, outputs, gradients, and debug traces
for Transformer Phase 2 GPU bring-up.

## Encoded Configurations

Every fixture records the active dense target metadata:

- `vocab=32000`
- `context=2048`
- `d_model=1024`
- `layers=32`
- `d_ff=4096`
- `heads=16`
- tied embeddings, RoPE, pre-norm RMSNorm, exact erf-based GELU
- IEEE-754 binary64 values

The tensors are intentionally tiny so CPU finite-difference checks and GPU
element-by-element comparisons remain cheap:

- RMSNorm: width 4
- RoPE: 2 heads with head dimension 4
- attention: sequence 4, model dimension 4, 2 heads
- FFN: model dimension 4, FFN dimension 6
- cross-entropy: vocabulary 5
- tied embedding/output: vocabulary 5, model dimension 4
- whole model: vocabulary 17, context 8, model dimension 8, 2 layers,
  FFN dimension 16, 2 heads

The tiny tensor shapes are validation shapes, not a second production target.
The `target_*` metadata binds them to the superseding Phase 2 dense oracle.

## File Pairs

Each fixture is written in one pass as:

- `<name>.golden.bin`: loaded source of truth
- `<name>.golden.txt`: human-readable backup

The writer uses 17 significant decimal digits for text values, reloads both
files, and requires exact `double` equality. The check command repeats that
binary/text comparison and independently recomputes the fixture with the CPU
oracle.

Binary V2 layout:

```text
u64 magic_length
char[magic_length] "MINA_TRANSFORMER_GOLDEN_BIN_V2"
u32 version = 2
string fixture_name
u64 metadata_count
  string key
  string value
u64 section_count
  string section_name
  u64 rank
  u64 dims[rank]
  u64 value_count
  f64 values[value_count]
```

Strings use a `u64` byte length followed by UTF-8 bytes. Integers and raw
IEEE-754 `double` values are host-written little-endian on the Windows oracle
host. The product of section dimensions must equal `value_count`.

## Whole-Model Debug Trace

`whole_model_tiny` includes model inputs, loss, every parameter gradient, and:

- embedding residual
- per-layer attention norm and attention delta
- per-layer post-attention residual
- per-layer FFN norm and FFN delta
- per-layer post-FFN residual
- final norm, logits, and per-token losses

These sections provide the bisection points required for dense GPU debugging.

## Regeneration and Verification

```text
transformer_golden_fixture_tool --write tests/transformer/golden
transformer_golden_fixture_tool --check tests/transformer/golden
```

Expected terminal gates are `TEXT_BACKUP_EXACT: PASS` and
`GOLDEN_SELF_CHECK: PASS`.
