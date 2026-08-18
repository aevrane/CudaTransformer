#pragma once

#include "slm/transformer/CudaDenseTransformerReference.h"
#include "slm/transformer/CudaResidentTransformerInternal.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace Mina::Slm::Transformer
{

enum class CudaResidentOptimizerImplementation
{
    Fp32AdamW = 0,
    Adam8BitBlockwise
};

enum class CudaResidentProbeMode
{
    None = 0,
    PersistentFp16Shadows = 1 << 0,
    TrueBatch2 = 1 << 1,
    Wmma64 = 1 << 2,
    Fp16QkvCache = 1 << 3
};

struct CudaResidentTransformerProbeConfig
{
    unsigned int flags =
        static_cast<unsigned int>(CudaResidentProbeMode::TrueBatch2) |
        static_cast<unsigned int>(CudaResidentProbeMode::Wmma64);
};

struct CudaResidentTransformerOptimizerConfig
{
    float learningRate = 1.0e-4f;
    float beta1 = 0.9f;
    float beta2 = 0.999f;
    float epsilon = 1.0e-8f;
    float weightDecay = 0.01f;
    float gradientClipNorm = 0.0f; // 0 = disabled; positive = clip L2 norm to this value
    CudaResidentOptimizerImplementation implementation =
        CudaResidentOptimizerImplementation::Adam8BitBlockwise;
};

struct CudaResidentTransformerStepResult
{
    bool success = false;
    std::string error;
    int deviceIndex = -1;
    std::string deviceName;
    float elapsedMilliseconds = 0.0f;
    float loss = 0.0f;
    size_t deviceBytesUsed = 0;
    float gradientNorm = 0.0f;          // pre-clip average L2 norm across accumulated microbatches; set by FinalizeStep()
    float clipScale = 1.0f;             // clip scale applied (<= 1.0); set by FinalizeStep()
    float postClipGradientNorm = 0.0f; // post-clip average L2 norm across accumulated microbatches; set by FinalizeStep()
};

// ── Result from AccumulateGradients (B1) ─────────────────────────────────────
// Returned by AccumulateGradients(). Does NOT apply an optimizer step.
struct CudaResidentTransformerAccumulateResult
{
    bool success = false;
    std::string error;
    float loss = 0.0f;        // per-microbatch loss for this call
    float elapsedMilliseconds = 0.0f;
};

// ── Trainer-facing extensions (B1–B4) ────────────────────────────────────────
// These methods are additions required by transformer_trainer.cpp.
// They are not present in the original validation harness API and are
// implemented in CudaResidentTransformerExtensions.cpp.

class CudaResidentTransformer
{
public:
    CudaResidentTransformer();
    ~CudaResidentTransformer();

    CudaResidentTransformer(const CudaResidentTransformer&) = delete;
    CudaResidentTransformer& operator=(const CudaResidentTransformer&) = delete;
    CudaResidentTransformer(CudaResidentTransformer&&) noexcept;
    CudaResidentTransformer& operator=(CudaResidentTransformer&&) noexcept;

public:
    // ── Original API (implemented in transformer-phase2-gpu worktree) ─────────

    [[nodiscard]]
    bool Initialize(
        const CudaDenseTransformerModel& model,
        int deviceIndex,
        std::string& error);

    // Single-sequence step: forward + backward + optimizer. Returns loss.
    [[nodiscard]]
    CudaResidentTransformerStepResult Step(
        const std::vector<int>& tokens,
        int deviceIndex);

    // Batched step: forward + backward + optimizer. Returns loss.
    [[nodiscard]]
    CudaResidentTransformerStepResult Step(
        const std::vector<int>& tokens,
        int batchSize,
        int deviceIndex);

    [[nodiscard]]
    CudaDenseTransformerModel GetParameters(std::string& error) const;

    [[nodiscard]]
    bool SetParameters(
        const CudaDenseTransformerModel& model,
        std::string& error);

    [[nodiscard]]
    CudaTransformerBackwardResult GetGradients(std::string& error) const;

    void SetOptimizerConfig(
        const CudaResidentTransformerOptimizerConfig& config) noexcept;

    void SetProbeConfig(
        const CudaResidentTransformerProbeConfig& config) noexcept;

    // ── B1: Gradient accumulation (new method) ────────────────────────────────
    // Runs forward+backward for one microbatch and accumulates gradients into
    // an internal buffer. Does NOT apply an optimizer step. Call FinalizeStep()
    // after all microbatches to apply the optimizer and reset the accumulator.
    // Reason for addition: the existing Step() API combines forward, backward,
    // and optimizer into one call, providing no way to accumulate across batches.
    [[nodiscard]]
    CudaResidentTransformerAccumulateResult AccumulateGradients(
        const std::vector<int>& tokens,
        int batchSize,
        int deviceIndex);

    // ── B1: Finalize step after gradient accumulation (new method) ────────────
    // Applies the optimizer to the accumulated gradients and resets the
    // accumulation buffer. Returns the mean loss across all accumulated microbatches.
    // Must be called once per logical step after one or more AccumulateGradients calls.
    [[nodiscard]]
    CudaResidentTransformerStepResult FinalizeStep(int deviceIndex);

    // ── B3: Forward-only eval pass (new method) ───────────────────────────────
    // Runs the forward pass only; no gradient accumulation, no optimizer step.
    // The resident API has no existing forward-only mode separate from backward.
    // This method skips backward computation and the optimizer entirely.
    // No gradient buffers are written. Parameters are read-only during this call.
    [[nodiscard]]
    CudaResidentTransformerStepResult StepForwardOnly(
        const std::vector<int>& tokens,
        int batchSize,
        int deviceIndex);

    // ── B2: Checkpoint persistence (new methods) ──────────────────────────────
    // Checkpoint format: 4-byte magic (0x4D4E5452), 4-byte version (1), then
    // the model config scalars (vocabSize, modelDimension, layerCount,
    // ffDimension, headCount, rmsNormEpsilon), followed by:
    //   - raw float arrays for all parameters (same order as GetParameters)
    //   - Adam m (first moment) floats for every parameter
    //   - Adam v (second moment) floats for every parameter
    //   - uint64_t step count
    //   - int64_t cursor (unused by CudaResidentTransformer; reserved for trainer)
    // Not compatible with Mamba-3 checkpoint format by design.
    [[nodiscard]]
    bool SaveCheckpoint(const std::string& path, std::string& error) const;

    // Restores parameters, optimizer moments, and step count from path.
    // Fails closed if the magic number, version, or config does not match.
    [[nodiscard]]
    bool LoadCheckpoint(const std::string& path, std::string& error);

    // Returns the optimizer step count (incremented by FinalizeStep()).
    [[nodiscard]]
    uint64_t GetStepCount() const noexcept;

private:
    class Impl;

private:
    std::unique_ptr<Impl> impl;
};

} // namespace Mina::Slm::Transformer
