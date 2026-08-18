// transformer_trainer.cpp
//
// Corpus-backed resident Transformer trainer (B1–B4).
//
// Dependencies not yet in the main branch:
//   - CudaResidentTransformer implementation (transformer-phase2-gpu worktree)
//   - Impl methods: AccumulateGradientsInternal, FinalizeStepInternal,
//     ForwardOnlyInternal, SaveCheckpointInternal, LoadCheckpointInternal,
//     GetStepCountInternal
//
// Until those are merged, this file compiles but linking will fail.
// Flags and behavior are parallel to mamba3_trainer.cpp wherever applicable.

#include "slm/transformer/CudaResidentTransformer.h"
#include "training/TokenShardReader.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <signal.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using Mina::Slm::Transformer::CudaDenseTransformerModel;
using Mina::Slm::Transformer::CudaDenseTransformerLayer;
using Mina::Slm::Transformer::CudaResidentTransformer;
using Mina::Slm::Transformer::CudaResidentTransformerOptimizerConfig;
using Mina::Slm::Transformer::CudaResidentTransformerProbeConfig;
using Mina::Slm::Transformer::CudaResidentTransformerStepResult;
using Mina::Slm::Transformer::CudaResidentTransformerAccumulateResult;
using Mina::Slm::Transformer::SetCudaResidentAttentionImplementation;
using Mina::Slm::Transformer::CudaResidentAttentionImplementation;

// ── B4: Signal handler (identical to Mamba-3 pattern) ────────────────────────
static volatile sig_atomic_t g_tfEmergencyFlag = 0;

static void TfSignalHandler(int) noexcept
{
    g_tfEmergencyFlag = 1;
}

namespace
{

// ── CLI arguments ──────────────────────────────────────────────────────────────
struct Args
{
    std::string shardFile;             // --shard-file: corpus manifest path
    std::string splitPolicy;           // split policy JSON
    int device = 0;                    // --device
    int sequenceLength = 512;          // --sequence-length
    int batchSize = 2;                 // --batch-size
    int microbatchesPerStep = 1;       // gradient accumulation count
    int steps = 1;                     // --steps
    std::string checkpointDir;         // --checkpoint-dir
    bool checkpointFinalOnly = false;  // --checkpoint-final-only
    bool resume = false;               // --resume (auto-scan checkpointDir)
    bool runEval = false;              // --eval
    uint64_t evalTokens = 2097152;     // --eval-tokens (default 2M)
    // Model shape (used for synthetic-token smoke test when no shard file)
    int layerCount = 2;                // --layers
    int modelDimension = 256;          // --model-dim
    int ffDimension = 1024;            // --ff-dim
    int headCount = 4;                 // --heads
    int vocabSize = 32000;             // --vocab-size
    float learningRate = 1.0e-4f;      // --lr
    float beta1 = 0.9f;
    float beta2 = 0.999f;
    float epsilon = 1.0e-8f;
    float weightDecay = 0.01f;
    float gradientClipNorm = 1.0f; // default: clip at 1.0 (matches Mamba default)
    int warmupSteps = 0;
};

Args ParseArgs(int argc, char** argv)
{
    Args args;
    for (int i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];
        const auto next = [&]() -> std::string
        {
            if (i + 1 >= argc)
                throw std::runtime_error("missing value for " + arg);
            return std::string(argv[++i]);
        };
        if (arg == "--shard-file") args.shardFile = next();
        else if (arg == "--split-policy") args.splitPolicy = next();
        else if (arg == "--device") args.device = std::stoi(next());
        else if (arg == "--sequence-length") args.sequenceLength = std::stoi(next());
        else if (arg == "--batch-size") args.batchSize = std::stoi(next());
        else if (arg == "--microbatches") args.microbatchesPerStep = std::stoi(next());
        else if (arg == "--steps") args.steps = std::stoi(next());
        else if (arg == "--checkpoint-dir") args.checkpointDir = next();
        else if (arg == "--checkpoint-final-only") args.checkpointFinalOnly = true;
        else if (arg == "--resume") args.resume = true;
        else if (arg == "--eval") args.runEval = true;
        else if (arg == "--eval-tokens")
            args.evalTokens = static_cast<uint64_t>(std::stoull(next()));
        else if (arg == "--layers") args.layerCount = std::stoi(next());
        else if (arg == "--model-dim") args.modelDimension = std::stoi(next());
        else if (arg == "--ff-dim") args.ffDimension = std::stoi(next());
        else if (arg == "--heads") args.headCount = std::stoi(next());
        else if (arg == "--vocab-size") args.vocabSize = std::stoi(next());
        else if (arg == "--lr") args.learningRate = std::stof(next());
        else if (arg == "--grad-clip-norm") args.gradientClipNorm = std::stof(next());
        else if (arg == "--warmup-steps") args.warmupSteps = std::stoi(next());
        else throw std::runtime_error("unknown argument: " + arg);
    }
    if (args.steps <= 0 || args.batchSize <= 0 || args.sequenceLength < 2 ||
        args.microbatchesPerStep <= 0)
        throw std::runtime_error(
            "steps, batch-size, sequence-length, and microbatches must be positive");
    return args;
}

// ── Timestamp helper (same as mamba3_trainer.cpp) ─────────────────────────────
void FormatTimestamp(char* buf, size_t bufSize)
{
    const auto now = std::chrono::system_clock::now();
    const std::time_t t = std::chrono::system_clock::to_time_t(now);
    std::tm tm = {};
#ifdef _WIN32
    localtime_s(&tm, &t);
#else
    localtime_r(&t, &tm);
#endif
    std::strftime(buf, bufSize, "%H:%M:%S", &tm);
}

// ── Synthetic token batch for smoke test ─────────────────────────────────────
std::vector<int> MakeSyntheticTokens(int sequenceLength, int batchSize, int seed)
{
    std::vector<int> tokens(
        static_cast<size_t>(sequenceLength + 1) * static_cast<size_t>(batchSize));
    for (int b = 0; b < batchSize; ++b)
    {
        for (int t = 0; t <= sequenceLength; ++t)
        {
            tokens[static_cast<size_t>(b) * (sequenceLength + 1) + t] =
                ((t * 7919 + 17) + b * 104729 + seed) % 32000;
        }
    }
    return tokens;
}

// ── Read one flat token vector (input IDs only, batchSize×seqLen) from shard ──
// Returns empty vector only at true end-of-split.
//
// A short ReadBatch() does not necessarily mean end-of-split; at an ordinary
// shard boundary the reader has already advanced its cursor to the next shard.
// We discard the unusable tail and retry from the reader's current cursor
// until a full batch is available, the split is exhausted, or all shards have
// been tried (pathological guard against shard sizes smaller than the batch).
std::vector<int> ReadTokenBatch(
    Mina::Training::TokenShardReader& reader,
    int sequenceLength,
    int batchSize)
{
    const size_t needed = static_cast<size_t>(sequenceLength + 1) * batchSize;
    const size_t maxAttempts = reader.SplitFileCount() + 1;

    for (size_t attempt = 0; attempt <= maxAttempts; ++attempt)
    {
        const Mina::Training::TokenBatch raw = reader.ReadBatch(needed);

        if (raw.tokens.size() >= needed)
        {
            std::vector<int> out;
            out.reserve(needed);
            for (size_t i = 0; i < needed; ++i)
                out.push_back(static_cast<int>(raw.tokens[i]));
            return out;
        }

        if (raw.atEndOfSplit)
            return {}; // true end-of-split; caller may wrap to {0,0}

        // Ordinary shard boundary: reader has already advanced its cursor to
        // the next shard. Discard the unusable tail and retry from there.
    }

    throw std::runtime_error(
        "ReadTokenBatch: no shard in the train split is large enough to "
        "supply one batch; verify --sequence-length and shard sizes");
}

// ── Scan checkpointDir for the most recently modified .ckpt file ──────────────
std::filesystem::path FindLatestCheckpoint(const std::string& dir)
{
    if (dir.empty() || !std::filesystem::exists(dir))
        return {};
    std::filesystem::path latest;
    std::filesystem::file_time_type latestTime;
    for (const auto& entry : std::filesystem::directory_iterator(dir))
    {
        if (entry.path().extension() == ".ckpt" && entry.is_regular_file())
        {
            const auto t = entry.last_write_time();
            if (latest.empty() || t > latestTime)
            {
                latestTime = t;
                latest = entry.path();
            }
        }
    }
    return latest;
}

// ── Corpus cursor sidecar ─────────────────────────────────────────────────────
// Writes splitFileIndex and tokenOffsetInShard alongside each checkpoint.
// Fail-closed: resume with real corpus throws if sidecar is missing.
void WriteCursorSidecar(
    const std::string& ckptPath,
    const Mina::Training::ShardCursor& cursor)
{
    std::ofstream f(ckptPath + ".cursor");
    if (!f)
        throw std::runtime_error("failed to write cursor sidecar: " + ckptPath + ".cursor");
    f << cursor.splitFileIndex << ' ' << cursor.tokenOffsetInShard << '\n';
}

Mina::Training::ShardCursor LoadCursorSidecar(const std::string& ckptPath)
{
    const std::string sidecarPath = ckptPath + ".cursor";
    std::ifstream f(sidecarPath);
    if (!f)
        throw std::runtime_error(
            "--resume with real corpus requires a .cursor sidecar; missing: " + sidecarPath);
    Mina::Training::ShardCursor cursor;
    if (!(f >> cursor.splitFileIndex >> cursor.tokenOffsetInShard))
        throw std::runtime_error("malformed cursor sidecar: " + sidecarPath);
    return cursor;
}

// ── B3: Forward-only eval ────────────────────────────────────────────────────
// Reads from the "eval" split. Calls only StepForwardOnly() — no backward,
// no gradient accumulation, no optimizer step. FinalizeStep() and
// AccumulateGradients() are never called inside this function.
void RunEval(
    const Args& args,
    CudaResidentTransformer& resident,
    bool haveShard)
{
    std::cout << "[TRANSFORMER trainer] phase=eval split=validation"
              << " tokens_budget=" << args.evalTokens << '\n';

    const auto evalStarted = std::chrono::steady_clock::now();
    uint64_t tokensEvaluated = 0;
    double lossAccum = 0.0;
    uint64_t batchCount = 0;

    if (haveShard)
    {
        Mina::Training::TokenShardReader evalReader(args.shardFile, args.splitPolicy);
        evalReader.SetSplit("validation");
        evalReader.SetCursor({0, 0});

        while (tokensEvaluated < args.evalTokens)
        {
            const std::vector<int> tokens =
                ReadTokenBatch(evalReader, args.sequenceLength, 1);
            if (tokens.empty()) break; // eval split exhausted

            // B3 confirmation: StepForwardOnly() does not call backward or
            // AccumulateGradients. FinalizeStep() is never called in this scope.
            // No gradient buffers are written; parameters are read-only.
            const CudaResidentTransformerStepResult res =
                resident.StepForwardOnly(tokens, 1, args.device);
            if (!res.success)
                throw std::runtime_error("eval StepForwardOnly failed: " + res.error);

            lossAccum += static_cast<double>(res.loss);
            tokensEvaluated += static_cast<uint64_t>(args.sequenceLength);
            ++batchCount;
        }
    }
    else
    {
        // Smoke eval with synthetic tokens when shard file is not available.
        int syntheticEvalBatches =
            static_cast<int>((args.evalTokens + args.sequenceLength - 1) /
                             args.sequenceLength);
        syntheticEvalBatches = std::min(syntheticEvalBatches, 16);
        for (int b = 0; b < syntheticEvalBatches; ++b)
        {
            const std::vector<int> tokens =
                MakeSyntheticTokens(args.sequenceLength, 1, b + 10000);
            // B3: StepForwardOnly — no backward, no optimizer.
            const CudaResidentTransformerStepResult res =
                resident.StepForwardOnly(tokens, 1, args.device);
            if (!res.success)
                throw std::runtime_error("eval StepForwardOnly failed: " + res.error);
            lossAccum += static_cast<double>(res.loss);
            tokensEvaluated += static_cast<uint64_t>(args.sequenceLength);
            ++batchCount;
        }
    }

    const double wallSeconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - evalStarted).count();
    const double evalLoss = batchCount > 0
        ? lossAccum / static_cast<double>(batchCount) : 0.0;
    const double evalPpl = std::isfinite(evalLoss) ? std::exp(evalLoss) : 0.0;

    std::cout << "[TRANSFORMER trainer] phase=eval result=complete"
              << " eval_loss=" << std::fixed << std::setprecision(4) << evalLoss
              << " eval_ppl=" << std::setprecision(2) << evalPpl
              << " tokens_evaluated=" << tokensEvaluated
              << " batches=" << batchCount
              << " wall_seconds=" << std::setprecision(2) << wallSeconds << '\n';
}

} // namespace

int main(int argc, char** argv)
{
    try
    {
        // B4: Register signal handlers before device init.
        // Handler sets a flag only; never interrupts mid-step execution.
        ::signal(SIGINT, TfSignalHandler);
        ::signal(SIGTERM, TfSignalHandler);
#ifdef SIGBREAK
        ::signal(SIGBREAK, TfSignalHandler);
#endif

        const Args args = ParseArgs(argc, argv);

        if (cudaSetDevice(args.device) != cudaSuccess)
            throw std::runtime_error("could not select CUDA device " +
                std::to_string(args.device));

        std::cout << "[TRANSFORMER trainer] phase=preflight"
                  << " device=" << args.device
                  << " steps=" << args.steps
                  << " batch=" << args.batchSize
                  << " microbatches=" << args.microbatchesPerStep
                  << " sequence=" << args.sequenceLength
                  << " layers=" << args.layerCount
                  << " model_dim=" << args.modelDimension
                  << " ff_dim=" << args.ffDimension
                  << " heads=" << args.headCount
                  << " vocab=" << args.vocabSize
                  << " lr=" << args.learningRate
                  << " grad_clip_norm=" << args.gradientClipNorm
                  << " warmup_steps=" << args.warmupSteps
                  << " eval=" << (args.runEval ? "enabled" : "disabled")
                  << " eval_tokens=" << args.evalTokens << '\n';

        // ── B1: Build model ───────────────────────────────────────────────────
        // Synthetic initialization for smoke test; real training loads via
        // LoadCheckpoint or starts from zero with the given config.
        CudaDenseTransformerModel model;
        model.vocabSize = args.vocabSize;
        model.modelDimension = args.modelDimension;
        model.layerCount = args.layerCount;
        model.ffDimension = args.ffDimension;
        model.headCount = args.headCount;
        model.rmsNormEpsilon = 1.0e-5f;
        {
            std::mt19937 rng(12345);
            auto fillNormal = [&](std::vector<float>& vec, size_t n, float stddev) {
                vec.resize(n);
                std::normal_distribution<float> dist(0.0f, stddev);
                for (float& v : vec) v = dist(rng);
            };
            const float embStd  = 1.0f / std::sqrt(static_cast<float>(args.modelDimension));
            const float projStd = 1.0f / std::sqrt(static_cast<float>(args.modelDimension));
            const float woStd   = 1.0f / std::sqrt(
                static_cast<float>(args.modelDimension) * 2.0f * static_cast<float>(args.layerCount));
            const float wDownStd = 1.0f / std::sqrt(
                static_cast<float>(args.ffDimension) * 2.0f * static_cast<float>(args.layerCount));

            fillNormal(model.tokenEmbedding,
                static_cast<size_t>(args.vocabSize) * args.modelDimension, embStd);
            model.finalNormGain.assign(static_cast<size_t>(args.modelDimension), 1.0f);
            model.layers.resize(static_cast<size_t>(args.layerCount));
            const size_t mm = static_cast<size_t>(args.modelDimension) * args.modelDimension;
            const size_t mf = static_cast<size_t>(args.modelDimension) * args.ffDimension;
            const size_t fm = static_cast<size_t>(args.ffDimension) * args.modelDimension;
            for (auto& layer : model.layers)
            {
                layer.attentionNormGain.assign(static_cast<size_t>(args.modelDimension), 1.0f);
                fillNormal(layer.wq, mm, projStd);
                fillNormal(layer.wk, mm, projStd);
                fillNormal(layer.wv, mm, projStd);
                fillNormal(layer.wo, mm, woStd);
                layer.ffnNormGain.assign(static_cast<size_t>(args.modelDimension), 1.0f);
                fillNormal(layer.wUp, mf, projStd);
                layer.bUp.assign(static_cast<size_t>(args.ffDimension), 0.0f);
                fillNormal(layer.wDown, fm, wDownStd);
                layer.bDown.assign(static_cast<size_t>(args.modelDimension), 0.0f);
            }
        }

        // ── Configure resident transformer ────────────────────────────────────
        CudaResidentTransformer resident;

        CudaResidentTransformerOptimizerConfig optCfg;
        optCfg.learningRate = args.learningRate;
        optCfg.beta1 = args.beta1;
        optCfg.beta2 = args.beta2;
        optCfg.epsilon = args.epsilon;
        optCfg.weightDecay = args.weightDecay;
        optCfg.gradientClipNorm = args.gradientClipNorm;
        resident.SetOptimizerConfig(optCfg);

        // TrueBatch2 | Wmma64: both flags active for head_dim=64 production models
        // (model_dim=1024, heads=16). For head_dim != 64, remove Wmma64 from flags —
        // AccumulateGradientsInternal will fail at RunForward if head_dim constraint is violated.
        {
            using Mina::Slm::Transformer::CudaResidentProbeMode;
            CudaResidentTransformerProbeConfig probeConfig;
            probeConfig.flags =
                static_cast<unsigned int>(CudaResidentProbeMode::TrueBatch2) |
                static_cast<unsigned int>(CudaResidentProbeMode::Wmma64);
            resident.SetProbeConfig(probeConfig);
        }

        std::string error;

        // ── B2: Resume by scanning checkpointDir ──────────────────────────────
        bool resumed = false;
        std::string resumedCkptPath;
        if (args.resume && !args.checkpointDir.empty())
        {
            const std::filesystem::path ckpt = FindLatestCheckpoint(args.checkpointDir);
            if (!ckpt.empty())
            {
                std::cout << "[TRANSFORMER trainer] phase=resume checkpoint="
                          << ckpt.string() << '\n';
                if (!resident.Initialize(model, args.device, error))
                    throw std::runtime_error("init before checkpoint load: " + error);
                if (!resident.LoadCheckpoint(ckpt.string(), error))
                    throw std::runtime_error("checkpoint load failed: " + error);
                std::cout << "[TRANSFORMER trainer] phase=resume result=loaded"
                          << " step=" << resident.GetStepCount() << '\n';
                resumed = true;
                resumedCkptPath = ckpt.string();
            }
            else
            {
                std::cout << "[TRANSFORMER trainer] phase=resume result=no_checkpoint_found"
                          << " dir=" << args.checkpointDir << '\n';
            }
        }

        if (!resumed)
        {
            if (!resident.Initialize(model, args.device, error))
                throw std::runtime_error("resident initialize failed: " + error);
        }

        if (!args.checkpointDir.empty())
            std::filesystem::create_directories(args.checkpointDir);

        // ── Determine if we have a real shard file ────────────────────────────
        const bool haveShard = !args.shardFile.empty() &&
            std::filesystem::exists(args.shardFile);

        std::unique_ptr<Mina::Training::TokenShardReader> reader;
        if (haveShard)
        {
            reader = std::make_unique<Mina::Training::TokenShardReader>(
                args.shardFile, args.splitPolicy);
            reader->SetSplit("train");
            if (resumed)
            {
                const Mina::Training::ShardCursor cursor =
                    LoadCursorSidecar(resumedCkptPath);
                reader->SetCursor(cursor);
                std::cout << "[TRANSFORMER trainer] phase=resume cursor_restored"
                          << " shard=" << cursor.splitFileIndex
                          << " offset=" << cursor.tokenOffsetInShard << '\n';
            }
            else
            {
                reader->SetCursor({0, 0});
            }
        }
        else
        {
            std::cout << "[TRANSFORMER trainer] note=no_shard_file"
                      << " using_synthetic_tokens=true\n";
        }

        uint64_t totalTokensProcessed = 0;

        // ── B1: Training loop ─────────────────────────────────────────────────
        for (int iteration = 0; iteration < args.steps; ++iteration)
        {
            // B4: Signal check between steps only — never mid-step.
            if (g_tfEmergencyFlag)
            {
                std::cout << "[TRANSFORMER trainer] phase=emergency_checkpoint"
                          << " signal=received\n";
                if (!args.checkpointDir.empty())
                {
                    const std::string ckptPath =
                        args.checkpointDir + "/transformer_step_" +
                        std::to_string(resident.GetStepCount()) + "_emergency.ckpt";
                    if (!resident.SaveCheckpoint(ckptPath, error))
                        throw std::runtime_error(
                            "emergency checkpoint save failed: " + error);
                    if (haveShard && reader)
                        WriteCursorSidecar(ckptPath, reader->GetCursor());
                    std::cout << "[TRANSFORMER trainer] phase=emergency_checkpoint"
                              << " result=complete path=" << ckptPath << '\n';
                }
                return 0;
            }

            const auto stepStarted = std::chrono::steady_clock::now();
            uint64_t tokensThisStep = 0;
            float stepLossAccum = 0.0f;

            // ── B1: Gradient accumulation loop ────────────────────────────────
            for (int mb = 0; mb < args.microbatchesPerStep; ++mb)
            {
                std::vector<int> tokens;
                if (haveShard)
                {
                    tokens = ReadTokenBatch(*reader, args.sequenceLength, args.batchSize);
                    if (tokens.empty())
                    {
                        // True end-of-split: wrap to start for epoch-style training.
                        reader->SetCursor({0, 0});
                        tokens = ReadTokenBatch(
                            *reader, args.sequenceLength, args.batchSize);
                        if (tokens.empty())
                            throw std::runtime_error(
                                "train split empty or too small to supply one batch");
                    }
                }
                else
                {
                    tokens = MakeSyntheticTokens(
                        args.sequenceLength, args.batchSize,
                        iteration * args.microbatchesPerStep + mb);
                }

                // B1: AccumulateGradients runs forward+backward but does NOT
                // apply an optimizer step. FinalizeStep() is called once per
                // logical step, below.
                const CudaResidentTransformerAccumulateResult accResult =
                    resident.AccumulateGradients(tokens, args.batchSize, args.device);
                if (!accResult.success)
                    throw std::runtime_error(
                        "AccumulateGradients failed: " + accResult.error);

                stepLossAccum += accResult.loss;
                tokensThisStep +=
                    static_cast<uint64_t>(args.sequenceLength) * args.batchSize;
            }

            // Linear LR warmup: ramp from 1e-5 to args.learningRate over warmupSteps.
            // resident.GetStepCount() is the number of completed steps (0-indexed for this step).
            float effectiveLr = args.learningRate;
            if (args.warmupSteps > 0)
            {
                const int globalStep = static_cast<int>(resident.GetStepCount());
                if (globalStep < args.warmupSteps)
                {
                    constexpr float kWarmupStartLr = 1.0e-5f;
                    effectiveLr = kWarmupStartLr +
                        (args.learningRate - kWarmupStartLr) *
                        static_cast<float>(globalStep) /
                        static_cast<float>(args.warmupSteps);
                }
                CudaResidentTransformerOptimizerConfig warmupCfg;
                warmupCfg.learningRate = effectiveLr;
                warmupCfg.beta1 = args.beta1;
                warmupCfg.beta2 = args.beta2;
                warmupCfg.epsilon = args.epsilon;
                warmupCfg.weightDecay = args.weightDecay;
                warmupCfg.gradientClipNorm = args.gradientClipNorm;
                resident.SetOptimizerConfig(warmupCfg);
            }

            // B1: Apply optimizer to all accumulated microbatch gradients.
            const CudaResidentTransformerStepResult finResult =
                resident.FinalizeStep(args.device);
            if (!finResult.success)
                throw std::runtime_error("FinalizeStep failed: " + finResult.error);

            const double stepSeconds = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - stepStarted).count();
            totalTokensProcessed += tokensThisStep;

            const float meanLoss =
                stepLossAccum / static_cast<float>(args.microbatchesPerStep);
            const float ppl = std::isfinite(meanLoss) ? std::exp(meanLoss) : 0.0f;
            const double tokensPerSec =
                stepSeconds > 0.0
                ? static_cast<double>(tokensThisStep) / stepSeconds : 0.0;
            const double seqsPerSec =
                stepSeconds > 0.0
                ? static_cast<double>(args.batchSize * args.microbatchesPerStep) /
                  stepSeconds : 0.0;

            std::cout << "[TRANSFORMER trainer] result=step_complete"
                      << " step=" << resident.GetStepCount()
                      << " loss=" << std::fixed << std::setprecision(4) << meanLoss
                      << " seconds=" << std::setprecision(2) << stepSeconds << '\n';

            // ── B4: Structured per-step log line ──────────────────────────────
            // Format: [HH:MM:SS] [TRANSFORMER | step N] loss=X ppl=X norm=X
            //         tokens/s=X seq/s=X step_s=X lr=X tokens_total=X
            {
                char ts[16];
                FormatTimestamp(ts, sizeof(ts));
                std::cout << std::fixed
                          << '[' << ts << "] [TRANSFORMER | step "
                          << resident.GetStepCount() << ']'
                          << " loss=" << std::setprecision(3) << meanLoss
                          << " ppl=" << std::setprecision(1) << ppl
                          << " norm=" << std::setprecision(4) << finResult.gradientNorm
                          << " pre_clip_grad_norm=" << std::setprecision(4) << finResult.gradientNorm
                          << " clip_scale=" << std::setprecision(6) << finResult.clipScale
                          << " post_clip_grad_norm=" << std::setprecision(4) << finResult.postClipGradientNorm
                          << " tokens/s=" << std::setprecision(0) << tokensPerSec
                          << " seq/s=" << std::setprecision(3) << seqsPerSec
                          << " step_s=" << std::setprecision(1) << stepSeconds
                          << " lr=" << std::scientific << std::setprecision(2)
                          << effectiveLr
                          << std::fixed << " tokens_total=" << totalTokensProcessed
                          << '\n';
                std::cout.flush();
            }

            // ── B2: Checkpoint ────────────────────────────────────────────────
            const bool writeCheckpoint = !args.checkpointDir.empty() &&
                (!args.checkpointFinalOnly || iteration + 1 == args.steps);
            if (writeCheckpoint)
            {
                const std::string ckptPath =
                    args.checkpointDir + "/transformer_step_" +
                    std::to_string(resident.GetStepCount()) + ".ckpt";
                if (!resident.SaveCheckpoint(ckptPath, error))
                    throw std::runtime_error("checkpoint save failed: " + error);
                if (haveShard && reader)
                    WriteCursorSidecar(ckptPath, reader->GetCursor());
                std::cout << "[TRANSFORMER trainer] phase=checkpoint path="
                          << ckptPath << '\n';
            }
        }

        // ── B3: Forward-only eval ─────────────────────────────────────────────
        if (args.runEval)
            RunEval(args, resident, haveShard);

        std::cout << "[TRANSFORMER trainer] final=PASS"
                  << " step=" << resident.GetStepCount()
                  << " tokens_total=" << totalTokensProcessed << '\n';
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << "[TRANSFORMER trainer] final=FAIL error=" << e.what() << '\n';
        return 1;
    }
}
