#include "slm/transformer/CudaDenseTransformerReference.h"

#include <cuda_runtime_api.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <new>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace
{

using Mina::Slm::Transformer::CudaDenseTransformerLayer;
using Mina::Slm::Transformer::CudaDenseTransformerModel;
using Mina::Slm::Transformer::CudaDenseTransformerReference;
using Mina::Slm::Transformer::CudaTransformerBackwardResult;
using Mina::Slm::Transformer::CudaWholeModelForwardResult;

constexpr int VOCAB_SIZE = 32000;
constexpr int MODEL_DIMENSION = 1024;
constexpr int FF_DIMENSION = 4096;
constexpr int HEAD_COUNT = 16;
constexpr int HEAD_DIMENSION = MODEL_DIMENSION / HEAD_COUNT;
constexpr float RMS_NORM_EPSILON = 1.0e-5f;
constexpr int HEARTBEAT_SECONDS = 30;
constexpr int VRAM_SAMPLE_MILLISECONDS = 100;
constexpr char EXPECTED_COMMIT[] = "9177ec9499ffe9e1375eb302c1bc1d4b09d84588";

struct Options
{
    int deviceIndex = -1;
    int layerCount = 0;
    int sequenceLength = 0;
    int timeBoxMinutes = 0;
    std::string stage;
    std::filesystem::path logFile;
    bool describeOnly = false;
    bool useFlashAttention = false;
    bool forwardOnly = false;
};

struct VramResult
{
    bool available = false;
    size_t totalBytes = 0;
    size_t baselineFreeBytes = 0;
    size_t minimumFreeBytes = 0;
    size_t peakUsedBytes = 0;
    size_t peakDeltaBytes = 0;
    std::string error;
};

class RunLog
{
public:
    explicit RunLog(const std::filesystem::path& path)
    {
        if (path.has_parent_path())
        {
            std::filesystem::create_directories(path.parent_path());
        }
        file.open(path, std::ios::out | std::ios::trunc);
        if (!file)
        {
            throw std::runtime_error("failed to open log file: " + path.string());
        }
    }

    RunLog(const RunLog&) = delete;
    RunLog& operator=(const RunLog&) = delete;

public:
    void Write(const std::string& message)
    {
        const std::lock_guard<std::mutex> lock(mutex);
        std::cout << message << std::endl;
        file << message << '\n';
        file.flush();
    }

private:
    std::ofstream file;
    std::mutex mutex;
};

class VramMonitor
{
public:
    VramMonitor(int requestedDeviceIndex, const std::string& requestedPhase, RunLog& requestedLog)
        : deviceIndex(requestedDeviceIndex), phase(requestedPhase), log(requestedLog)
    {
    }

    ~VramMonitor()
    {
        Stop();
    }

    VramMonitor(const VramMonitor&) = delete;
    VramMonitor& operator=(const VramMonitor&) = delete;

public:
    void Start()
    {
        if (running.load())
        {
            return;
        }

        if (cudaSetDevice(deviceIndex) != cudaSuccess)
        {
            result.error = "cudaSetDevice failed before VRAM monitoring";
            return;
        }

        size_t freeBytes = 0;
        size_t totalBytes = 0;
        const cudaError_t memoryStatus = cudaMemGetInfo(&freeBytes, &totalBytes);
        if (memoryStatus != cudaSuccess)
        {
            result.error = "cudaMemGetInfo failed before phase: " +
                std::string(cudaGetErrorString(memoryStatus));
            return;
        }

        result.available = true;
        result.totalBytes = totalBytes;
        result.baselineFreeBytes = freeBytes;
        result.minimumFreeBytes = freeBytes;
        running.store(true);
        startTime = std::chrono::steady_clock::now();
        worker = std::thread(&VramMonitor::Monitor, this);
    }

    VramResult Stop()
    {
        if (running.exchange(false) && worker.joinable())
        {
            worker.join();
        }
        else if (worker.joinable())
        {
            worker.join();
        }

        if (result.available)
        {
            result.peakUsedBytes = result.totalBytes - result.minimumFreeBytes;
            result.peakDeltaBytes = result.baselineFreeBytes - result.minimumFreeBytes;
        }
        return result;
    }

private:
    void Monitor()
    {
        const cudaError_t deviceStatus = cudaSetDevice(deviceIndex);
        if (deviceStatus != cudaSuccess)
        {
            result.available = false;
            result.error = "cudaSetDevice failed in VRAM monitor: " +
                std::string(cudaGetErrorString(deviceStatus));
            running.store(false);
            return;
        }

        int nextHeartbeatSeconds = HEARTBEAT_SECONDS;
        while (running.load())
        {
            size_t freeBytes = 0;
            size_t totalBytes = 0;
            const cudaError_t memoryStatus = cudaMemGetInfo(&freeBytes, &totalBytes);
            if (memoryStatus == cudaSuccess)
            {
                result.totalBytes = totalBytes;
                if (freeBytes < result.minimumFreeBytes)
                {
                    result.minimumFreeBytes = freeBytes;
                }
            }
            else
            {
                result.error = "cudaMemGetInfo failed during phase: " +
                    std::string(cudaGetErrorString(memoryStatus));
            }

            const std::chrono::duration<double> elapsed =
                std::chrono::steady_clock::now() - startTime;
            if (elapsed.count() >= static_cast<double>(nextHeartbeatSeconds))
            {
                std::ostringstream stream;
                stream << "heartbeat phase=" << phase
                       << " elapsed_s=" << std::fixed << std::setprecision(1)
                       << elapsed.count()
                       << " peak_device_used_bytes="
                       << (result.totalBytes - result.minimumFreeBytes)
                       << " peak_phase_delta_bytes="
                       << (result.baselineFreeBytes - result.minimumFreeBytes);
                log.Write(stream.str());
                nextHeartbeatSeconds += HEARTBEAT_SECONDS;
            }

            std::this_thread::sleep_for(
                std::chrono::milliseconds(VRAM_SAMPLE_MILLISECONDS));
        }
    }

private:
    int deviceIndex;
    std::string phase;
    RunLog& log;
    std::atomic<bool> running{false};
    std::thread worker;
    std::chrono::steady_clock::time_point startTime;
    VramResult result;
};

Options ParseOptions(int argc, char** argv)
{
    Options options;
    for (int index = 1; index < argc; ++index)
    {
        const std::string argument = argv[index];
        if (argument == "--device" && index + 1 < argc)
        {
            options.deviceIndex = std::stoi(argv[++index]);
        }
        else if (argument == "--layers" && index + 1 < argc)
        {
            options.layerCount = std::stoi(argv[++index]);
        }
        else if (argument == "--sequence" && index + 1 < argc)
        {
            options.sequenceLength = std::stoi(argv[++index]);
        }
        else if (argument == "--time-box-minutes" && index + 1 < argc)
        {
            options.timeBoxMinutes = std::stoi(argv[++index]);
        }
        else if (argument == "--stage" && index + 1 < argc)
        {
            options.stage = argv[++index];
        }
        else if (argument == "--log-file" && index + 1 < argc)
        {
            options.logFile = argv[++index];
        }
        else if (argument == "--describe")
        {
            options.describeOnly = true;
        }
        else if (argument == "--use-flash-attention")
        {
            options.useFlashAttention = true;
        }
        else if (argument == "--forward-only")
        {
            options.forwardOnly = true;
        }
        else
        {
            throw std::runtime_error("unknown or incomplete argument: " + argument);
        }
    }

    if (options.describeOnly)
    {
        return options;
    }
    if (options.deviceIndex < 0 || options.layerCount <= 0 ||
        options.sequenceLength < 2 || options.timeBoxMinutes <= 0 ||
        options.stage.empty() || options.logFile.empty())
    {
        throw std::runtime_error(
            "required: --device N --layers N --sequence N --time-box-minutes N "
            "--stage NAME --log-file PATH");
    }
    return options;
}

void PrintDescription()
{
    std::cout << "transformer_production_baseline"
              << " expected_commit=" << EXPECTED_COMMIT
              << " vocab=" << VOCAB_SIZE
              << " d_model=" << MODEL_DIMENSION
              << " d_ff=" << FF_DIMENSION
              << " heads=" << HEAD_COUNT
              << " head_dim=" << HEAD_DIMENSION
              << " precision=fp32"
              << " batch=1"
              << " path=CudaDenseTransformerReference"
              << std::endl;
}

void FillLayer(CudaDenseTransformerLayer& layer)
{
    const size_t matrixCount =
        static_cast<size_t>(MODEL_DIMENSION) * MODEL_DIMENSION;
    const size_t upCount =
        static_cast<size_t>(MODEL_DIMENSION) * FF_DIMENSION;
    const size_t downCount =
        static_cast<size_t>(FF_DIMENSION) * MODEL_DIMENSION;

    layer.attentionNormGain.assign(static_cast<size_t>(MODEL_DIMENSION), 1.0f);
    layer.wq.assign(matrixCount, 1.0e-4f);
    layer.wk.assign(matrixCount, 1.0e-4f);
    layer.wv.assign(matrixCount, 1.0e-4f);
    layer.wo.assign(matrixCount, 1.0e-4f);
    layer.ffnNormGain.assign(static_cast<size_t>(MODEL_DIMENSION), 1.0f);
    layer.wUp.assign(upCount, 1.0e-4f);
    layer.bUp.assign(static_cast<size_t>(FF_DIMENSION), 0.0f);
    layer.wDown.assign(downCount, 1.0e-4f);
    layer.bDown.assign(static_cast<size_t>(MODEL_DIMENSION), 0.0f);
}

CudaDenseTransformerModel MakeModel(int layerCount)
{
    CudaDenseTransformerModel model;
    model.vocabSize = VOCAB_SIZE;
    model.modelDimension = MODEL_DIMENSION;
    model.layerCount = layerCount;
    model.ffDimension = FF_DIMENSION;
    model.headCount = HEAD_COUNT;
    model.rmsNormEpsilon = RMS_NORM_EPSILON;
    model.tokenEmbedding.assign(
        static_cast<size_t>(VOCAB_SIZE) * MODEL_DIMENSION,
        1.0e-3f);
    model.finalNormGain.assign(static_cast<size_t>(MODEL_DIMENSION), 1.0f);
    model.layers.resize(static_cast<size_t>(layerCount));
    for (CudaDenseTransformerLayer& layer : model.layers)
    {
        FillLayer(layer);
    }
    return model;
}

std::vector<int> MakeTokens(int sequenceLength)
{
    std::vector<int> tokens(static_cast<size_t>(sequenceLength), 0);
    for (int index = 0; index < sequenceLength; ++index)
    {
        tokens[static_cast<size_t>(index)] = (index * 7919 + 17) % VOCAB_SIZE;
    }
    return tokens;
}

std::string FormatVram(const VramResult& result)
{
    std::ostringstream stream;
    stream << "vram_available=" << (result.available ? "true" : "false")
           << " total_vram_bytes=" << result.totalBytes
           << " baseline_free_bytes=" << result.baselineFreeBytes
           << " minimum_free_bytes=" << result.minimumFreeBytes
           << " peak_device_used_bytes=" << result.peakUsedBytes
           << " peak_phase_delta_bytes=" << result.peakDeltaBytes;
    if (!result.error.empty())
    {
        stream << " vram_monitor_error=\"" << result.error << "\"";
    }
    return stream.str();
}

int Run(const Options& options)
{
    RunLog log(options.logFile);
    log.Write(
        "baseline_start expected_commit=" + std::string(EXPECTED_COMMIT) +
        " stage=" + options.stage);

    int deviceCount = 0;
    const cudaError_t countStatus = cudaGetDeviceCount(&deviceCount);
    if (countStatus != cudaSuccess)
    {
        log.Write(
            "stage_result status=CUDA_ERROR error=\"" +
            std::string(cudaGetErrorString(countStatus)) + "\"");
        return 3;
    }
    if (options.deviceIndex >= deviceCount)
    {
        log.Write("stage_result status=INVALID_DEVICE");
        return 3;
    }

    cudaDeviceProp properties{};
    const cudaError_t propertyStatus =
        cudaGetDeviceProperties(&properties, options.deviceIndex);
    if (propertyStatus != cudaSuccess)
    {
        log.Write(
            "stage_result status=CUDA_ERROR error=\"" +
            std::string(cudaGetErrorString(propertyStatus)) + "\"");
        return 3;
    }
    const cudaError_t selectStatus = cudaSetDevice(options.deviceIndex);
    if (selectStatus != cudaSuccess)
    {
        log.Write(
            "stage_result status=CUDA_ERROR error=\"" +
            std::string(cudaGetErrorString(selectStatus)) + "\"");
        return 3;
    }

    {
        std::ostringstream stream;
        stream << "device device_index=" << options.deviceIndex
               << " device_name=\"" << properties.name << "\""
               << " compute_capability=" << properties.major << "."
               << properties.minor
               << " reported_total_global_memory_bytes="
               << properties.totalGlobalMem;
        log.Write(stream.str());
    }
    {
        std::ostringstream stream;
        stream << "stage_config stage=" << options.stage
               << " layers=" << options.layerCount
               << " sequence=" << options.sequenceLength
               << " vocab=" << VOCAB_SIZE
               << " d_model=" << MODEL_DIMENSION
               << " d_ff=" << FF_DIMENSION
               << " heads=" << HEAD_COUNT
               << " head_dim=" << HEAD_DIMENSION
               << " batch=1 precision=fp32"
               << " flash_attention="
               << (options.useFlashAttention ? "true" : "false")
               << " external_time_box_minutes=" << options.timeBoxMinutes;
        log.Write(stream.str());
    }

    log.Write("model_initialization_start");
    const std::chrono::steady_clock::time_point modelStart =
        std::chrono::steady_clock::now();
    CudaDenseTransformerModel model;
    std::vector<int> tokens;
    try
    {
        model = MakeModel(options.layerCount);
        tokens = MakeTokens(options.sequenceLength);
    }
    catch (const std::bad_alloc&)
    {
        log.Write("stage_result status=HOST_OOM phase=model_initialization");
        return 6;
    }
    const std::chrono::duration<double, std::milli> modelDuration =
        std::chrono::steady_clock::now() - modelStart;
    {
        std::ostringstream stream;
        stream << "model_initialization_complete wall_ms="
               << std::fixed << std::setprecision(3) << modelDuration.count();
        log.Write(stream.str());
    }

    double forwardWallMilliseconds = 0.0;
    float forwardKernelMilliseconds = 0.0f;
    VramResult forwardVram;
    CudaWholeModelForwardResult forward;
    {
        log.Write("forward_start");
        VramMonitor monitor(options.deviceIndex, "forward", log);
        monitor.Start();
        const std::chrono::steady_clock::time_point forwardStart =
            std::chrono::steady_clock::now();
        forward =
            CudaDenseTransformerReference::RunWholeModelForward(
                model,
                tokens,
                options.deviceIndex,
                options.useFlashAttention);
        const std::chrono::duration<double, std::milli> forwardDuration =
            std::chrono::steady_clock::now() - forwardStart;
        forwardWallMilliseconds = forwardDuration.count();
        forwardKernelMilliseconds = forward.elapsedMilliseconds;
        forwardVram = monitor.Stop();
        if (!forward.success)
        {
            std::ostringstream stream;
            stream << "forward_result status=FAIL wall_ms="
                   << std::fixed << std::setprecision(3)
                   << forwardWallMilliseconds
                   << " cuda_region_ms=" << forwardKernelMilliseconds
                   << " " << FormatVram(forwardVram)
                   << " error=\"" << forward.error << "\"";
            log.Write(stream.str());
            log.Write("stage_result status=FORWARD_FAILED");
            return 4;
        }

        std::ostringstream stream;
        stream << "forward_result status=PASS wall_ms="
               << std::fixed << std::setprecision(3)
               << forwardWallMilliseconds
               << " cuda_region_ms=" << forwardKernelMilliseconds
               << " loss=" << forward.loss
               << " trace_count=" << forward.traces.size()
               << " " << FormatVram(forwardVram);
        log.Write(stream.str());
    }

    if (options.forwardOnly)
    {
        const double tokensPerSecond =
            static_cast<double>(options.sequenceLength) /
            (forwardWallMilliseconds / 1000.0);
        std::ostringstream stream;
        stream << "stage_result status=PASS mode=forward_only"
               << " forward_wall_ms=" << std::fixed << std::setprecision(3)
               << forwardWallMilliseconds
               << " forward_cuda_region_ms=" << forwardKernelMilliseconds
               << " tokens_per_second=" << tokensPerSecond
               << " peak_device_used_bytes=" << forwardVram.peakUsedBytes
               << " peak_phase_delta_bytes=" << forwardVram.peakDeltaBytes;
        log.Write(stream.str());
        return 0;
    }

    double backwardWallMilliseconds = 0.0;
    float backwardKernelMilliseconds = 0.0f;
    VramResult backwardVram;
    size_t gradientCount = 0;
    {
        log.Write(options.useFlashAttention
            ? "backward_start note=reusing_prepared_flash_forward_traces"
            : "backward_start note=backward_api_repeats_whole_forward_as_prerequisite");
        VramMonitor monitor(options.deviceIndex, "backward", log);
        monitor.Start();
        const std::chrono::steady_clock::time_point backwardStart =
            std::chrono::steady_clock::now();
        const CudaTransformerBackwardResult backward =
            CudaDenseTransformerReference::RunWholeModelBackward(
                model,
                tokens,
                options.deviceIndex,
                options.useFlashAttention,
                options.useFlashAttention ? &forward : nullptr);
        const std::chrono::duration<double, std::milli> backwardDuration =
            std::chrono::steady_clock::now() - backwardStart;
        backwardWallMilliseconds = backwardDuration.count();
        backwardKernelMilliseconds = backward.elapsedMilliseconds;
        gradientCount = backward.gradients.size();
        backwardVram = monitor.Stop();
        if (!backward.success)
        {
            std::ostringstream stream;
            stream << "backward_result status=FAIL wall_ms="
                   << std::fixed << std::setprecision(3)
                   << backwardWallMilliseconds
                   << " cuda_region_ms=" << backwardKernelMilliseconds
                   << " " << FormatVram(backwardVram)
                   << " error=\"" << backward.error << "\"";
            log.Write(stream.str());
            log.Write("stage_result status=BACKWARD_FAILED");
            return 5;
        }

        std::ostringstream stream;
        stream << "backward_result status=PASS wall_ms="
               << std::fixed << std::setprecision(3)
               << backwardWallMilliseconds
               << " cuda_region_ms=" << backwardKernelMilliseconds
               << " gradient_count=" << gradientCount
               << " used_prepared_forward="
               << (backward.usedPreparedForward ? "true" : "false")
               << " " << FormatVram(backwardVram);
        log.Write(stream.str());
        for (const auto& timing : backward.timingMilliseconds)
        {
            std::ostringstream timingStream;
            timingStream << "backward_timing category=" << timing.first
                         << " cuda_ms=" << std::fixed << std::setprecision(3)
                         << timing.second;
            log.Write(timingStream.str());
        }
    }

    const double stepWallMilliseconds = backwardWallMilliseconds;
    const double tokensPerSecond =
        static_cast<double>(options.sequenceLength) /
        (stepWallMilliseconds / 1000.0);
    const size_t peakVramBytes =
        forwardVram.peakUsedBytes > backwardVram.peakUsedBytes
        ? forwardVram.peakUsedBytes
        : backwardVram.peakUsedBytes;
    const size_t peakPhaseDeltaBytes =
        forwardVram.peakDeltaBytes > backwardVram.peakDeltaBytes
        ? forwardVram.peakDeltaBytes
        : backwardVram.peakDeltaBytes;
    {
        std::ostringstream stream;
        stream << "stage_result status=PASS"
               << " forward_wall_ms=" << std::fixed << std::setprecision(3)
               << forwardWallMilliseconds
               << " backward_api_wall_ms=" << backwardWallMilliseconds
               << " backward_cuda_region_ms=" << backwardKernelMilliseconds
               << " representative_step_wall_ms=" << stepWallMilliseconds
               << " tokens_per_second=" << tokensPerSecond
               << " peak_device_used_bytes=" << peakVramBytes
               << " peak_phase_delta_bytes=" << peakPhaseDeltaBytes
               << (options.useFlashAttention
                    ? " note=representative_step_reuses_external_flash_forward"
                    : " note=representative_step_is_backward_api_including_internal_forward");
        log.Write(stream.str());
    }
    return 0;
}

} // namespace

int main(int argc, char** argv)
{
    try
    {
        const Options options = ParseOptions(argc, argv);
        if (options.describeOnly)
        {
            PrintDescription();
            return 0;
        }
        return Run(options);
    }
    catch (const std::exception& error)
    {
        std::cerr << "transformer_production_baseline error: "
                  << error.what() << std::endl;
        return 2;
    }
}
