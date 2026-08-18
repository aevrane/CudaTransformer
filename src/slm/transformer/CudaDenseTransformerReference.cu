#include "slm/transformer/CudaDenseTransformerReference.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

namespace Mina::Slm::Transformer
{
namespace
{

constexpr int THREAD_COUNT = 256;
constexpr int FLASH_QUERY_TILE = 32;
constexpr int FLASH_KEY_TILE = 32;
constexpr int FLASH_WARPS_PER_BLOCK = 8;
constexpr int FLASH_MAX_HEAD_DIMENSION = 64;

__device__ float WarpReduceSum(float value)
{
    for (int offset = 16; offset > 0; offset /= 2)
    {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    return __shfl_sync(0xffffffffu, value, 0);
}

__device__ float WarpReduceMaximum(float value)
{
    for (int offset = 16; offset > 0; offset /= 2)
    {
        value = fmaxf(value, __shfl_down_sync(0xffffffffu, value, offset));
    }
    return __shfl_sync(0xffffffffu, value, 0);
}

const char* CublasStatusName(cublasStatus_t status)
{
    switch (status)
    {
        case CUBLAS_STATUS_SUCCESS: return "success";
        case CUBLAS_STATUS_NOT_INITIALIZED: return "not initialized";
        case CUBLAS_STATUS_ALLOC_FAILED: return "allocation failed";
        case CUBLAS_STATUS_INVALID_VALUE: return "invalid value";
        case CUBLAS_STATUS_ARCH_MISMATCH: return "architecture mismatch";
        case CUBLAS_STATUS_MAPPING_ERROR: return "mapping error";
        case CUBLAS_STATUS_EXECUTION_FAILED: return "execution failed";
        case CUBLAS_STATUS_INTERNAL_ERROR: return "internal error";
        case CUBLAS_STATUS_NOT_SUPPORTED: return "not supported";
        default: return "unknown error";
    }
}

class ReusableCublasHandle
{
public:
    ~ReusableCublasHandle()
    {
        if (handle != nullptr)
        {
            cublasDestroy(handle);
        }
    }

    ReusableCublasHandle(const ReusableCublasHandle&) = delete;
    ReusableCublasHandle& operator=(const ReusableCublasHandle&) = delete;

    static ReusableCublasHandle& Instance()
    {
        static thread_local ReusableCublasHandle instance;
        return instance;
    }

    bool Get(cublasHandle_t& output, std::string& error)
    {
        int selectedDevice = -1;
        const cudaError_t deviceStatus = cudaGetDevice(&selectedDevice);
        if (deviceStatus != cudaSuccess)
        {
            error = "cudaGetDevice for cuBLAS failed: " +
                std::string(cudaGetErrorString(deviceStatus));
            return false;
        }
        if (handle != nullptr && deviceIndex != selectedDevice)
        {
            cublasDestroy(handle);
            handle = nullptr;
            deviceIndex = -1;
        }
        if (handle == nullptr)
        {
            cublasStatus_t status = cublasCreate(&handle);
            if (status != CUBLAS_STATUS_SUCCESS)
            {
                error = "cublasCreate failed: " + std::string(CublasStatusName(status));
                handle = nullptr;
                return false;
            }
            status = cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH);
            if (status != CUBLAS_STATUS_SUCCESS)
            {
                error = "cublasSetMathMode failed: " +
                    std::string(CublasStatusName(status));
                cublasDestroy(handle);
                handle = nullptr;
                return false;
            }
            deviceIndex = selectedDevice;
        }
        output = handle;
        return true;
    }

private:
    ReusableCublasHandle() = default;

    cublasHandle_t handle = nullptr;
    int deviceIndex = -1;
};

class CudaEventAccumulator
{
public:
    ~CudaEventAccumulator()
    {
        if (start != nullptr)
        {
            cudaEventDestroy(start);
        }
        if (stop != nullptr)
        {
            cudaEventDestroy(stop);
        }
    }

    CudaEventAccumulator(const CudaEventAccumulator&) = delete;
    CudaEventAccumulator& operator=(const CudaEventAccumulator&) = delete;

    bool Begin(std::string& error)
    {
        if (start == nullptr &&
            (cudaEventCreate(&start) != cudaSuccess ||
                cudaEventCreate(&stop) != cudaSuccess))
        {
            error = "failed to create CUDA breakdown timing events";
            return false;
        }
        const cudaError_t status = cudaEventRecord(start);
        if (status != cudaSuccess)
        {
            error = "failed to start CUDA breakdown timing: " +
                std::string(cudaGetErrorString(status));
            return false;
        }
        return true;
    }

    bool End(float& accumulatedMilliseconds, std::string& error)
    {
        cudaError_t status = cudaEventRecord(stop);
        if (status == cudaSuccess)
        {
            status = cudaEventSynchronize(stop);
        }
        float elapsedMilliseconds = 0.0f;
        if (status == cudaSuccess)
        {
            status = cudaEventElapsedTime(&elapsedMilliseconds, start, stop);
        }
        if (status != cudaSuccess)
        {
            error = "failed to finish CUDA breakdown timing: " +
                std::string(cudaGetErrorString(status));
            return false;
        }
        accumulatedMilliseconds += elapsedMilliseconds;
        return true;
    }

private:
    CudaEventAccumulator() = default;

public:
    static CudaEventAccumulator Create()
    {
        return CudaEventAccumulator();
    }

private:
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
};

bool RunRowMajorGemm(
    cublasHandle_t handle,
    const float* left,
    const float* right,
    float* output,
    int rows,
    int columns,
    int reduction,
    bool transposeLeft,
    bool transposeRight,
    float alpha,
    float beta,
    std::string& error)
{
    const cublasOperation_t rightOperation =
        transposeRight ? CUBLAS_OP_T : CUBLAS_OP_N;
    const cublasOperation_t leftOperation =
        transposeLeft ? CUBLAS_OP_T : CUBLAS_OP_N;
    const int rightLeadingDimension = transposeRight ? reduction : columns;
    const int leftLeadingDimension = transposeLeft ? rows : reduction;
    const cublasStatus_t status = cublasSgemm(
        handle,
        rightOperation,
        leftOperation,
        columns,
        rows,
        reduction,
        &alpha,
        right,
        rightLeadingDimension,
        left,
        leftLeadingDimension,
        &beta,
        output,
        columns);
    if (status != CUBLAS_STATUS_SUCCESS)
    {
        error = "cublasSgemm failed: " + std::string(CublasStatusName(status));
        return false;
    }
    return true;
}

bool RunAttentionScoreGemm(
    cublasHandle_t handle,
    const float* leftHeads,
    const float* rightHeads,
    float* outputHeads,
    int sequenceLength,
    int modelDimension,
    int headCount,
    float alpha,
    std::string& error)
{
    const int headDimension = modelDimension / headCount;
    const float beta = 0.0f;
    const cublasStatus_t status = cublasSgemmStridedBatched(
        handle,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        sequenceLength,
        sequenceLength,
        headDimension,
        &alpha,
        rightHeads,
        modelDimension,
        headDimension,
        leftHeads,
        modelDimension,
        headDimension,
        &beta,
        outputHeads,
        sequenceLength * headCount,
        sequenceLength,
        headCount);
    if (status != CUBLAS_STATUS_SUCCESS)
    {
        error = "attention score cublasSgemmStridedBatched failed: " +
            std::string(CublasStatusName(status));
        return false;
    }
    return true;
}

bool RunAttentionContextGemm(
    cublasHandle_t handle,
    const float* probabilities,
    const float* values,
    float* context,
    int sequenceLength,
    int modelDimension,
    int headCount,
    std::string& error)
{
    const int headDimension = modelDimension / headCount;
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const cublasStatus_t status = cublasSgemmStridedBatched(
        handle,
        CUBLAS_OP_N,
        CUBLAS_OP_N,
        headDimension,
        sequenceLength,
        sequenceLength,
        &alpha,
        values,
        modelDimension,
        headDimension,
        probabilities,
        sequenceLength * headCount,
        sequenceLength,
        &beta,
        context,
        modelDimension,
        headDimension,
        headCount);
    if (status != CUBLAS_STATUS_SUCCESS)
    {
        error = "attention context cublasSgemmStridedBatched failed: " +
            std::string(CublasStatusName(status));
        return false;
    }
    return true;
}

class DeviceFloatBuffer
{
public:
    DeviceFloatBuffer() = default;

    ~DeviceFloatBuffer()
    {
        if (data != nullptr)
        {
            cudaFree(data);
        }
    }

    DeviceFloatBuffer(const DeviceFloatBuffer&) = delete;
    DeviceFloatBuffer& operator=(const DeviceFloatBuffer&) = delete;

public:
    bool Allocate(size_t elementCount, std::string& error)
    {
        count = elementCount;
        const cudaError_t status = cudaMalloc(&data, count * sizeof(float));
        if (status != cudaSuccess)
        {
            error = "cudaMalloc failed: " + std::string(cudaGetErrorString(status));
            data = nullptr;
            count = 0;
            return false;
        }
        return true;
    }

    bool Upload(const std::vector<float>& values, std::string& error)
    {
        if (values.size() != count)
        {
            error = "device upload size mismatch";
            return false;
        }
        const cudaError_t status = cudaMemcpy(
            data,
            values.data(),
            count * sizeof(float),
            cudaMemcpyHostToDevice);
        if (status != cudaSuccess)
        {
            error = "cudaMemcpy host-to-device failed: " +
                std::string(cudaGetErrorString(status));
            return false;
        }
        return true;
    }

    bool Download(std::vector<float>& values, std::string& error) const
    {
        values.assign(count, 0.0f);
        const cudaError_t status = cudaMemcpy(
            values.data(),
            data,
            count * sizeof(float),
            cudaMemcpyDeviceToHost);
        if (status != cudaSuccess)
        {
            error = "cudaMemcpy device-to-host failed: " +
                std::string(cudaGetErrorString(status));
            return false;
        }
        return true;
    }

    bool Zero(std::string& error)
    {
        const cudaError_t status = cudaMemset(data, 0, count * sizeof(float));
        if (status != cudaSuccess)
        {
            error = "cudaMemset failed: " + std::string(cudaGetErrorString(status));
            return false;
        }
        return true;
    }

public:
    float* data = nullptr;
    size_t count = 0;
};

class DeviceIntBuffer
{
public:
    DeviceIntBuffer() = default;

    ~DeviceIntBuffer()
    {
        if (data != nullptr)
        {
            cudaFree(data);
        }
    }

    DeviceIntBuffer(const DeviceIntBuffer&) = delete;
    DeviceIntBuffer& operator=(const DeviceIntBuffer&) = delete;

public:
    bool Allocate(size_t elementCount, std::string& error)
    {
        count = elementCount;
        const cudaError_t status = cudaMalloc(&data, count * sizeof(int));
        if (status != cudaSuccess)
        {
            error = "cudaMalloc int failed: " + std::string(cudaGetErrorString(status));
            data = nullptr;
            count = 0;
            return false;
        }
        return true;
    }

    bool Upload(const std::vector<int>& values, std::string& error)
    {
        if (values.size() != count)
        {
            error = "device int upload size mismatch";
            return false;
        }
        const cudaError_t status = cudaMemcpy(
            data,
            values.data(),
            count * sizeof(int),
            cudaMemcpyHostToDevice);
        if (status != cudaSuccess)
        {
            error = "cudaMemcpy int host-to-device failed: " +
                std::string(cudaGetErrorString(status));
            return false;
        }
        return true;
    }

public:
    int* data = nullptr;
    size_t count = 0;
};

bool SelectDevice(
    int deviceIndex,
    CudaTransformerTensorResult& result)
{
    int deviceCount = 0;
    cudaError_t status = cudaGetDeviceCount(&deviceCount);
    if (status != cudaSuccess)
    {
        result.error = "cudaGetDeviceCount failed: " +
            std::string(cudaGetErrorString(status));
        return false;
    }
    if (deviceIndex < 0 || deviceIndex >= deviceCount)
    {
        result.error = "requested CUDA device index is unavailable";
        return false;
    }

    cudaDeviceProp properties{};
    status = cudaGetDeviceProperties(&properties, deviceIndex);
    if (status != cudaSuccess)
    {
        result.error = "cudaGetDeviceProperties failed: " +
            std::string(cudaGetErrorString(status));
        return false;
    }
    status = cudaSetDevice(deviceIndex);
    if (status != cudaSuccess)
    {
        result.error = "cudaSetDevice failed: " +
            std::string(cudaGetErrorString(status));
        return false;
    }

    result.deviceIndex = deviceIndex;
    result.deviceName = properties.name;
    return true;
}

bool SelectDevice(
    int deviceIndex,
    CudaWholeModelForwardResult& result)
{
    int deviceCount = 0;
    cudaError_t status = cudaGetDeviceCount(&deviceCount);
    if (status != cudaSuccess)
    {
        result.error = "cudaGetDeviceCount failed: " +
            std::string(cudaGetErrorString(status));
        return false;
    }
    if (deviceIndex < 0 || deviceIndex >= deviceCount)
    {
        result.error = "requested CUDA device index is unavailable";
        return false;
    }

    cudaDeviceProp properties{};
    status = cudaGetDeviceProperties(&properties, deviceIndex);
    if (status != cudaSuccess)
    {
        result.error = "cudaGetDeviceProperties failed: " +
            std::string(cudaGetErrorString(status));
        return false;
    }
    status = cudaSetDevice(deviceIndex);
    if (status != cudaSuccess)
    {
        result.error = "cudaSetDevice failed: " +
            std::string(cudaGetErrorString(status));
        return false;
    }

    result.deviceIndex = deviceIndex;
    result.deviceName = properties.name;
    return true;
}

bool SelectDevice(
    int deviceIndex,
    CudaTransformerBackwardResult& result)
{
    int deviceCount = 0;
    cudaError_t status = cudaGetDeviceCount(&deviceCount);
    if (status != cudaSuccess)
    {
        result.error = "cudaGetDeviceCount failed: " +
            std::string(cudaGetErrorString(status));
        return false;
    }
    if (deviceIndex < 0 || deviceIndex >= deviceCount)
    {
        result.error = "requested CUDA device index is unavailable";
        return false;
    }

    cudaDeviceProp properties{};
    status = cudaGetDeviceProperties(&properties, deviceIndex);
    if (status != cudaSuccess)
    {
        result.error = "cudaGetDeviceProperties failed: " +
            std::string(cudaGetErrorString(status));
        return false;
    }
    status = cudaSetDevice(deviceIndex);
    if (status != cudaSuccess)
    {
        result.error = "cudaSetDevice failed: " +
            std::string(cudaGetErrorString(status));
        return false;
    }

    result.deviceIndex = deviceIndex;
    result.deviceName = properties.name;
    return true;
}

bool FinishTimedKernel(
    cudaEvent_t start,
    cudaEvent_t stop,
    CudaTransformerTensorResult& result)
{
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess)
    {
        result.error = "CUDA kernel launch failed: " +
            std::string(cudaGetErrorString(status));
        return false;
    }
    status = cudaEventRecord(stop);
    if (status != cudaSuccess)
    {
        result.error = "cudaEventRecord(stop) failed: " +
            std::string(cudaGetErrorString(status));
        return false;
    }
    status = cudaEventSynchronize(stop);
    if (status != cudaSuccess)
    {
        result.error = "CUDA kernel execution failed: " +
            std::string(cudaGetErrorString(status));
        return false;
    }
    status = cudaEventElapsedTime(&result.elapsedMilliseconds, start, stop);
    if (status != cudaSuccess)
    {
        result.error = "cudaEventElapsedTime failed: " +
            std::string(cudaGetErrorString(status));
        return false;
    }
    return true;
}

__global__ void RmsNormForwardKernel(
    const float* input,
    const float* gain,
    float* output,
    int rowCount,
    int width,
    float epsilon)
{
    const int flatIndex = blockIdx.x * blockDim.x + threadIdx.x;
    const int elementCount = rowCount * width;
    if (flatIndex >= elementCount)
    {
        return;
    }

    const int row = flatIndex / width;
    const int column = flatIndex % width;
    float sumSquares = 0.0f;
    for (int index = 0; index < width; ++index)
    {
        const float value = input[row * width + index];
        sumSquares = fmaf(value, value, sumSquares);
    }
    const float inverseRms = rsqrtf(sumSquares / static_cast<float>(width) + epsilon);
    output[flatIndex] = input[flatIndex] * inverseRms * gain[column];
}

__global__ void RmsNormBackwardKernel(
    const float* input,
    const float* gain,
    const float* upstream,
    float* inputGradient,
    float* gainGradient,
    int rowCount,
    int width,
    float epsilon)
{
    const int row = static_cast<int>(blockIdx.x);
    const int thread = static_cast<int>(threadIdx.x);
    if (row >= rowCount)
    {
        return;
    }

    __shared__ float sumSquaresReduction[THREAD_COUNT];
    __shared__ float weightedDotReduction[THREAD_COUNT];
    __shared__ float inverseRms;
    __shared__ float coupling;

    float sumSquares = 0.0f;
    float weightedDot = 0.0f;
    for (int column = thread; column < width; column += blockDim.x)
    {
        const int index = row * width + column;
        sumSquares = fmaf(input[index], input[index], sumSquares);
        weightedDot = fmaf(
            upstream[index] * gain[column],
            input[index],
            weightedDot);
    }
    sumSquaresReduction[thread] = sumSquares;
    weightedDotReduction[thread] = weightedDot;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2)
    {
        if (thread < stride)
        {
            sumSquaresReduction[thread] += sumSquaresReduction[thread + stride];
            weightedDotReduction[thread] += weightedDotReduction[thread + stride];
        }
        __syncthreads();
    }

    if (thread == 0)
    {
        inverseRms = rsqrtf(
            sumSquaresReduction[0] / static_cast<float>(width) + epsilon);
        coupling = weightedDotReduction[0] * inverseRms * inverseRms * inverseRms /
            static_cast<float>(width);
    }
    __syncthreads();

    for (int column = thread; column < width; column += blockDim.x)
    {
        const int index = row * width + column;
        inputGradient[index] = upstream[index] * gain[column] * inverseRms -
            input[index] * coupling;
    }

    const int gainTileCount = (width + blockDim.x - 1) / blockDim.x;
    const int gainWorkerCount = min(rowCount, gainTileCount);
    if (row >= gainWorkerCount)
    {
        return;
    }

    for (int tile = row; tile < gainTileCount; tile += gainWorkerCount)
    {
        const int column = tile * blockDim.x + thread;
        if (column < width)
        {
            gainGradient[column] = 0.0f;
        }
    }
    __syncthreads();

    for (int gradientRow = 0; gradientRow < rowCount; ++gradientRow)
    {
        float gradientSumSquares = 0.0f;
        for (int column = thread; column < width; column += blockDim.x)
        {
            const float value = input[gradientRow * width + column];
            gradientSumSquares = fmaf(value, value, gradientSumSquares);
        }
        sumSquaresReduction[thread] = gradientSumSquares;
        __syncthreads();

        for (int stride = blockDim.x / 2; stride > 0; stride /= 2)
        {
            if (thread < stride)
            {
                sumSquaresReduction[thread] += sumSquaresReduction[thread + stride];
            }
            __syncthreads();
        }

        if (thread == 0)
        {
            inverseRms = rsqrtf(
                sumSquaresReduction[0] / static_cast<float>(width) + epsilon);
        }
        __syncthreads();

        for (int tile = row; tile < gainTileCount; tile += gainWorkerCount)
        {
            const int column = tile * blockDim.x + thread;
            if (column < width)
            {
                const int index = gradientRow * width + column;
                gainGradient[column] = fmaf(
                    upstream[index],
                    input[index] * inverseRms,
                    gainGradient[column]);
            }
        }
        __syncthreads();
    }
}

__global__ void RopeForwardKernel(
    const float* input,
    float* output,
    int headCount,
    int headDimension,
    int position)
{
    const int pairsPerHead = headDimension / 2;
    const int pairIndex = blockIdx.x * blockDim.x + threadIdx.x;
    const int pairCount = headCount * pairsPerHead;
    if (pairIndex >= pairCount)
    {
        return;
    }

    const int head = pairIndex / pairsPerHead;
    const int pairInHead = pairIndex % pairsPerHead;
    const int dimension = pairInHead * 2;
    const int base = head * headDimension + dimension;
    const float theta = powf(
        10000.0f,
        -static_cast<float>(dimension) / static_cast<float>(headDimension));
    const float angle = static_cast<float>(position) * theta;
    const float cosine = cosf(angle);
    const float sine = sinf(angle);
    const float first = input[base];
    const float second = input[base + 1];
    output[base] = first * cosine - second * sine;
    output[base + 1] = first * sine + second * cosine;
}

__global__ void RopeBackwardKernel(
    const float* upstream,
    float* inputGradient,
    int headCount,
    int headDimension,
    int position)
{
    const int pairsPerHead = headDimension / 2;
    const int pairIndex = blockIdx.x * blockDim.x + threadIdx.x;
    const int pairCount = headCount * pairsPerHead;
    if (pairIndex >= pairCount)
    {
        return;
    }

    const int head = pairIndex / pairsPerHead;
    const int pairInHead = pairIndex % pairsPerHead;
    const int dimension = pairInHead * 2;
    const int base = head * headDimension + dimension;
    const float theta = powf(
        10000.0f,
        -static_cast<float>(dimension) / static_cast<float>(headDimension));
    const float angle = static_cast<float>(position) * theta;
    const float cosine = cosf(angle);
    const float sine = sinf(angle);
    const float first = upstream[base];
    const float second = upstream[base + 1];
    inputGradient[base] = first * cosine + second * sine;
    inputGradient[base + 1] = -first * sine + second * cosine;
}

__global__ void RopeSequenceInPlaceKernel(
    float* values,
    int sequenceLength,
    int headCount,
    int headDimension)
{
    const int pairsPerHead = headDimension / 2;
    const int pairIndex = blockIdx.x * blockDim.x + threadIdx.x;
    const int pairsPerToken = headCount * pairsPerHead;
    const int pairCount = sequenceLength * pairsPerToken;
    if (pairIndex >= pairCount)
    {
        return;
    }

    const int token = pairIndex / pairsPerToken;
    const int tokenPair = pairIndex % pairsPerToken;
    const int head = tokenPair / pairsPerHead;
    const int pairInHead = tokenPair % pairsPerHead;
    const int dimension = pairInHead * 2;
    const int modelDimension = headCount * headDimension;
    const int base = token * modelDimension + head * headDimension + dimension;
    const float theta = powf(
        10000.0f,
        -static_cast<float>(dimension) / static_cast<float>(headDimension));
    const float angle = static_cast<float>(token) * theta;
    const float cosine = cosf(angle);
    const float sine = sinf(angle);
    const float first = values[base];
    const float second = values[base + 1];
    values[base] = first * cosine - second * sine;
    values[base + 1] = first * sine + second * cosine;
}

__global__ void RopeSequenceBackwardInPlaceKernel(
    float* values,
    int sequenceLength,
    int headCount,
    int headDimension)
{
    const int pairsPerHead = headDimension / 2;
    const int pairIndex = blockIdx.x * blockDim.x + threadIdx.x;
    const int pairsPerToken = headCount * pairsPerHead;
    const int pairCount = sequenceLength * pairsPerToken;
    if (pairIndex >= pairCount)
    {
        return;
    }
    const int token = pairIndex / pairsPerToken;
    const int tokenPair = pairIndex % pairsPerToken;
    const int head = tokenPair / pairsPerHead;
    const int dimension = (tokenPair % pairsPerHead) * 2;
    const int base = token * headCount * headDimension +
        head * headDimension + dimension;
    const float theta = powf(
        10000.0f,
        -static_cast<float>(dimension) / static_cast<float>(headDimension));
    const float angle = static_cast<float>(token) * theta;
    const float cosine = cosf(angle);
    const float sine = sinf(angle);
    const float first = values[base];
    const float second = values[base + 1];
    values[base] = first * cosine + second * sine;
    values[base + 1] = -first * sine + second * cosine;
}

__global__ void CrossEntropyForwardKernel(
    const float* logits,
    float* loss,
    int vocabSize,
    int targetToken)
{
    if (blockIdx.x != 0 || threadIdx.x != 0)
    {
        return;
    }

    float maxLogit = -FLT_MAX;
    for (int token = 0; token < vocabSize; ++token)
    {
        maxLogit = fmaxf(maxLogit, logits[token]);
    }
    float denominator = 0.0f;
    for (int token = 0; token < vocabSize; ++token)
    {
        denominator += expf(logits[token] - maxLogit);
    }
    loss[0] = logf(denominator) + maxLogit - logits[targetToken];
}

__global__ void CrossEntropyBackwardKernel(
    const float* logits,
    float* logitsGradient,
    int vocabSize,
    int targetToken)
{
    if (blockIdx.x != 0 || threadIdx.x != 0)
    {
        return;
    }
    float maxLogit = -FLT_MAX;
    for (int token = 0; token < vocabSize; ++token)
    {
        maxLogit = fmaxf(maxLogit, logits[token]);
    }
    float denominator = 0.0f;
    for (int token = 0; token < vocabSize; ++token)
    {
        denominator += expf(logits[token] - maxLogit);
    }
    for (int token = 0; token < vocabSize; ++token)
    {
        logitsGradient[token] = expf(logits[token] - maxLogit) / denominator;
    }
    logitsGradient[targetToken] -= 1.0f;
}

__global__ void EmbeddingLookupKernel(
    const float* embedding,
    const int* tokens,
    float* output,
    int tokenCount,
    int modelDimension)
{
    const int flatIndex = blockIdx.x * blockDim.x + threadIdx.x;
    const int elementCount = tokenCount * modelDimension;
    if (flatIndex >= elementCount)
    {
        return;
    }
    const int tokenIndex = flatIndex / modelDimension;
    const int dimension = flatIndex % modelDimension;
    output[flatIndex] = embedding[tokens[tokenIndex] * modelDimension + dimension];
}

__global__ void AddInPlaceKernel(float* destination, const float* delta, int elementCount)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < elementCount)
    {
        destination[index] += delta[index];
    }
}

__global__ void CausalSoftmaxInPlaceKernel(
    float* scores,
    int sequenceLength,
    int headCount)
{
    const int rowHead = blockIdx.x * blockDim.x + threadIdx.x;
    if (rowHead >= sequenceLength * headCount)
    {
        return;
    }
    const int token = rowHead / headCount;
    const int head = rowHead % headCount;
    float* row = scores + (token * headCount + head) * sequenceLength;
    float maximum = -FLT_MAX;
    for (int source = 0; source <= token; ++source)
    {
        maximum = fmaxf(maximum, row[source]);
    }
    float denominator = 0.0f;
    for (int source = 0; source <= token; ++source)
    {
        row[source] = expf(row[source] - maximum);
        denominator += row[source];
    }
    for (int source = 0; source <= token; ++source)
    {
        row[source] /= denominator;
    }
    for (int source = token + 1; source < sequenceLength; ++source)
    {
        row[source] = 0.0f;
    }
}

__global__ void FlashAttentionForwardKernel(
    const float* query,
    const float* key,
    const float* value,
    float* context,
    float* logSumExp,
    int sequenceLength,
    int modelDimension,
    int headCount,
    int headDimension)
{
    __shared__ float queryTile[FLASH_WARPS_PER_BLOCK][FLASH_MAX_HEAD_DIMENSION];
    __shared__ float keyTile[FLASH_KEY_TILE][FLASH_MAX_HEAD_DIMENSION];
    __shared__ float valueTile[FLASH_KEY_TILE][FLASH_MAX_HEAD_DIMENSION];
    __shared__ float scoreTile[FLASH_WARPS_PER_BLOCK][FLASH_KEY_TILE];

    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int secondDimension = lane + 32;
    const int head = blockIdx.y;
    const int queryTileStart = blockIdx.x * FLASH_QUERY_TILE;
    const float scale = rsqrtf(static_cast<float>(headDimension));

    for (int queryWave = 0; queryWave < FLASH_QUERY_TILE;
         queryWave += FLASH_WARPS_PER_BLOCK)
    {
        const int queryToken = queryTileStart + queryWave + warp;
        const bool activeQuery = queryToken < sequenceLength;
        for (int index = threadIdx.x;
             index < FLASH_WARPS_PER_BLOCK * headDimension;
             index += blockDim.x)
        {
            const int queryRow = index / headDimension;
            const int dimension = index % headDimension;
            const int token = queryTileStart + queryWave + queryRow;
            queryTile[queryRow][dimension] = token < sequenceLength
                ? query[token * modelDimension + head * headDimension + dimension]
                : 0.0f;
        }
        __syncthreads();

        float runningMaximum = -FLT_MAX;
        float runningSum = 0.0f;
        float outputFirst = 0.0f;
        float outputSecond = 0.0f;

        const int finalKeyTile = activeQuery
            ? (queryToken / FLASH_KEY_TILE) * FLASH_KEY_TILE
            : -1;
        for (int keyTileStart = 0;
             keyTileStart <= finalKeyTile;
             keyTileStart += FLASH_KEY_TILE)
        {
            for (int index = threadIdx.x;
                 index < FLASH_KEY_TILE * headDimension;
                 index += blockDim.x)
            {
                const int keyRow = index / headDimension;
                const int dimension = index % headDimension;
                const int token = keyTileStart + keyRow;
                const int sourceIndex =
                    token * modelDimension + head * headDimension + dimension;
                keyTile[keyRow][dimension] = token < sequenceLength
                    ? key[sourceIndex]
                    : 0.0f;
                valueTile[keyRow][dimension] = token < sequenceLength
                    ? value[sourceIndex]
                    : 0.0f;
            }
            __syncthreads();

            if (activeQuery)
            {
                for (int keyOffset = 0; keyOffset < FLASH_KEY_TILE; ++keyOffset)
                {
                    float dot = 0.0f;
                    if (lane < headDimension)
                    {
                        dot = queryTile[warp][lane] * keyTile[keyOffset][lane];
                    }
                    if (secondDimension < headDimension)
                    {
                        dot = fmaf(
                            queryTile[warp][secondDimension],
                            keyTile[keyOffset][secondDimension],
                            dot);
                    }
                    dot = WarpReduceSum(dot);
                    if (lane == 0)
                    {
                        const int keyToken = keyTileStart + keyOffset;
                        scoreTile[warp][keyOffset] =
                            keyToken <= queryToken && keyToken < sequenceLength
                            ? dot * scale
                            : -FLT_MAX;
                    }
                }
                __syncwarp();

                const int laneKeyToken = keyTileStart + lane;
                const bool laneKeyActive =
                    laneKeyToken <= queryToken && laneKeyToken < sequenceLength;
                const float laneScore = laneKeyActive
                    ? scoreTile[warp][lane]
                    : -FLT_MAX;
                const float tileMaximum = WarpReduceMaximum(laneScore);
                const float newMaximum = fmaxf(runningMaximum, tileMaximum);
                const float previousScale = runningMaximum == -FLT_MAX
                    ? 0.0f
                    : expf(runningMaximum - newMaximum);
                const float laneExponential = laneKeyActive
                    ? expf(laneScore - newMaximum)
                    : 0.0f;
                const float tileSum = WarpReduceSum(laneExponential);

                outputFirst *= previousScale;
                outputSecond *= previousScale;
                if (lane < headDimension)
                {
                    for (int keyOffset = 0; keyOffset < FLASH_KEY_TILE; ++keyOffset)
                    {
                        const int keyToken = keyTileStart + keyOffset;
                        if (keyToken <= queryToken && keyToken < sequenceLength)
                        {
                            const float weight =
                                expf(scoreTile[warp][keyOffset] - newMaximum);
                            outputFirst = fmaf(
                                weight,
                                valueTile[keyOffset][lane],
                                outputFirst);
                            if (secondDimension < headDimension)
                            {
                                outputSecond = fmaf(
                                    weight,
                                    valueTile[keyOffset][secondDimension],
                                    outputSecond);
                            }
                        }
                    }
                }
                runningSum = previousScale * runningSum + tileSum;
                runningMaximum = newMaximum;
            }
            __syncthreads();
        }

        if (activeQuery && lane < headDimension)
        {
            const int outputBase =
                queryToken * modelDimension + head * headDimension;
            context[outputBase + lane] = outputFirst / runningSum;
            if (secondDimension < headDimension)
            {
                context[outputBase + secondDimension] = outputSecond / runningSum;
            }
            if (lane == 0)
            {
                logSumExp[queryToken * headCount + head] =
                    logf(runningSum) + runningMaximum;
            }
        }
        __syncthreads();
    }
}

__global__ void FlashAttentionBackwardQueryKernel(
    const float* query,
    const float* key,
    const float* value,
    const float* contextGradient,
    const float* logSumExp,
    float* context,
    float* softmaxDot,
    float* queryGradient,
    int sequenceLength,
    int modelDimension,
    int headCount,
    int headDimension)
{
    __shared__ float keyTile[FLASH_KEY_TILE][FLASH_MAX_HEAD_DIMENSION];
    __shared__ float valueTile[FLASH_KEY_TILE][FLASH_MAX_HEAD_DIMENSION];

    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int secondDimension = lane + 32;
    const int head = blockIdx.y;
    const int queryTileStart = blockIdx.x * FLASH_QUERY_TILE;
    const float scale = rsqrtf(static_cast<float>(headDimension));

    for (int queryWave = 0; queryWave < FLASH_QUERY_TILE;
         queryWave += FLASH_WARPS_PER_BLOCK)
    {
        const int queryToken = queryTileStart + queryWave + warp;
        const bool activeQuery = queryToken < sequenceLength;
        const int queryBase =
            queryToken * modelDimension + head * headDimension;
        const float queryFirst = activeQuery && lane < headDimension
            ? query[queryBase + lane]
            : 0.0f;
        const float querySecond = activeQuery && secondDimension < headDimension
            ? query[queryBase + secondDimension]
            : 0.0f;
        const float contextGradientFirst = activeQuery && lane < headDimension
            ? contextGradient[queryBase + lane]
            : 0.0f;
        const float contextGradientSecond =
            activeQuery && secondDimension < headDimension
            ? contextGradient[queryBase + secondDimension]
            : 0.0f;
        const float rowLogSumExp = activeQuery
            ? logSumExp[queryToken * headCount + head]
            : 0.0f;
        const int finalKeyTile = activeQuery
            ? (queryToken / FLASH_KEY_TILE) * FLASH_KEY_TILE
            : -1;

        float rowSoftmaxDot = 0.0f;
        float contextFirst = 0.0f;
        float contextSecond = 0.0f;
        for (int keyTileStart = 0;
             keyTileStart <= finalKeyTile;
             keyTileStart += FLASH_KEY_TILE)
        {
            for (int index = threadIdx.x;
                 index < FLASH_KEY_TILE * headDimension;
                 index += blockDim.x)
            {
                const int keyOffset = index / headDimension;
                const int dimension = index % headDimension;
                const int keyToken = keyTileStart + keyOffset;
                const int sourceIndex =
                    keyToken * modelDimension + head * headDimension + dimension;
                keyTile[keyOffset][dimension] = keyToken < sequenceLength
                    ? key[sourceIndex]
                    : 0.0f;
                valueTile[keyOffset][dimension] = keyToken < sequenceLength
                    ? value[sourceIndex]
                    : 0.0f;
            }
            __syncthreads();

            if (activeQuery)
            {
                for (int keyOffset = 0; keyOffset < FLASH_KEY_TILE; ++keyOffset)
                {
                    const int keyToken = keyTileStart + keyOffset;
                    if (keyToken <= queryToken && keyToken < sequenceLength)
                    {
                        float score = lane < headDimension
                            ? queryFirst * keyTile[keyOffset][lane]
                            : 0.0f;
                        float probabilityGradient = lane < headDimension
                            ? contextGradientFirst * valueTile[keyOffset][lane]
                            : 0.0f;
                        if (secondDimension < headDimension)
                        {
                            score = fmaf(
                                querySecond,
                                keyTile[keyOffset][secondDimension],
                                score);
                            probabilityGradient = fmaf(
                                contextGradientSecond,
                                valueTile[keyOffset][secondDimension],
                                probabilityGradient);
                        }
                        score = WarpReduceSum(score) * scale;
                        probabilityGradient = WarpReduceSum(probabilityGradient);
                        const float probability = expf(score - rowLogSumExp);
                        rowSoftmaxDot = fmaf(
                            probability,
                            probabilityGradient,
                            rowSoftmaxDot);
                        if (lane < headDimension)
                        {
                            contextFirst = fmaf(
                                probability,
                                valueTile[keyOffset][lane],
                                contextFirst);
                            if (secondDimension < headDimension)
                            {
                                contextSecond = fmaf(
                                    probability,
                                    valueTile[keyOffset][secondDimension],
                                    contextSecond);
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }

        if (activeQuery)
        {
            if (lane == 0)
            {
                softmaxDot[queryToken * headCount + head] = rowSoftmaxDot;
            }
            if (lane < headDimension)
            {
                context[queryBase + lane] = contextFirst;
                if (secondDimension < headDimension)
                {
                    context[queryBase + secondDimension] = contextSecond;
                }
            }
        }

        float queryGradientFirst = 0.0f;
        float queryGradientSecond = 0.0f;
        for (int keyTileStart = 0;
             keyTileStart <= finalKeyTile;
             keyTileStart += FLASH_KEY_TILE)
        {
            for (int index = threadIdx.x;
                 index < FLASH_KEY_TILE * headDimension;
                 index += blockDim.x)
            {
                const int keyOffset = index / headDimension;
                const int dimension = index % headDimension;
                const int keyToken = keyTileStart + keyOffset;
                const int sourceIndex =
                    keyToken * modelDimension + head * headDimension + dimension;
                keyTile[keyOffset][dimension] = keyToken < sequenceLength
                    ? key[sourceIndex]
                    : 0.0f;
                valueTile[keyOffset][dimension] = keyToken < sequenceLength
                    ? value[sourceIndex]
                    : 0.0f;
            }
            __syncthreads();

            if (activeQuery)
            {
                for (int keyOffset = 0; keyOffset < FLASH_KEY_TILE; ++keyOffset)
                {
                    const int keyToken = keyTileStart + keyOffset;
                    if (keyToken <= queryToken && keyToken < sequenceLength)
                    {
                        float score = lane < headDimension
                            ? queryFirst * keyTile[keyOffset][lane]
                            : 0.0f;
                        float probabilityGradient = lane < headDimension
                            ? contextGradientFirst * valueTile[keyOffset][lane]
                            : 0.0f;
                        if (secondDimension < headDimension)
                        {
                            score = fmaf(
                                querySecond,
                                keyTile[keyOffset][secondDimension],
                                score);
                            probabilityGradient = fmaf(
                                contextGradientSecond,
                                valueTile[keyOffset][secondDimension],
                                probabilityGradient);
                        }
                        score = WarpReduceSum(score) * scale;
                        probabilityGradient = WarpReduceSum(probabilityGradient);
                        const float probability = expf(score - rowLogSumExp);
                        const float scoreGradient = probability *
                            (probabilityGradient - rowSoftmaxDot) * scale;
                        if (lane < headDimension)
                        {
                            queryGradientFirst = fmaf(
                                scoreGradient,
                                keyTile[keyOffset][lane],
                                queryGradientFirst);
                            if (secondDimension < headDimension)
                            {
                                queryGradientSecond = fmaf(
                                    scoreGradient,
                                    keyTile[keyOffset][secondDimension],
                                    queryGradientSecond);
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }

        if (activeQuery && lane < headDimension)
        {
            queryGradient[queryBase + lane] = queryGradientFirst;
            if (secondDimension < headDimension)
            {
                queryGradient[queryBase + secondDimension] = queryGradientSecond;
            }
        }
        __syncthreads();
    }
}

__global__ void FlashAttentionBackwardKeyKernel(
    const float* query,
    const float* key,
    const float* value,
    const float* contextGradient,
    const float* logSumExp,
    const float* softmaxDot,
    float* keyGradient,
    float* valueGradient,
    int sequenceLength,
    int modelDimension,
    int headCount,
    int headDimension)
{
    __shared__ float queryTile[FLASH_QUERY_TILE][FLASH_MAX_HEAD_DIMENSION];
    __shared__ float contextGradientTile[FLASH_QUERY_TILE][FLASH_MAX_HEAD_DIMENSION];

    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int secondDimension = lane + 32;
    const int head = blockIdx.y;
    const int keyTileStart = blockIdx.x * FLASH_KEY_TILE;
    const float scale = rsqrtf(static_cast<float>(headDimension));

    for (int keyWave = 0; keyWave < FLASH_KEY_TILE;
         keyWave += FLASH_WARPS_PER_BLOCK)
    {
        const int keyToken = keyTileStart + keyWave + warp;
        const bool activeKey = keyToken < sequenceLength;
        const int keyBase = keyToken * modelDimension + head * headDimension;
        const float keyFirst = activeKey && lane < headDimension
            ? key[keyBase + lane]
            : 0.0f;
        const float keySecond = activeKey && secondDimension < headDimension
            ? key[keyBase + secondDimension]
            : 0.0f;
        const float valueFirst = activeKey && lane < headDimension
            ? value[keyBase + lane]
            : 0.0f;
        const float valueSecond = activeKey && secondDimension < headDimension
            ? value[keyBase + secondDimension]
            : 0.0f;
        float keyGradientFirst = 0.0f;
        float keyGradientSecond = 0.0f;
        float valueGradientFirst = 0.0f;
        float valueGradientSecond = 0.0f;

        const int firstQueryTile = activeKey
            ? (keyToken / FLASH_QUERY_TILE) * FLASH_QUERY_TILE
            : sequenceLength;
        for (int queryTileStart = firstQueryTile;
             queryTileStart < sequenceLength;
             queryTileStart += FLASH_QUERY_TILE)
        {
            for (int index = threadIdx.x;
                 index < FLASH_QUERY_TILE * headDimension;
                 index += blockDim.x)
            {
                const int queryOffset = index / headDimension;
                const int dimension = index % headDimension;
                const int queryToken = queryTileStart + queryOffset;
                const int sourceIndex =
                    queryToken * modelDimension + head * headDimension + dimension;
                queryTile[queryOffset][dimension] = queryToken < sequenceLength
                    ? query[sourceIndex]
                    : 0.0f;
                contextGradientTile[queryOffset][dimension] =
                    queryToken < sequenceLength
                    ? contextGradient[sourceIndex]
                    : 0.0f;
            }
            __syncthreads();

            if (activeKey)
            {
                for (int queryOffset = 0; queryOffset < FLASH_QUERY_TILE; ++queryOffset)
                {
                    const int queryToken = queryTileStart + queryOffset;
                    if (queryToken >= keyToken && queryToken < sequenceLength)
                    {
                        float score = lane < headDimension
                            ? queryTile[queryOffset][lane] * keyFirst
                            : 0.0f;
                        float probabilityGradient = lane < headDimension
                            ? contextGradientTile[queryOffset][lane] * valueFirst
                            : 0.0f;
                        if (secondDimension < headDimension)
                        {
                            score = fmaf(
                                queryTile[queryOffset][secondDimension],
                                keySecond,
                                score);
                            probabilityGradient = fmaf(
                                contextGradientTile[queryOffset][secondDimension],
                                valueSecond,
                                probabilityGradient);
                        }
                        score = WarpReduceSum(score) * scale;
                        probabilityGradient = WarpReduceSum(probabilityGradient);
                        const float probability = expf(
                            score - logSumExp[queryToken * headCount + head]);
                        const float scoreGradient = probability *
                            (probabilityGradient -
                                softmaxDot[queryToken * headCount + head]) * scale;
                        if (lane < headDimension)
                        {
                            keyGradientFirst = fmaf(
                                scoreGradient,
                                queryTile[queryOffset][lane],
                                keyGradientFirst);
                            valueGradientFirst = fmaf(
                                probability,
                                contextGradientTile[queryOffset][lane],
                                valueGradientFirst);
                            if (secondDimension < headDimension)
                            {
                                keyGradientSecond = fmaf(
                                    scoreGradient,
                                    queryTile[queryOffset][secondDimension],
                                    keyGradientSecond);
                                valueGradientSecond = fmaf(
                                    probability,
                                    contextGradientTile[queryOffset][secondDimension],
                                    valueGradientSecond);
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }

        if (activeKey && lane < headDimension)
        {
            keyGradient[keyBase + lane] = keyGradientFirst;
            valueGradient[keyBase + lane] = valueGradientFirst;
            if (secondDimension < headDimension)
            {
                keyGradient[keyBase + secondDimension] = keyGradientSecond;
                valueGradient[keyBase + secondDimension] = valueGradientSecond;
            }
        }
        __syncthreads();
    }
}

__global__ void CausalSoftmaxBackwardInPlaceKernel(
    const float* probabilities,
    float* probabilityGradient,
    int sequenceLength,
    int headCount)
{
    const int rowHead = blockIdx.x * blockDim.x + threadIdx.x;
    if (rowHead >= sequenceLength * headCount)
    {
        return;
    }
    const int token = rowHead / headCount;
    const int head = rowHead % headCount;
    const float* probabilityRow =
        probabilities + (token * headCount + head) * sequenceLength;
    float* gradientRow =
        probabilityGradient + (token * headCount + head) * sequenceLength;
    float dot = 0.0f;
    for (int source = 0; source <= token; ++source)
    {
        dot = fmaf(probabilityRow[source], gradientRow[source], dot);
    }
    for (int source = 0; source <= token; ++source)
    {
        gradientRow[source] =
            probabilityRow[source] * (gradientRow[source] - dot);
    }
    for (int source = token + 1; source < sequenceLength; ++source)
    {
        gradientRow[source] = 0.0f;
    }
}

__global__ void AddBiasGeluInPlaceKernel(
    float* values,
    const float* bias,
    int elementCount,
    int width)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < elementCount)
    {
        const float value = values[index] + bias[index % width];
        values[index] = value * 0.5f *
            (1.0f + erff(value * 0.7071067811865475244f));
    }
}

__global__ void AddBiasInPlaceKernel(
    float* values,
    const float* bias,
    int elementCount,
    int width)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < elementCount)
    {
        values[index] += bias[index % width];
    }
}

__global__ void GeluBackwardInPlaceKernel(
    float* hiddenGradient,
    const float* preActivation,
    int elementCount)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < elementCount)
    {
        constexpr float inverseSqrtTwo = 0.7071067811865475244f;
        constexpr float inverseSqrtTwoPi = 0.39894228040143267794f;
        const float value = preActivation[index];
        const float derivative = 0.5f * (1.0f + erff(value * inverseSqrtTwo)) +
            value * expf(-0.5f * value * value) * inverseSqrtTwoPi;
        hiddenGradient[index] *= derivative;
    }
}

__global__ void SumRowsKernel(
    const float* values,
    float* sums,
    int rowCount,
    int width)
{
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= width)
    {
        return;
    }
    float sum = 0.0f;
    for (int row = 0; row < rowCount; ++row)
    {
        sum += values[row * width + column];
    }
    sums[column] = sum;
}

__global__ void SingleTiedCrossEntropyGradientKernel(
    const float* logits,
    float* logitsGradient,
    int vocabSize,
    int targetToken)
{
    if (blockIdx.x != 0 || threadIdx.x != 0)
    {
        return;
    }
    float maximum = -FLT_MAX;
    for (int token = 0; token < vocabSize; ++token)
    {
        maximum = fmaxf(maximum, logits[token]);
    }
    float denominator = 0.0f;
    for (int token = 0; token < vocabSize; ++token)
    {
        denominator += expf(logits[token] - maximum);
    }
    for (int token = 0; token < vocabSize; ++token)
    {
        float gradient = expf(logits[token] - maximum) / denominator;
        if (token == targetToken)
        {
            gradient -= 1.0f;
        }
        logitsGradient[token] = gradient;
    }
}

__global__ void CopyAndAddInputEmbeddingGradientKernel(
    const float* outputGradient,
    const float* hiddenGradient,
    float* combinedGradient,
    int elementCount,
    int inputToken,
    int modelDimension)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < elementCount)
    {
        float value = outputGradient[index];
        if (index / modelDimension == inputToken)
        {
            value += hiddenGradient[index % modelDimension];
        }
        combinedGradient[index] = value;
    }
}

__global__ void CrossEntropyBatchKernel(
    const float* logits,
    const int* tokens,
    float* tokenLosses,
    int activeTokenCount,
    int vocabSize)
{
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= activeTokenCount)
    {
        return;
    }
    const float* rowLogits = logits + row * vocabSize;
    float maxLogit = -FLT_MAX;
    for (int token = 0; token < vocabSize; ++token)
    {
        maxLogit = fmaxf(maxLogit, rowLogits[token]);
    }
    float denominator = 0.0f;
    for (int token = 0; token < vocabSize; ++token)
    {
        denominator += expf(rowLogits[token] - maxLogit);
    }
    tokenLosses[row] = logf(denominator) + maxLogit - rowLogits[tokens[row + 1]];
}

__global__ void CrossEntropyBatchBackwardKernel(
    const float* logits,
    const int* tokens,
    float* logitsGradient,
    int activeTokenCount,
    int vocabSize)
{
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= activeTokenCount)
    {
        return;
    }
    const float* rowLogits = logits + row * vocabSize;
    float* rowGradient = logitsGradient + row * vocabSize;
    float maxLogit = -FLT_MAX;
    for (int token = 0; token < vocabSize; ++token)
    {
        maxLogit = fmaxf(maxLogit, rowLogits[token]);
    }
    float denominator = 0.0f;
    for (int token = 0; token < vocabSize; ++token)
    {
        denominator += expf(rowLogits[token] - maxLogit);
    }
    const float lossScale = 1.0f / static_cast<float>(activeTokenCount);
    for (int token = 0; token < vocabSize; ++token)
    {
        float gradient = expf(rowLogits[token] - maxLogit) / denominator;
        if (token == tokens[row + 1])
        {
            gradient -= 1.0f;
        }
        rowGradient[token] = gradient * lossScale;
    }
}

__global__ void EmbeddingLookupBackwardKernel(
    const int* tokens,
    const float* stateGradient,
    float* embeddingGradient,
    int tokenCount,
    int modelDimension)
{
    if (blockIdx.x != 0 || threadIdx.x != 0)
    {
        return;
    }
    for (int tokenIndex = 0; tokenIndex < tokenCount; ++tokenIndex)
    {
        for (int dimension = 0; dimension < modelDimension; ++dimension)
        {
            embeddingGradient[tokens[tokenIndex] * modelDimension + dimension] +=
                stateGradient[tokenIndex * modelDimension + dimension];
        }
    }
}

__global__ void MeanLossKernel(const float* tokenLosses, float* meanLoss, int count)
{
    if (blockIdx.x != 0 || threadIdx.x != 0)
    {
        return;
    }
    float total = 0.0f;
    for (int index = 0; index < count; ++index)
    {
        total += tokenLosses[index];
    }
    meanLoss[0] = total / static_cast<float>(count);
}

bool DownloadTrace(
    const DeviceFloatBuffer& buffer,
    const std::string& name,
    CudaWholeModelForwardResult& result)
{
    std::vector<float> values;
    if (!buffer.Download(values, result.error))
    {
        result.error = "trace " + name + ": " + result.error;
        return false;
    }
    result.traces[name] = std::move(values);
    return true;
}

bool UploadLayerBuffer(
    DeviceFloatBuffer& buffer,
    const std::vector<float>& values,
    CudaWholeModelForwardResult& result)
{
    return buffer.Allocate(values.size(), result.error) &&
        buffer.Upload(values, result.error);
}

bool UploadBackwardBuffer(
    DeviceFloatBuffer& buffer,
    const std::vector<float>& values,
    CudaTransformerBackwardResult& result)
{
    return buffer.Allocate(values.size(), result.error) &&
        buffer.Upload(values, result.error);
}

bool CopyDeviceBuffer(
    const DeviceFloatBuffer& source,
    DeviceFloatBuffer& destination,
    size_t elementCount,
    std::string& error)
{
    const cudaError_t status = cudaMemcpy(
        destination.data,
        source.data,
        elementCount * sizeof(float),
        cudaMemcpyDeviceToDevice);
    if (status != cudaSuccess)
    {
        error = "cudaMemcpy device-to-device failed: " +
            std::string(cudaGetErrorString(status));
        return false;
    }
    return true;
}

bool DownloadGradient(
    const DeviceFloatBuffer& buffer,
    const std::string& name,
    CudaTransformerBackwardResult& result)
{
    if (!buffer.Download(result.gradients[name], result.error))
    {
        result.error = "gradient " + name + ": " + result.error;
        return false;
    }
    return true;
}

bool RunAttentionForwardCublas(
    const DeviceFloatBuffer& input,
    const DeviceFloatBuffer& wq,
    const DeviceFloatBuffer& wk,
    const DeviceFloatBuffer& wv,
    const DeviceFloatBuffer& wo,
    DeviceFloatBuffer& query,
    DeviceFloatBuffer& key,
    DeviceFloatBuffer& value,
    DeviceFloatBuffer& probabilities,
    DeviceFloatBuffer& context,
    DeviceFloatBuffer& output,
    int sequenceLength,
    int modelDimension,
    int headCount,
    std::string& error)
{
    cublasHandle_t handle = nullptr;
    if (!ReusableCublasHandle::Instance().Get(handle, error))
    {
        return false;
    }
    if (!RunRowMajorGemm(handle, input.data, wq.data, query.data,
            sequenceLength, modelDimension, modelDimension, false, false, 1.0f, 0.0f, error) ||
        !RunRowMajorGemm(handle, input.data, wk.data, key.data,
            sequenceLength, modelDimension, modelDimension, false, false, 1.0f, 0.0f, error) ||
        !RunRowMajorGemm(handle, input.data, wv.data, value.data,
            sequenceLength, modelDimension, modelDimension, false, false, 1.0f, 0.0f, error))
    {
        return false;
    }
    const int headDimension = modelDimension / headCount;
    const int pairCount = sequenceLength * headCount * (headDimension / 2);
    const int pairBlocks = (pairCount + THREAD_COUNT - 1) / THREAD_COUNT;
    RopeSequenceInPlaceKernel<<<pairBlocks, THREAD_COUNT>>>(
        query.data, sequenceLength, headCount, headDimension);
    RopeSequenceInPlaceKernel<<<pairBlocks, THREAD_COUNT>>>(
        key.data, sequenceLength, headCount, headDimension);
    const float scoreScale = rsqrtf(static_cast<float>(headDimension));
    if (!RunAttentionScoreGemm(handle, query.data, key.data, probabilities.data,
            sequenceLength, modelDimension, headCount, scoreScale, error))
    {
        return false;
    }
    const int rowHeadCount = sequenceLength * headCount;
    const int rowHeadBlocks = (rowHeadCount + THREAD_COUNT - 1) / THREAD_COUNT;
    CausalSoftmaxInPlaceKernel<<<rowHeadBlocks, THREAD_COUNT>>>(
        probabilities.data, sequenceLength, headCount);
    if (!RunAttentionContextGemm(handle, probabilities.data, value.data, context.data,
            sequenceLength, modelDimension, headCount, error) ||
        !RunRowMajorGemm(handle, context.data, wo.data, output.data,
            sequenceLength, modelDimension, modelDimension, false, false, 1.0f, 0.0f, error))
    {
        return false;
    }
    return true;
}

bool RunAttentionForwardFlash(
    const DeviceFloatBuffer& input,
    const DeviceFloatBuffer& wq,
    const DeviceFloatBuffer& wk,
    const DeviceFloatBuffer& wv,
    const DeviceFloatBuffer& wo,
    DeviceFloatBuffer& query,
    DeviceFloatBuffer& key,
    DeviceFloatBuffer& value,
    DeviceFloatBuffer& context,
    DeviceFloatBuffer& logSumExp,
    DeviceFloatBuffer& output,
    int sequenceLength,
    int modelDimension,
    int headCount,
    std::string& error)
{
    const int headDimension = modelDimension / headCount;
    if (headDimension <= 0 || headDimension > FLASH_MAX_HEAD_DIMENSION)
    {
        error = "FlashAttention forward supports head dimensions from 1 through " +
            std::to_string(FLASH_MAX_HEAD_DIMENSION);
        return false;
    }

    cublasHandle_t handle = nullptr;
    if (!ReusableCublasHandle::Instance().Get(handle, error) ||
        !RunRowMajorGemm(handle, input.data, wq.data, query.data,
            sequenceLength, modelDimension, modelDimension, false, false, 1.0f, 0.0f, error) ||
        !RunRowMajorGemm(handle, input.data, wk.data, key.data,
            sequenceLength, modelDimension, modelDimension, false, false, 1.0f, 0.0f, error) ||
        !RunRowMajorGemm(handle, input.data, wv.data, value.data,
            sequenceLength, modelDimension, modelDimension, false, false, 1.0f, 0.0f, error))
    {
        return false;
    }

    const int pairCount = sequenceLength * headCount * (headDimension / 2);
    const int pairBlocks = (pairCount + THREAD_COUNT - 1) / THREAD_COUNT;
    RopeSequenceInPlaceKernel<<<pairBlocks, THREAD_COUNT>>>(
        query.data, sequenceLength, headCount, headDimension);
    RopeSequenceInPlaceKernel<<<pairBlocks, THREAD_COUNT>>>(
        key.data, sequenceLength, headCount, headDimension);

    const dim3 grid(
        static_cast<unsigned int>(
            (sequenceLength + FLASH_QUERY_TILE - 1) / FLASH_QUERY_TILE),
        static_cast<unsigned int>(headCount),
        1);
    FlashAttentionForwardKernel<<<grid, THREAD_COUNT>>>(
        query.data,
        key.data,
        value.data,
        context.data,
        logSumExp.data,
        sequenceLength,
        modelDimension,
        headCount,
        headDimension);
    const cudaError_t kernelStatus = cudaGetLastError();
    if (kernelStatus != cudaSuccess)
    {
        error = "FlashAttention forward launch failed: " +
            std::string(cudaGetErrorString(kernelStatus));
        return false;
    }

    return RunRowMajorGemm(
        handle,
        context.data,
        wo.data,
        output.data,
        sequenceLength,
        modelDimension,
        modelDimension,
        false,
        false,
        1.0f,
        0.0f,
        error);
}

bool RunAttentionBackwardCublas(
    const DeviceFloatBuffer& input,
    const DeviceFloatBuffer& wq,
    const DeviceFloatBuffer& wk,
    const DeviceFloatBuffer& wv,
    const DeviceFloatBuffer& wo,
    const DeviceFloatBuffer& upstream,
    DeviceFloatBuffer& query,
    DeviceFloatBuffer& key,
    DeviceFloatBuffer& value,
    DeviceFloatBuffer& probabilities,
    DeviceFloatBuffer& context,
    DeviceFloatBuffer& queryGradient,
    DeviceFloatBuffer& keyGradient,
    DeviceFloatBuffer& valueGradient,
    DeviceFloatBuffer& contextGradient,
    DeviceFloatBuffer& inputGradient,
    DeviceFloatBuffer& wqGradient,
    DeviceFloatBuffer& wkGradient,
    DeviceFloatBuffer& wvGradient,
    DeviceFloatBuffer& woGradient,
    int sequenceLength,
    int modelDimension,
    int headCount,
    std::string& error)
{
    cublasHandle_t handle = nullptr;
    if (!ReusableCublasHandle::Instance().Get(handle, error))
    {
        return false;
    }
    DeviceFloatBuffer unusedOutput;
    DeviceFloatBuffer probabilityGradient;
    const size_t activationCount = static_cast<size_t>(sequenceLength) * modelDimension;
    const size_t probabilityCount =
        static_cast<size_t>(sequenceLength) * headCount * sequenceLength;
    if (!unusedOutput.Allocate(activationCount, error) ||
        !probabilityGradient.Allocate(probabilityCount, error) ||
        !RunAttentionForwardCublas(
            input, wq, wk, wv, wo, query, key, value, probabilities, context,
            unusedOutput, sequenceLength, modelDimension, headCount, error))
    {
        return false;
    }
    if (!RunRowMajorGemm(handle, upstream.data, wo.data, contextGradient.data,
            sequenceLength, modelDimension, modelDimension, false, true, 1.0f, 0.0f, error) ||
        !RunRowMajorGemm(handle, context.data, upstream.data, woGradient.data,
            modelDimension, modelDimension, sequenceLength, true, false, 1.0f, 0.0f, error) ||
        !RunAttentionScoreGemm(handle, contextGradient.data, value.data,
            probabilityGradient.data, sequenceLength, modelDimension, headCount, 1.0f, error))
    {
        return false;
    }
    const int rowHeadCount = sequenceLength * headCount;
    const int rowHeadBlocks = (rowHeadCount + THREAD_COUNT - 1) / THREAD_COUNT;
    CausalSoftmaxBackwardInPlaceKernel<<<rowHeadBlocks, THREAD_COUNT>>>(
        probabilities.data, probabilityGradient.data, sequenceLength, headCount);

    const int headDimension = modelDimension / headCount;
    const float one = 1.0f;
    const float zero = 0.0f;
    cublasStatus_t status = cublasSgemmStridedBatched(
        handle, CUBLAS_OP_N, CUBLAS_OP_T,
        headDimension, sequenceLength, sequenceLength,
        &one,
        contextGradient.data, modelDimension, headDimension,
        probabilities.data, sequenceLength * headCount, sequenceLength,
        &zero,
        valueGradient.data, modelDimension, headDimension,
        headCount);
    if (status != CUBLAS_STATUS_SUCCESS)
    {
        error = "attention value-gradient cublasSgemmStridedBatched failed: " +
            std::string(CublasStatusName(status));
        return false;
    }
    const float scoreScale = rsqrtf(static_cast<float>(headDimension));
    status = cublasSgemmStridedBatched(
        handle, CUBLAS_OP_N, CUBLAS_OP_N,
        headDimension, sequenceLength, sequenceLength,
        &scoreScale,
        key.data, modelDimension, headDimension,
        probabilityGradient.data, sequenceLength * headCount, sequenceLength,
        &zero,
        queryGradient.data, modelDimension, headDimension,
        headCount);
    if (status == CUBLAS_STATUS_SUCCESS)
    {
        status = cublasSgemmStridedBatched(
            handle, CUBLAS_OP_N, CUBLAS_OP_T,
            headDimension, sequenceLength, sequenceLength,
            &scoreScale,
            query.data, modelDimension, headDimension,
            probabilityGradient.data, sequenceLength * headCount, sequenceLength,
            &zero,
            keyGradient.data, modelDimension, headDimension,
            headCount);
    }
    if (status != CUBLAS_STATUS_SUCCESS)
    {
        error = "attention Q/K-gradient cublasSgemmStridedBatched failed: " +
            std::string(CublasStatusName(status));
        return false;
    }
    const int pairCount = sequenceLength * headCount * (headDimension / 2);
    const int pairBlocks = (pairCount + THREAD_COUNT - 1) / THREAD_COUNT;
    RopeSequenceBackwardInPlaceKernel<<<pairBlocks, THREAD_COUNT>>>(
        queryGradient.data, sequenceLength, headCount, headDimension);
    RopeSequenceBackwardInPlaceKernel<<<pairBlocks, THREAD_COUNT>>>(
        keyGradient.data, sequenceLength, headCount, headDimension);

    if (!RunRowMajorGemm(handle, input.data, queryGradient.data, wqGradient.data,
            modelDimension, modelDimension, sequenceLength, true, false, 1.0f, 0.0f, error) ||
        !RunRowMajorGemm(handle, input.data, keyGradient.data, wkGradient.data,
            modelDimension, modelDimension, sequenceLength, true, false, 1.0f, 0.0f, error) ||
        !RunRowMajorGemm(handle, input.data, valueGradient.data, wvGradient.data,
            modelDimension, modelDimension, sequenceLength, true, false, 1.0f, 0.0f, error) ||
        !RunRowMajorGemm(handle, queryGradient.data, wq.data, inputGradient.data,
            sequenceLength, modelDimension, modelDimension, false, true, 1.0f, 0.0f, error) ||
        !RunRowMajorGemm(handle, keyGradient.data, wk.data, inputGradient.data,
            sequenceLength, modelDimension, modelDimension, false, true, 1.0f, 1.0f, error) ||
        !RunRowMajorGemm(handle, valueGradient.data, wv.data, inputGradient.data,
            sequenceLength, modelDimension, modelDimension, false, true, 1.0f, 1.0f, error))
    {
        return false;
    }
    return true;
}

bool RunAttentionBackwardFlash(
    const DeviceFloatBuffer& input,
    const DeviceFloatBuffer& wq,
    const DeviceFloatBuffer& wk,
    const DeviceFloatBuffer& wv,
    const DeviceFloatBuffer& wo,
    const DeviceFloatBuffer& upstream,
    const DeviceFloatBuffer& query,
    const DeviceFloatBuffer& key,
    const DeviceFloatBuffer& value,
    const DeviceFloatBuffer& logSumExp,
    DeviceFloatBuffer& context,
    DeviceFloatBuffer& queryGradient,
    DeviceFloatBuffer& keyGradient,
    DeviceFloatBuffer& valueGradient,
    DeviceFloatBuffer& contextGradient,
    DeviceFloatBuffer& inputGradient,
    DeviceFloatBuffer& wqGradient,
    DeviceFloatBuffer& wkGradient,
    DeviceFloatBuffer& wvGradient,
    DeviceFloatBuffer& woGradient,
    int sequenceLength,
    int modelDimension,
    int headCount,
    float& attentionMilliseconds,
    float& ropeMilliseconds,
    float& outputProjectionMilliseconds,
    std::string& error)
{
    const int headDimension = modelDimension / headCount;
    if (headDimension <= 0 || headDimension > FLASH_MAX_HEAD_DIMENSION)
    {
        error = "FlashAttention backward supports head dimensions from 1 through " +
            std::to_string(FLASH_MAX_HEAD_DIMENSION);
        return false;
    }

    DeviceFloatBuffer softmaxDot;
    if (!softmaxDot.Allocate(
            static_cast<size_t>(sequenceLength) * headCount,
            error))
    {
        return false;
    }
    cublasHandle_t handle = nullptr;
    if (!ReusableCublasHandle::Instance().Get(handle, error))
    {
        return false;
    }

    CudaEventAccumulator timer = CudaEventAccumulator::Create();
    if (!timer.Begin(error) ||
        !RunRowMajorGemm(
            handle,
            upstream.data,
            wo.data,
            contextGradient.data,
            sequenceLength,
            modelDimension,
            modelDimension,
            false,
            true,
            1.0f,
            0.0f,
            error) ||
        !timer.End(outputProjectionMilliseconds, error))
    {
        return false;
    }

    const dim3 queryGrid(
        static_cast<unsigned int>(
            (sequenceLength + FLASH_QUERY_TILE - 1) / FLASH_QUERY_TILE),
        static_cast<unsigned int>(headCount),
        1);
    const dim3 keyGrid(
        static_cast<unsigned int>(
            (sequenceLength + FLASH_KEY_TILE - 1) / FLASH_KEY_TILE),
        static_cast<unsigned int>(headCount),
        1);
    if (!timer.Begin(error))
    {
        return false;
    }
    FlashAttentionBackwardQueryKernel<<<queryGrid, THREAD_COUNT>>>(
        query.data,
        key.data,
        value.data,
        contextGradient.data,
        logSumExp.data,
        context.data,
        softmaxDot.data,
        queryGradient.data,
        sequenceLength,
        modelDimension,
        headCount,
        headDimension);
    FlashAttentionBackwardKeyKernel<<<keyGrid, THREAD_COUNT>>>(
        query.data,
        key.data,
        value.data,
        contextGradient.data,
        logSumExp.data,
        softmaxDot.data,
        keyGradient.data,
        valueGradient.data,
        sequenceLength,
        modelDimension,
        headCount,
        headDimension);
    const cudaError_t kernelStatus = cudaGetLastError();
    if (kernelStatus != cudaSuccess)
    {
        error = "FlashAttention backward launch failed: " +
            std::string(cudaGetErrorString(kernelStatus));
        return false;
    }
    if (!timer.End(attentionMilliseconds, error))
    {
        return false;
    }

    if (!timer.Begin(error) ||
        !RunRowMajorGemm(
            handle,
            context.data,
            upstream.data,
            woGradient.data,
            modelDimension,
            modelDimension,
            sequenceLength,
            true,
            false,
            1.0f,
            0.0f,
            error) ||
        !timer.End(outputProjectionMilliseconds, error))
    {
        return false;
    }

    const int pairCount = sequenceLength * headCount * (headDimension / 2);
    const int pairBlocks = (pairCount + THREAD_COUNT - 1) / THREAD_COUNT;
    if (!timer.Begin(error))
    {
        return false;
    }
    RopeSequenceBackwardInPlaceKernel<<<pairBlocks, THREAD_COUNT>>>(
        queryGradient.data, sequenceLength, headCount, headDimension);
    RopeSequenceBackwardInPlaceKernel<<<pairBlocks, THREAD_COUNT>>>(
        keyGradient.data, sequenceLength, headCount, headDimension);
    if (!timer.End(ropeMilliseconds, error))
    {
        return false;
    }

    if (!timer.Begin(error) ||
        !RunRowMajorGemm(handle, input.data, queryGradient.data, wqGradient.data,
            modelDimension, modelDimension, sequenceLength, true, false, 1.0f, 0.0f, error) ||
        !RunRowMajorGemm(handle, input.data, keyGradient.data, wkGradient.data,
            modelDimension, modelDimension, sequenceLength, true, false, 1.0f, 0.0f, error) ||
        !RunRowMajorGemm(handle, input.data, valueGradient.data, wvGradient.data,
            modelDimension, modelDimension, sequenceLength, true, false, 1.0f, 0.0f, error) ||
        !RunRowMajorGemm(handle, queryGradient.data, wq.data, inputGradient.data,
            sequenceLength, modelDimension, modelDimension, false, true, 1.0f, 0.0f, error) ||
        !RunRowMajorGemm(handle, keyGradient.data, wk.data, inputGradient.data,
            sequenceLength, modelDimension, modelDimension, false, true, 1.0f, 1.0f, error) ||
        !RunRowMajorGemm(handle, valueGradient.data, wv.data, inputGradient.data,
            sequenceLength, modelDimension, modelDimension, false, true, 1.0f, 1.0f, error) ||
        !timer.End(attentionMilliseconds, error))
    {
        return false;
    }
    return true;
}

bool RunFfnForwardCublas(
    const DeviceFloatBuffer& input,
    const DeviceFloatBuffer& wUp,
    const DeviceFloatBuffer& bUp,
    const DeviceFloatBuffer& wDown,
    const DeviceFloatBuffer& bDown,
    DeviceFloatBuffer& hidden,
    DeviceFloatBuffer& output,
    int rowCount,
    int modelDimension,
    int ffDimension,
    std::string& error)
{
    cublasHandle_t handle = nullptr;
    if (!ReusableCublasHandle::Instance().Get(handle, error) ||
        !RunRowMajorGemm(handle, input.data, wUp.data, hidden.data,
            rowCount, ffDimension, modelDimension, false, false, 1.0f, 0.0f, error))
    {
        return false;
    }
    const int hiddenCount = rowCount * ffDimension;
    const int hiddenBlocks = (hiddenCount + THREAD_COUNT - 1) / THREAD_COUNT;
    AddBiasGeluInPlaceKernel<<<hiddenBlocks, THREAD_COUNT>>>(
        hidden.data, bUp.data, hiddenCount, ffDimension);
    if (!RunRowMajorGemm(handle, hidden.data, wDown.data, output.data,
            rowCount, modelDimension, ffDimension, false, false, 1.0f, 0.0f, error))
    {
        return false;
    }
    const int outputCount = rowCount * modelDimension;
    const int outputBlocks = (outputCount + THREAD_COUNT - 1) / THREAD_COUNT;
    AddBiasInPlaceKernel<<<outputBlocks, THREAD_COUNT>>>(
        output.data, bDown.data, outputCount, modelDimension);
    return true;
}

bool RunFfnBackwardCublas(
    const DeviceFloatBuffer& input,
    const DeviceFloatBuffer& wUp,
    const DeviceFloatBuffer& bUp,
    const DeviceFloatBuffer& wDown,
    const DeviceFloatBuffer& upstream,
    DeviceFloatBuffer& preActivation,
    DeviceFloatBuffer& hidden,
    DeviceFloatBuffer& inputGradient,
    DeviceFloatBuffer& wUpGradient,
    DeviceFloatBuffer& bUpGradient,
    DeviceFloatBuffer& wDownGradient,
    DeviceFloatBuffer& bDownGradient,
    int rowCount,
    int modelDimension,
    int ffDimension,
    std::string& error)
{
    cublasHandle_t handle = nullptr;
    if (!ReusableCublasHandle::Instance().Get(handle, error) ||
        !RunRowMajorGemm(handle, input.data, wUp.data, preActivation.data,
            rowCount, ffDimension, modelDimension, false, false, 1.0f, 0.0f, error))
    {
        return false;
    }
    const int hiddenCount = rowCount * ffDimension;
    const int hiddenBlocks = (hiddenCount + THREAD_COUNT - 1) / THREAD_COUNT;
    AddBiasInPlaceKernel<<<hiddenBlocks, THREAD_COUNT>>>(
        preActivation.data, bUp.data, hiddenCount, ffDimension);
    if (!RunRowMajorGemm(handle, input.data, wUp.data, hidden.data,
            rowCount, ffDimension, modelDimension, false, false, 1.0f, 0.0f, error))
    {
        return false;
    }
    AddBiasGeluInPlaceKernel<<<hiddenBlocks, THREAD_COUNT>>>(
        hidden.data, bUp.data, hiddenCount, ffDimension);
    if (!RunRowMajorGemm(handle, hidden.data, upstream.data, wDownGradient.data,
            ffDimension, modelDimension, rowCount, true, false, 1.0f, 0.0f, error) ||
        !RunRowMajorGemm(handle, upstream.data, wDown.data, hidden.data,
            rowCount, ffDimension, modelDimension, false, true, 1.0f, 0.0f, error))
    {
        return false;
    }
    GeluBackwardInPlaceKernel<<<hiddenBlocks, THREAD_COUNT>>>(
        hidden.data, preActivation.data, hiddenCount);
    if (!RunRowMajorGemm(handle, input.data, hidden.data, wUpGradient.data,
            modelDimension, ffDimension, rowCount, true, false, 1.0f, 0.0f, error) ||
        !RunRowMajorGemm(handle, hidden.data, wUp.data, inputGradient.data,
            rowCount, modelDimension, ffDimension, false, true, 1.0f, 0.0f, error))
    {
        return false;
    }
    const int upBiasBlocks = (ffDimension + THREAD_COUNT - 1) / THREAD_COUNT;
    const int downBiasBlocks = (modelDimension + THREAD_COUNT - 1) / THREAD_COUNT;
    SumRowsKernel<<<upBiasBlocks, THREAD_COUNT>>>(
        hidden.data, bUpGradient.data, rowCount, ffDimension);
    SumRowsKernel<<<downBiasBlocks, THREAD_COUNT>>>(
        upstream.data, bDownGradient.data, rowCount, modelDimension);
    return true;
}

bool RunTiedOutputForwardCublas(
    cublasHandle_t handle,
    const DeviceFloatBuffer& hidden,
    const DeviceFloatBuffer& embedding,
    DeviceFloatBuffer& logits,
    int rowCount,
    int vocabSize,
    int modelDimension,
    std::string& error)
{
    return RunRowMajorGemm(handle, hidden.data, embedding.data, logits.data,
        rowCount, vocabSize, modelDimension, false, true, 1.0f, 0.0f, error);
}

bool RunTiedOutputBackwardCublas(
    cublasHandle_t handle,
    const DeviceFloatBuffer& hidden,
    const DeviceFloatBuffer& embedding,
    const DeviceFloatBuffer& logitsGradient,
    DeviceFloatBuffer& hiddenGradient,
    DeviceFloatBuffer& embeddingGradient,
    int rowCount,
    int vocabSize,
    int modelDimension,
    std::string& error)
{
    return RunRowMajorGemm(handle, logitsGradient.data, embedding.data, hiddenGradient.data,
               rowCount, modelDimension, vocabSize, false, false, 1.0f, 0.0f, error) &&
        RunRowMajorGemm(handle, logitsGradient.data, hidden.data, embeddingGradient.data,
               vocabSize, modelDimension, rowCount, true, false, 1.0f, 0.0f, error);
}

} // namespace

CudaTransformerTensorResult CudaDenseTransformerReference::RunRmsNormForward(
    const std::vector<float>& input,
    const std::vector<float>& gain,
    int rowCount,
    int width,
    float epsilon,
    int deviceIndex)
{
    CudaTransformerTensorResult result;
    if (!SelectDevice(deviceIndex, result))
    {
        return result;
    }
    if (rowCount <= 0 || width <= 0 || epsilon <= 0.0f ||
        input.size() != static_cast<size_t>(rowCount * width) ||
        gain.size() != static_cast<size_t>(width))
    {
        result.error = "invalid RMSNorm shape or epsilon";
        return result;
    }

    DeviceFloatBuffer deviceInput;
    DeviceFloatBuffer deviceGain;
    DeviceFloatBuffer deviceOutput;
    if (!deviceInput.Allocate(input.size(), result.error) ||
        !deviceGain.Allocate(gain.size(), result.error) ||
        !deviceOutput.Allocate(input.size(), result.error) ||
        !deviceInput.Upload(input, result.error) ||
        !deviceGain.Upload(gain, result.error))
    {
        return result;
    }

    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    if (cudaEventCreate(&start) != cudaSuccess || cudaEventCreate(&stop) != cudaSuccess)
    {
        if (start != nullptr) cudaEventDestroy(start);
        if (stop != nullptr) cudaEventDestroy(stop);
        result.error = "failed to create CUDA timing events";
        return result;
    }
    cudaEventRecord(start);

    const int blockCount = (rowCount * width + THREAD_COUNT - 1) / THREAD_COUNT;
    RmsNormForwardKernel<<<blockCount, THREAD_COUNT>>>(
        deviceInput.data,
        deviceGain.data,
        deviceOutput.data,
        rowCount,
        width,
        epsilon);
    const bool kernelPassed = FinishTimedKernel(start, stop, result);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    if (!kernelPassed || !deviceOutput.Download(result.output, result.error))
    {
        return result;
    }

    result.success = true;
    return result;
}

CudaTransformerBackwardResult CudaDenseTransformerReference::RunRmsNormBackward(
    const std::vector<float>& input,
    const std::vector<float>& gain,
    const std::vector<float>& upstream,
    int rowCount,
    int width,
    float epsilon,
    int deviceIndex)
{
    CudaTransformerBackwardResult result;
    if (!SelectDevice(deviceIndex, result))
    {
        return result;
    }
    const size_t elementCount = static_cast<size_t>(rowCount) * width;
    if (rowCount <= 0 || width <= 0 || input.size() != elementCount ||
        upstream.size() != elementCount || gain.size() != static_cast<size_t>(width))
    {
        result.error = "invalid RMSNorm backward shape";
        return result;
    }

    DeviceFloatBuffer deviceInput;
    DeviceFloatBuffer deviceGain;
    DeviceFloatBuffer deviceUpstream;
    DeviceFloatBuffer deviceInputGradient;
    DeviceFloatBuffer deviceGainGradient;
    if (!deviceInput.Allocate(input.size(), result.error) ||
        !deviceGain.Allocate(gain.size(), result.error) ||
        !deviceUpstream.Allocate(upstream.size(), result.error) ||
        !deviceInputGradient.Allocate(input.size(), result.error) ||
        !deviceGainGradient.Allocate(gain.size(), result.error) ||
        !deviceInput.Upload(input, result.error) ||
        !deviceGain.Upload(gain, result.error) ||
        !deviceUpstream.Upload(upstream, result.error))
    {
        return result;
    }

    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    if (cudaEventCreate(&start) != cudaSuccess || cudaEventCreate(&stop) != cudaSuccess)
    {
        if (start != nullptr) cudaEventDestroy(start);
        if (stop != nullptr) cudaEventDestroy(stop);
        result.error = "failed to create CUDA timing events";
        return result;
    }
    cudaEventRecord(start);
    RmsNormBackwardKernel<<<rowCount, THREAD_COUNT>>>(
        deviceInput.data,
        deviceGain.data,
        deviceUpstream.data,
        deviceInputGradient.data,
        deviceGainGradient.data,
        rowCount,
        width,
        epsilon);
    CudaTransformerTensorResult timingResult;
    const bool kernelPassed = FinishTimedKernel(start, stop, timingResult);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    if (!kernelPassed)
    {
        result.error = timingResult.error;
        return result;
    }
    result.elapsedMilliseconds = timingResult.elapsedMilliseconds;
    if (!deviceInputGradient.Download(result.gradients["grad.x"], result.error) ||
        !deviceGainGradient.Download(result.gradients["grad.gain"], result.error))
    {
        return result;
    }

    result.success = true;
    return result;
}

CudaTransformerTensorResult CudaDenseTransformerReference::RunRopeForward(
    const std::vector<float>& input,
    int headCount,
    int position,
    int deviceIndex)
{
    CudaTransformerTensorResult result;
    if (!SelectDevice(deviceIndex, result))
    {
        return result;
    }
    if (input.empty() || headCount <= 0 || position < 0 ||
        input.size() % static_cast<size_t>(headCount) != 0)
    {
        result.error = "invalid RoPE shape or position";
        return result;
    }
    const int headDimension = static_cast<int>(input.size()) / headCount;
    if (headDimension <= 0 || headDimension % 2 != 0)
    {
        result.error = "RoPE head dimension must be positive and even";
        return result;
    }

    DeviceFloatBuffer deviceInput;
    DeviceFloatBuffer deviceOutput;
    if (!deviceInput.Allocate(input.size(), result.error) ||
        !deviceOutput.Allocate(input.size(), result.error) ||
        !deviceInput.Upload(input, result.error))
    {
        return result;
    }

    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    if (cudaEventCreate(&start) != cudaSuccess || cudaEventCreate(&stop) != cudaSuccess)
    {
        if (start != nullptr) cudaEventDestroy(start);
        if (stop != nullptr) cudaEventDestroy(stop);
        result.error = "failed to create CUDA timing events";
        return result;
    }
    cudaEventRecord(start);
    const int pairCount = headCount * (headDimension / 2);
    const int blockCount = (pairCount + THREAD_COUNT - 1) / THREAD_COUNT;
    RopeForwardKernel<<<blockCount, THREAD_COUNT>>>(
        deviceInput.data,
        deviceOutput.data,
        headCount,
        headDimension,
        position);
    const bool kernelPassed = FinishTimedKernel(start, stop, result);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    if (!kernelPassed || !deviceOutput.Download(result.output, result.error))
    {
        return result;
    }

    result.success = true;
    return result;
}

CudaTransformerTensorResult CudaDenseTransformerReference::RunRopeBackward(
    const std::vector<float>& upstream,
    int headCount,
    int position,
    int deviceIndex)
{
    CudaTransformerTensorResult result;
    if (!SelectDevice(deviceIndex, result))
    {
        return result;
    }
    if (upstream.empty() || headCount <= 0 ||
        upstream.size() % static_cast<size_t>(headCount) != 0)
    {
        result.error = "invalid RoPE backward shape";
        return result;
    }
    const int headDimension = static_cast<int>(upstream.size()) / headCount;
    if (headDimension % 2 != 0)
    {
        result.error = "RoPE backward head dimension must be even";
        return result;
    }

    DeviceFloatBuffer deviceUpstream;
    DeviceFloatBuffer deviceInputGradient;
    if (!deviceUpstream.Allocate(upstream.size(), result.error) ||
        !deviceInputGradient.Allocate(upstream.size(), result.error) ||
        !deviceUpstream.Upload(upstream, result.error))
    {
        return result;
    }

    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    if (cudaEventCreate(&start) != cudaSuccess || cudaEventCreate(&stop) != cudaSuccess)
    {
        if (start != nullptr) cudaEventDestroy(start);
        if (stop != nullptr) cudaEventDestroy(stop);
        result.error = "failed to create CUDA timing events";
        return result;
    }
    cudaEventRecord(start);
    const int pairCount = headCount * (headDimension / 2);
    const int blockCount = (pairCount + THREAD_COUNT - 1) / THREAD_COUNT;
    RopeBackwardKernel<<<blockCount, THREAD_COUNT>>>(
        deviceUpstream.data,
        deviceInputGradient.data,
        headCount,
        headDimension,
        position);
    const bool kernelPassed = FinishTimedKernel(start, stop, result);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    if (!kernelPassed || !deviceInputGradient.Download(result.output, result.error))
    {
        return result;
    }

    result.success = true;
    return result;
}

CudaTransformerTensorResult CudaDenseTransformerReference::RunAttentionForward(
    const std::vector<float>& input,
    const std::vector<float>& wq,
    const std::vector<float>& wk,
    const std::vector<float>& wv,
    const std::vector<float>& wo,
    int sequenceLength,
    int modelDimension,
    int headCount,
    int deviceIndex,
    bool useFlashAttention)
{
    CudaTransformerTensorResult result;
    if (!SelectDevice(deviceIndex, result))
    {
        return result;
    }
    const size_t activationCount = static_cast<size_t>(sequenceLength) * modelDimension;
    const size_t matrixCount = static_cast<size_t>(modelDimension) * modelDimension;
    if (sequenceLength <= 0 || modelDimension <= 0 || headCount <= 0 ||
        modelDimension % headCount != 0 ||
        (modelDimension / headCount) % 2 != 0 ||
        input.size() != activationCount ||
        wq.size() != matrixCount || wk.size() != matrixCount ||
        wv.size() != matrixCount || wo.size() != matrixCount)
    {
        result.error = "invalid attention shape";
        return result;
    }

    DeviceFloatBuffer deviceInput;
    DeviceFloatBuffer deviceWq;
    DeviceFloatBuffer deviceWk;
    DeviceFloatBuffer deviceWv;
    DeviceFloatBuffer deviceWo;
    DeviceFloatBuffer deviceQuery;
    DeviceFloatBuffer deviceKey;
    DeviceFloatBuffer deviceValue;
    DeviceFloatBuffer deviceProbabilities;
    DeviceFloatBuffer deviceContext;
    DeviceFloatBuffer deviceLogSumExp;
    DeviceFloatBuffer deviceOutput;
    const size_t probabilityCount =
        static_cast<size_t>(sequenceLength) * headCount * sequenceLength;
    if (!deviceInput.Allocate(activationCount, result.error) ||
        !deviceWq.Allocate(matrixCount, result.error) ||
        !deviceWk.Allocate(matrixCount, result.error) ||
        !deviceWv.Allocate(matrixCount, result.error) ||
        !deviceWo.Allocate(matrixCount, result.error) ||
        !deviceQuery.Allocate(activationCount, result.error) ||
        !deviceKey.Allocate(activationCount, result.error) ||
        !deviceValue.Allocate(activationCount, result.error) ||
        !deviceContext.Allocate(activationCount, result.error) ||
        !deviceOutput.Allocate(activationCount, result.error) ||
        !deviceInput.Upload(input, result.error) ||
        !deviceWq.Upload(wq, result.error) ||
        !deviceWk.Upload(wk, result.error) ||
        !deviceWv.Upload(wv, result.error) ||
        !deviceWo.Upload(wo, result.error))
    {
        return result;
    }
    if (useFlashAttention)
    {
        if (!deviceLogSumExp.Allocate(
                static_cast<size_t>(sequenceLength) * headCount,
                result.error))
        {
            return result;
        }
    }
    else if (!deviceProbabilities.Allocate(probabilityCount, result.error) ||
        !deviceProbabilities.Zero(result.error))
    {
        return result;
    }

    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    if (cudaEventCreate(&start) != cudaSuccess || cudaEventCreate(&stop) != cudaSuccess)
    {
        if (start != nullptr) cudaEventDestroy(start);
        if (stop != nullptr) cudaEventDestroy(stop);
        result.error = "failed to create CUDA timing events";
        return result;
    }
    cudaEventRecord(start);

    const bool attentionPassed = useFlashAttention
        ? RunAttentionForwardFlash(
            deviceInput, deviceWq, deviceWk, deviceWv, deviceWo,
            deviceQuery, deviceKey, deviceValue, deviceContext,
            deviceLogSumExp, deviceOutput,
            sequenceLength, modelDimension, headCount, result.error)
        : RunAttentionForwardCublas(
            deviceInput, deviceWq, deviceWk, deviceWv, deviceWo,
            deviceQuery, deviceKey, deviceValue, deviceProbabilities,
            deviceContext, deviceOutput,
            sequenceLength, modelDimension, headCount, result.error);
    if (!attentionPassed)
    {
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        return result;
    }

    const bool kernelPassed = FinishTimedKernel(start, stop, result);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    if (!kernelPassed || !deviceOutput.Download(result.output, result.error) ||
        (useFlashAttention &&
            !deviceLogSumExp.Download(result.attentionLogSumExp, result.error)))
    {
        return result;
    }

    result.success = true;
    return result;
}

CudaTransformerBackwardResult CudaDenseTransformerReference::RunAttentionBackward(
    const std::vector<float>& input,
    const std::vector<float>& wq,
    const std::vector<float>& wk,
    const std::vector<float>& wv,
    const std::vector<float>& wo,
    const std::vector<float>& upstream,
    int sequenceLength,
    int modelDimension,
    int headCount,
    int deviceIndex)
{
    CudaTransformerBackwardResult result;
    if (!SelectDevice(deviceIndex, result))
    {
        return result;
    }
    const size_t activationCount = static_cast<size_t>(sequenceLength) * modelDimension;
    const size_t matrixCount = static_cast<size_t>(modelDimension) * modelDimension;
    const int headDimension = headCount > 0 ? modelDimension / headCount : 0;
    if (sequenceLength <= 0 || modelDimension <= 0 || headCount <= 0 ||
        modelDimension % headCount != 0 || headDimension % 2 != 0 ||
        input.size() != activationCount || upstream.size() != activationCount ||
        wq.size() != matrixCount || wk.size() != matrixCount ||
        wv.size() != matrixCount || wo.size() != matrixCount)
    {
        result.error = "invalid attention backward shape";
        return result;
    }

    DeviceFloatBuffer deviceInput;
    DeviceFloatBuffer deviceWq;
    DeviceFloatBuffer deviceWk;
    DeviceFloatBuffer deviceWv;
    DeviceFloatBuffer deviceWo;
    DeviceFloatBuffer deviceUpstream;
    DeviceFloatBuffer deviceQuery;
    DeviceFloatBuffer deviceKey;
    DeviceFloatBuffer deviceValue;
    DeviceFloatBuffer deviceProbabilities;
    DeviceFloatBuffer deviceContext;
    DeviceFloatBuffer deviceQueryGradient;
    DeviceFloatBuffer deviceKeyGradient;
    DeviceFloatBuffer deviceValueGradient;
    DeviceFloatBuffer deviceContextGradient;
    DeviceFloatBuffer deviceInputGradient;
    DeviceFloatBuffer deviceWqGradient;
    DeviceFloatBuffer deviceWkGradient;
    DeviceFloatBuffer deviceWvGradient;
    DeviceFloatBuffer deviceWoGradient;
    const size_t probabilityCount =
        static_cast<size_t>(sequenceLength) * headCount * sequenceLength;
    if (!deviceInput.Allocate(input.size(), result.error) ||
        !deviceWq.Allocate(wq.size(), result.error) ||
        !deviceWk.Allocate(wk.size(), result.error) ||
        !deviceWv.Allocate(wv.size(), result.error) ||
        !deviceWo.Allocate(wo.size(), result.error) ||
        !deviceUpstream.Allocate(upstream.size(), result.error) ||
        !deviceQuery.Allocate(activationCount, result.error) ||
        !deviceKey.Allocate(activationCount, result.error) ||
        !deviceValue.Allocate(activationCount, result.error) ||
        !deviceProbabilities.Allocate(probabilityCount, result.error) ||
        !deviceContext.Allocate(activationCount, result.error) ||
        !deviceQueryGradient.Allocate(activationCount, result.error) ||
        !deviceKeyGradient.Allocate(activationCount, result.error) ||
        !deviceValueGradient.Allocate(activationCount, result.error) ||
        !deviceContextGradient.Allocate(activationCount, result.error) ||
        !deviceInputGradient.Allocate(activationCount, result.error) ||
        !deviceWqGradient.Allocate(matrixCount, result.error) ||
        !deviceWkGradient.Allocate(matrixCount, result.error) ||
        !deviceWvGradient.Allocate(matrixCount, result.error) ||
        !deviceWoGradient.Allocate(matrixCount, result.error) ||
        !deviceInput.Upload(input, result.error) ||
        !deviceWq.Upload(wq, result.error) ||
        !deviceWk.Upload(wk, result.error) ||
        !deviceWv.Upload(wv, result.error) ||
        !deviceWo.Upload(wo, result.error) ||
        !deviceUpstream.Upload(upstream, result.error))
    {
        return result;
    }

    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    if (cudaEventCreate(&start) != cudaSuccess || cudaEventCreate(&stop) != cudaSuccess)
    {
        if (start != nullptr) cudaEventDestroy(start);
        if (stop != nullptr) cudaEventDestroy(stop);
        result.error = "failed to create CUDA timing events";
        return result;
    }
    cudaEventRecord(start);
    if (!RunAttentionBackwardCublas(
            deviceInput, deviceWq, deviceWk, deviceWv, deviceWo, deviceUpstream,
            deviceQuery, deviceKey, deviceValue, deviceProbabilities, deviceContext,
            deviceQueryGradient, deviceKeyGradient, deviceValueGradient,
            deviceContextGradient, deviceInputGradient,
            deviceWqGradient, deviceWkGradient, deviceWvGradient, deviceWoGradient,
            sequenceLength, modelDimension, headCount, result.error))
    {
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        return result;
    }
    CudaTransformerTensorResult timingResult;
    const bool kernelPassed = FinishTimedKernel(start, stop, timingResult);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    if (!kernelPassed)
    {
        result.error = timingResult.error;
        return result;
    }
    result.elapsedMilliseconds = timingResult.elapsedMilliseconds;
    if (!deviceInputGradient.Download(result.gradients["grad.x"], result.error) ||
        !deviceWqGradient.Download(result.gradients["grad.wq"], result.error) ||
        !deviceWkGradient.Download(result.gradients["grad.wk"], result.error) ||
        !deviceWvGradient.Download(result.gradients["grad.wv"], result.error) ||
        !deviceWoGradient.Download(result.gradients["grad.wo"], result.error))
    {
        return result;
    }

    result.success = true;
    return result;
}

CudaTransformerTensorResult CudaDenseTransformerReference::RunFfnForward(
    const std::vector<float>& input,
    const std::vector<float>& wUp,
    const std::vector<float>& bUp,
    const std::vector<float>& wDown,
    const std::vector<float>& bDown,
    int modelDimension,
    int ffDimension,
    int deviceIndex)
{
    CudaTransformerTensorResult result;
    if (!SelectDevice(deviceIndex, result))
    {
        return result;
    }
    const size_t upMatrixCount = static_cast<size_t>(modelDimension) * ffDimension;
    const size_t downMatrixCount = static_cast<size_t>(ffDimension) * modelDimension;
    if (modelDimension <= 0 || ffDimension <= 0 ||
        input.size() != static_cast<size_t>(modelDimension) ||
        wUp.size() != upMatrixCount || bUp.size() != static_cast<size_t>(ffDimension) ||
        wDown.size() != downMatrixCount || bDown.size() != static_cast<size_t>(modelDimension))
    {
        result.error = "invalid FFN shape";
        return result;
    }

    DeviceFloatBuffer deviceInput;
    DeviceFloatBuffer deviceWUp;
    DeviceFloatBuffer deviceBUp;
    DeviceFloatBuffer deviceWDown;
    DeviceFloatBuffer deviceBDown;
    DeviceFloatBuffer deviceHidden;
    DeviceFloatBuffer deviceOutput;
    if (!deviceInput.Allocate(input.size(), result.error) ||
        !deviceWUp.Allocate(wUp.size(), result.error) ||
        !deviceBUp.Allocate(bUp.size(), result.error) ||
        !deviceWDown.Allocate(wDown.size(), result.error) ||
        !deviceBDown.Allocate(bDown.size(), result.error) ||
        !deviceHidden.Allocate(bUp.size(), result.error) ||
        !deviceOutput.Allocate(input.size(), result.error) ||
        !deviceInput.Upload(input, result.error) ||
        !deviceWUp.Upload(wUp, result.error) ||
        !deviceBUp.Upload(bUp, result.error) ||
        !deviceWDown.Upload(wDown, result.error) ||
        !deviceBDown.Upload(bDown, result.error))
    {
        return result;
    }

    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    if (cudaEventCreate(&start) != cudaSuccess || cudaEventCreate(&stop) != cudaSuccess)
    {
        if (start != nullptr) cudaEventDestroy(start);
        if (stop != nullptr) cudaEventDestroy(stop);
        result.error = "failed to create CUDA timing events";
        return result;
    }
    cudaEventRecord(start);
    if (!RunFfnForwardCublas(
            deviceInput, deviceWUp, deviceBUp, deviceWDown, deviceBDown,
            deviceHidden, deviceOutput, 1, modelDimension, ffDimension, result.error))
    {
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        return result;
    }
    const bool kernelPassed = FinishTimedKernel(start, stop, result);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    if (!kernelPassed || !deviceOutput.Download(result.output, result.error))
    {
        return result;
    }

    result.success = true;
    return result;
}

CudaTransformerBackwardResult CudaDenseTransformerReference::RunFfnBackward(
    const std::vector<float>& input,
    const std::vector<float>& wUp,
    const std::vector<float>& bUp,
    const std::vector<float>& wDown,
    const std::vector<float>& bDown,
    const std::vector<float>& upstream,
    int modelDimension,
    int ffDimension,
    int deviceIndex)
{
    CudaTransformerBackwardResult result;
    if (!SelectDevice(deviceIndex, result))
    {
        return result;
    }
    const size_t upMatrixCount = static_cast<size_t>(modelDimension) * ffDimension;
    const size_t downMatrixCount = static_cast<size_t>(ffDimension) * modelDimension;
    if (modelDimension <= 0 || ffDimension <= 0 ||
        input.size() != static_cast<size_t>(modelDimension) ||
        upstream.size() != static_cast<size_t>(modelDimension) ||
        wUp.size() != upMatrixCount || bUp.size() != static_cast<size_t>(ffDimension) ||
        wDown.size() != downMatrixCount || bDown.size() != static_cast<size_t>(modelDimension))
    {
        result.error = "invalid FFN backward shape";
        return result;
    }

    DeviceFloatBuffer deviceInput;
    DeviceFloatBuffer deviceWUp;
    DeviceFloatBuffer deviceBUp;
    DeviceFloatBuffer deviceWDown;
    DeviceFloatBuffer deviceUpstream;
    DeviceFloatBuffer devicePreActivation;
    DeviceFloatBuffer deviceHidden;
    DeviceFloatBuffer deviceInputGradient;
    DeviceFloatBuffer deviceWUpGradient;
    DeviceFloatBuffer deviceBUpGradient;
    DeviceFloatBuffer deviceWDownGradient;
    DeviceFloatBuffer deviceBDownGradient;
    if (!deviceInput.Allocate(input.size(), result.error) ||
        !deviceWUp.Allocate(wUp.size(), result.error) ||
        !deviceBUp.Allocate(bUp.size(), result.error) ||
        !deviceWDown.Allocate(wDown.size(), result.error) ||
        !deviceUpstream.Allocate(upstream.size(), result.error) ||
        !devicePreActivation.Allocate(bUp.size(), result.error) ||
        !deviceHidden.Allocate(bUp.size(), result.error) ||
        !deviceInputGradient.Allocate(input.size(), result.error) ||
        !deviceWUpGradient.Allocate(wUp.size(), result.error) ||
        !deviceBUpGradient.Allocate(bUp.size(), result.error) ||
        !deviceWDownGradient.Allocate(wDown.size(), result.error) ||
        !deviceBDownGradient.Allocate(bDown.size(), result.error) ||
        !deviceInput.Upload(input, result.error) ||
        !deviceWUp.Upload(wUp, result.error) ||
        !deviceBUp.Upload(bUp, result.error) ||
        !deviceWDown.Upload(wDown, result.error) ||
        !deviceUpstream.Upload(upstream, result.error))
    {
        return result;
    }

    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    if (cudaEventCreate(&start) != cudaSuccess || cudaEventCreate(&stop) != cudaSuccess)
    {
        if (start != nullptr) cudaEventDestroy(start);
        if (stop != nullptr) cudaEventDestroy(stop);
        result.error = "failed to create CUDA timing events";
        return result;
    }
    cudaEventRecord(start);
    if (!RunFfnBackwardCublas(
            deviceInput, deviceWUp, deviceBUp, deviceWDown, deviceUpstream,
            devicePreActivation, deviceHidden, deviceInputGradient,
            deviceWUpGradient, deviceBUpGradient,
            deviceWDownGradient, deviceBDownGradient,
            1, modelDimension, ffDimension, result.error))
    {
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        return result;
    }
    CudaTransformerTensorResult timingResult;
    const bool kernelPassed = FinishTimedKernel(start, stop, timingResult);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    if (!kernelPassed)
    {
        result.error = timingResult.error;
        return result;
    }
    result.elapsedMilliseconds = timingResult.elapsedMilliseconds;
    if (!deviceInputGradient.Download(result.gradients["grad.x"], result.error) ||
        !deviceWUpGradient.Download(result.gradients["grad.w_up"], result.error) ||
        !deviceBUpGradient.Download(result.gradients["grad.b_up"], result.error) ||
        !deviceWDownGradient.Download(result.gradients["grad.w_down"], result.error) ||
        !deviceBDownGradient.Download(result.gradients["grad.b_down"], result.error))
    {
        return result;
    }

    result.success = true;
    return result;
}

CudaTransformerTensorResult CudaDenseTransformerReference::RunTiedEmbeddingOutputForward(
    const std::vector<float>& embedding,
    int vocabSize,
    int modelDimension,
    int inputToken,
    int deviceIndex)
{
    CudaTransformerTensorResult result;
    if (!SelectDevice(deviceIndex, result))
    {
        return result;
    }
    if (vocabSize <= 0 || modelDimension <= 0 ||
        inputToken < 0 || inputToken >= vocabSize ||
        embedding.size() != static_cast<size_t>(vocabSize) * modelDimension)
    {
        result.error = "invalid tied-embedding output shape or token";
        return result;
    }

    DeviceFloatBuffer deviceEmbedding;
    DeviceFloatBuffer deviceLogits;
    if (!deviceEmbedding.Allocate(embedding.size(), result.error) ||
        !deviceLogits.Allocate(static_cast<size_t>(vocabSize), result.error) ||
        !deviceEmbedding.Upload(embedding, result.error))
    {
        return result;
    }

    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    if (cudaEventCreate(&start) != cudaSuccess || cudaEventCreate(&stop) != cudaSuccess)
    {
        if (start != nullptr) cudaEventDestroy(start);
        if (stop != nullptr) cudaEventDestroy(stop);
        result.error = "failed to create CUDA timing events";
        return result;
    }
    cudaEventRecord(start);
    cublasHandle_t handle = nullptr;
    if (!ReusableCublasHandle::Instance().Get(handle, result.error) ||
        !RunRowMajorGemm(
            handle,
            deviceEmbedding.data + static_cast<size_t>(inputToken) * modelDimension,
            deviceEmbedding.data,
            deviceLogits.data,
            1,
            vocabSize,
            modelDimension,
            false,
            true,
            1.0f,
            0.0f,
            result.error))
    {
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        return result;
    }
    const bool kernelPassed = FinishTimedKernel(start, stop, result);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    if (!kernelPassed || !deviceLogits.Download(result.output, result.error))
    {
        return result;
    }

    result.success = true;
    return result;
}

CudaTransformerBackwardResult CudaDenseTransformerReference::RunTiedEmbeddingOutputBackward(
    const std::vector<float>& embedding,
    int vocabSize,
    int modelDimension,
    int inputToken,
    int targetToken,
    int deviceIndex)
{
    CudaTransformerBackwardResult result;
    if (!SelectDevice(deviceIndex, result))
    {
        return result;
    }
    if (vocabSize <= 0 || modelDimension <= 0 ||
        inputToken < 0 || inputToken >= vocabSize ||
        targetToken < 0 || targetToken >= vocabSize ||
        embedding.size() != static_cast<size_t>(vocabSize) * modelDimension)
    {
        result.error = "invalid tied-embedding backward shape or token";
        return result;
    }

    DeviceFloatBuffer deviceEmbedding;
    DeviceFloatBuffer deviceLogits;
    DeviceFloatBuffer deviceLogitsGradient;
    DeviceFloatBuffer deviceHiddenGradient;
    DeviceFloatBuffer deviceOutputEmbeddingGradient;
    DeviceFloatBuffer deviceCombinedEmbeddingGradient;
    if (!deviceEmbedding.Allocate(embedding.size(), result.error) ||
        !deviceLogits.Allocate(static_cast<size_t>(vocabSize), result.error) ||
        !deviceLogitsGradient.Allocate(static_cast<size_t>(vocabSize), result.error) ||
        !deviceHiddenGradient.Allocate(static_cast<size_t>(modelDimension), result.error) ||
        !deviceOutputEmbeddingGradient.Allocate(embedding.size(), result.error) ||
        !deviceCombinedEmbeddingGradient.Allocate(embedding.size(), result.error) ||
        !deviceEmbedding.Upload(embedding, result.error))
    {
        return result;
    }

    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    if (cudaEventCreate(&start) != cudaSuccess || cudaEventCreate(&stop) != cudaSuccess)
    {
        if (start != nullptr) cudaEventDestroy(start);
        if (stop != nullptr) cudaEventDestroy(stop);
        result.error = "failed to create CUDA timing events";
        return result;
    }
    cudaEventRecord(start);
    cublasHandle_t handle = nullptr;
    if (!ReusableCublasHandle::Instance().Get(handle, result.error) ||
        !RunRowMajorGemm(
            handle,
            deviceEmbedding.data + static_cast<size_t>(inputToken) * modelDimension,
            deviceEmbedding.data,
            deviceLogits.data,
            1,
            vocabSize,
            modelDimension,
            false,
            true,
            1.0f,
            0.0f,
            result.error))
    {
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        return result;
    }
    SingleTiedCrossEntropyGradientKernel<<<1, 1>>>(
        deviceLogits.data, deviceLogitsGradient.data, vocabSize, targetToken);
    if (!RunRowMajorGemm(
            handle,
            deviceLogitsGradient.data,
            deviceEmbedding.data,
            deviceHiddenGradient.data,
            1,
            modelDimension,
            vocabSize,
            false,
            false,
            1.0f,
            0.0f,
            result.error) ||
        !RunRowMajorGemm(
            handle,
            deviceLogitsGradient.data,
            deviceEmbedding.data + static_cast<size_t>(inputToken) * modelDimension,
            deviceOutputEmbeddingGradient.data,
            vocabSize,
            modelDimension,
            1,
            true,
            false,
            1.0f,
            0.0f,
            result.error))
    {
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        return result;
    }
    const int embeddingCount = vocabSize * modelDimension;
    const int embeddingBlocks = (embeddingCount + THREAD_COUNT - 1) / THREAD_COUNT;
    CopyAndAddInputEmbeddingGradientKernel<<<embeddingBlocks, THREAD_COUNT>>>(
        deviceOutputEmbeddingGradient.data,
        deviceHiddenGradient.data,
        deviceCombinedEmbeddingGradient.data,
        embeddingCount,
        inputToken,
        modelDimension);
    CudaTransformerTensorResult timingResult;
    const bool kernelPassed = FinishTimedKernel(start, stop, timingResult);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    if (!kernelPassed)
    {
        result.error = timingResult.error;
        return result;
    }
    result.elapsedMilliseconds = timingResult.elapsedMilliseconds;
    if (!deviceHiddenGradient.Download(result.gradients["grad.hidden"], result.error) ||
        !deviceOutputEmbeddingGradient.Download(
            result.gradients["grad.output_embedding"], result.error) ||
        !deviceCombinedEmbeddingGradient.Download(
            result.gradients["grad.embedding"], result.error))
    {
        return result;
    }

    result.success = true;
    return result;
}

CudaTransformerTensorResult CudaDenseTransformerReference::RunCrossEntropyForward(
    const std::vector<float>& logits,
    int targetToken,
    int deviceIndex)
{
    CudaTransformerTensorResult result;
    if (!SelectDevice(deviceIndex, result))
    {
        return result;
    }
    if (logits.empty() || targetToken < 0 || targetToken >= static_cast<int>(logits.size()))
    {
        result.error = "invalid cross-entropy logits or target";
        return result;
    }

    DeviceFloatBuffer deviceLogits;
    DeviceFloatBuffer deviceLoss;
    if (!deviceLogits.Allocate(logits.size(), result.error) ||
        !deviceLoss.Allocate(1, result.error) ||
        !deviceLogits.Upload(logits, result.error))
    {
        return result;
    }

    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    if (cudaEventCreate(&start) != cudaSuccess || cudaEventCreate(&stop) != cudaSuccess)
    {
        if (start != nullptr) cudaEventDestroy(start);
        if (stop != nullptr) cudaEventDestroy(stop);
        result.error = "failed to create CUDA timing events";
        return result;
    }
    cudaEventRecord(start);
    CrossEntropyForwardKernel<<<1, 1>>>(
        deviceLogits.data,
        deviceLoss.data,
        static_cast<int>(logits.size()),
        targetToken);
    const bool kernelPassed = FinishTimedKernel(start, stop, result);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    if (!kernelPassed || !deviceLoss.Download(result.output, result.error))
    {
        return result;
    }

    result.success = true;
    return result;
}

CudaTransformerTensorResult CudaDenseTransformerReference::RunCrossEntropyBackward(
    const std::vector<float>& logits,
    int targetToken,
    int deviceIndex)
{
    CudaTransformerTensorResult result;
    if (!SelectDevice(deviceIndex, result))
    {
        return result;
    }
    if (logits.empty() || targetToken < 0 || targetToken >= static_cast<int>(logits.size()))
    {
        result.error = "invalid cross-entropy logits or target";
        return result;
    }

    DeviceFloatBuffer deviceLogits;
    DeviceFloatBuffer deviceGradient;
    if (!deviceLogits.Allocate(logits.size(), result.error) ||
        !deviceGradient.Allocate(logits.size(), result.error) ||
        !deviceLogits.Upload(logits, result.error))
    {
        return result;
    }

    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    if (cudaEventCreate(&start) != cudaSuccess || cudaEventCreate(&stop) != cudaSuccess)
    {
        if (start != nullptr) cudaEventDestroy(start);
        if (stop != nullptr) cudaEventDestroy(stop);
        result.error = "failed to create CUDA timing events";
        return result;
    }
    cudaEventRecord(start);
    CrossEntropyBackwardKernel<<<1, 1>>>(
        deviceLogits.data,
        deviceGradient.data,
        static_cast<int>(logits.size()),
        targetToken);
    const bool kernelPassed = FinishTimedKernel(start, stop, result);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    if (!kernelPassed || !deviceGradient.Download(result.output, result.error))
    {
        return result;
    }

    result.success = true;
    return result;
}

CudaWholeModelForwardResult CudaDenseTransformerReference::RunWholeModelForward(
    const CudaDenseTransformerModel& model,
    const std::vector<int>& tokens,
    int deviceIndex,
    bool useFlashAttention)
{
    CudaWholeModelForwardResult result;
    if (!SelectDevice(deviceIndex, result))
    {
        return result;
    }
    const int tokenCount = static_cast<int>(tokens.size());
    const int activeTokenCount = tokenCount - 1;
    const int modelDimension = model.modelDimension;
    const int ffDimension = model.ffDimension;
    const int headCount = model.headCount;
    const size_t activationCount = static_cast<size_t>(tokenCount) * modelDimension;
    const size_t matrixCount = static_cast<size_t>(modelDimension) * modelDimension;
    if (tokenCount < 2 || model.vocabSize <= 0 || modelDimension <= 0 ||
        model.layerCount <= 0 || ffDimension <= 0 || headCount <= 0 ||
        modelDimension % headCount != 0 || (modelDimension / headCount) % 2 != 0 ||
        model.layers.size() != static_cast<size_t>(model.layerCount) ||
        model.tokenEmbedding.size() != static_cast<size_t>(model.vocabSize) * modelDimension ||
        model.finalNormGain.size() != static_cast<size_t>(modelDimension))
    {
        result.error = "invalid whole-model configuration";
        return result;
    }
    for (int token : tokens)
    {
        if (token < 0 || token >= model.vocabSize)
        {
            result.error = "whole-model token is outside vocabulary";
            return result;
        }
    }

    DeviceIntBuffer deviceTokens;
    DeviceFloatBuffer deviceEmbedding;
    DeviceFloatBuffer deviceFinalNormGain;
    DeviceFloatBuffer deviceState;
    DeviceFloatBuffer deviceNorm;
    DeviceFloatBuffer deviceQuery;
    DeviceFloatBuffer deviceKey;
    DeviceFloatBuffer deviceValue;
    DeviceFloatBuffer deviceProbabilities;
    DeviceFloatBuffer deviceContext;
    DeviceFloatBuffer deviceLogSumExp;
    DeviceFloatBuffer deviceAttentionDelta;
    DeviceFloatBuffer deviceFfnHidden;
    DeviceFloatBuffer deviceFfnDelta;
    DeviceFloatBuffer deviceFinalNorm;
    DeviceFloatBuffer deviceLogits;
    DeviceFloatBuffer deviceTokenLosses;
    DeviceFloatBuffer deviceMeanLoss;
    const size_t probabilityCount = static_cast<size_t>(tokenCount) * headCount * tokenCount;
    const size_t finalNormCount = static_cast<size_t>(activeTokenCount) * modelDimension;
    const size_t logitsCount = static_cast<size_t>(activeTokenCount) * model.vocabSize;
    if (!deviceTokens.Allocate(tokens.size(), result.error) ||
        !deviceTokens.Upload(tokens, result.error) ||
        !deviceEmbedding.Allocate(model.tokenEmbedding.size(), result.error) ||
        !deviceEmbedding.Upload(model.tokenEmbedding, result.error) ||
        !deviceFinalNormGain.Allocate(model.finalNormGain.size(), result.error) ||
        !deviceFinalNormGain.Upload(model.finalNormGain, result.error) ||
        !deviceState.Allocate(activationCount, result.error) ||
        !deviceNorm.Allocate(activationCount, result.error) ||
        !deviceQuery.Allocate(activationCount, result.error) ||
        !deviceKey.Allocate(activationCount, result.error) ||
        !deviceValue.Allocate(activationCount, result.error) ||
        !deviceContext.Allocate(activationCount, result.error) ||
        !deviceAttentionDelta.Allocate(activationCount, result.error) ||
        !deviceFfnHidden.Allocate(static_cast<size_t>(tokenCount) * ffDimension, result.error) ||
        !deviceFfnDelta.Allocate(activationCount, result.error) ||
        !deviceFinalNorm.Allocate(finalNormCount, result.error) ||
        !deviceLogits.Allocate(logitsCount, result.error) ||
        !deviceTokenLosses.Allocate(static_cast<size_t>(activeTokenCount), result.error) ||
        !deviceMeanLoss.Allocate(1, result.error))
    {
        return result;
    }
    if (useFlashAttention)
    {
        if (!deviceLogSumExp.Allocate(
                static_cast<size_t>(tokenCount) * headCount,
                result.error))
        {
            return result;
        }
    }
    else if (!deviceProbabilities.Allocate(probabilityCount, result.error))
    {
        return result;
    }

    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    if (cudaEventCreate(&start) != cudaSuccess || cudaEventCreate(&stop) != cudaSuccess)
    {
        if (start != nullptr) cudaEventDestroy(start);
        if (stop != nullptr) cudaEventDestroy(stop);
        result.error = "failed to create CUDA timing events";
        return result;
    }
    cudaEventRecord(start);

    const int activationBlocks =
        (static_cast<int>(activationCount) + THREAD_COUNT - 1) / THREAD_COUNT;
    EmbeddingLookupKernel<<<activationBlocks, THREAD_COUNT>>>(
        deviceEmbedding.data,
        deviceTokens.data,
        deviceState.data,
        tokenCount,
        modelDimension);
    if (!DownloadTrace(deviceState, "trace.embedding_residual", result))
    {
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        return result;
    }

    for (int layerIndex = 0; layerIndex < model.layerCount; ++layerIndex)
    {
        const CudaDenseTransformerLayer& layer = model.layers[static_cast<size_t>(layerIndex)];
        if (layer.attentionNormGain.size() != static_cast<size_t>(modelDimension) ||
            layer.wq.size() != matrixCount || layer.wk.size() != matrixCount ||
            layer.wv.size() != matrixCount || layer.wo.size() != matrixCount ||
            layer.ffnNormGain.size() != static_cast<size_t>(modelDimension) ||
            layer.wUp.size() != static_cast<size_t>(modelDimension) * ffDimension ||
            layer.bUp.size() != static_cast<size_t>(ffDimension) ||
            layer.wDown.size() != static_cast<size_t>(ffDimension) * modelDimension ||
            layer.bDown.size() != static_cast<size_t>(modelDimension))
        {
            result.error = "invalid whole-model layer shape at layer " +
                std::to_string(layerIndex);
            cudaEventDestroy(start);
            cudaEventDestroy(stop);
            return result;
        }

        DeviceFloatBuffer deviceAttentionNormGain;
        DeviceFloatBuffer deviceWq;
        DeviceFloatBuffer deviceWk;
        DeviceFloatBuffer deviceWv;
        DeviceFloatBuffer deviceWo;
        DeviceFloatBuffer deviceFfnNormGain;
        DeviceFloatBuffer deviceWUp;
        DeviceFloatBuffer deviceBUp;
        DeviceFloatBuffer deviceWDown;
        DeviceFloatBuffer deviceBDown;
        if (!UploadLayerBuffer(deviceAttentionNormGain, layer.attentionNormGain, result) ||
            !UploadLayerBuffer(deviceWq, layer.wq, result) ||
            !UploadLayerBuffer(deviceWk, layer.wk, result) ||
            !UploadLayerBuffer(deviceWv, layer.wv, result) ||
            !UploadLayerBuffer(deviceWo, layer.wo, result) ||
            !UploadLayerBuffer(deviceFfnNormGain, layer.ffnNormGain, result) ||
            !UploadLayerBuffer(deviceWUp, layer.wUp, result) ||
            !UploadLayerBuffer(deviceBUp, layer.bUp, result) ||
            !UploadLayerBuffer(deviceWDown, layer.wDown, result) ||
            !UploadLayerBuffer(deviceBDown, layer.bDown, result))
        {
            cudaEventDestroy(start);
            cudaEventDestroy(stop);
            return result;
        }

        RmsNormForwardKernel<<<activationBlocks, THREAD_COUNT>>>(
            deviceState.data,
            deviceAttentionNormGain.data,
            deviceNorm.data,
            tokenCount,
            modelDimension,
            model.rmsNormEpsilon);
        const std::string tracePrefix = "trace.layer" + std::to_string(layerIndex) + ".";
        if (!DownloadTrace(deviceNorm, tracePrefix + "attention_norm", result))
        {
            cudaEventDestroy(start);
            cudaEventDestroy(stop);
            return result;
        }

        const bool attentionPassed = useFlashAttention
            ? RunAttentionForwardFlash(
                deviceNorm, deviceWq, deviceWk, deviceWv, deviceWo,
                deviceQuery, deviceKey, deviceValue, deviceContext,
                deviceLogSumExp, deviceAttentionDelta,
                tokenCount, modelDimension, headCount, result.error)
            : RunAttentionForwardCublas(
                deviceNorm, deviceWq, deviceWk, deviceWv, deviceWo,
                deviceQuery, deviceKey, deviceValue, deviceProbabilities,
                deviceContext, deviceAttentionDelta,
                tokenCount, modelDimension, headCount, result.error);
        if (!attentionPassed)
        {
            cudaEventDestroy(start);
            cudaEventDestroy(stop);
            return result;
        }
        if (useFlashAttention &&
            (!DownloadTrace(deviceQuery, tracePrefix + "attention_query", result) ||
                !DownloadTrace(deviceKey, tracePrefix + "attention_key", result) ||
                !DownloadTrace(deviceValue, tracePrefix + "attention_value", result) ||
                !DownloadTrace(
                    deviceLogSumExp,
                    tracePrefix + "attention_lse",
                    result)))
        {
            cudaEventDestroy(start);
            cudaEventDestroy(stop);
            return result;
        }
        if (!DownloadTrace(deviceAttentionDelta, tracePrefix + "attention_delta", result))
        {
            cudaEventDestroy(start);
            cudaEventDestroy(stop);
            return result;
        }
        AddInPlaceKernel<<<activationBlocks, THREAD_COUNT>>>(
            deviceState.data,
            deviceAttentionDelta.data,
            static_cast<int>(activationCount));
        if (!DownloadTrace(deviceState, tracePrefix + "post_attention_residual", result))
        {
            cudaEventDestroy(start);
            cudaEventDestroy(stop);
            return result;
        }

        RmsNormForwardKernel<<<activationBlocks, THREAD_COUNT>>>(
            deviceState.data,
            deviceFfnNormGain.data,
            deviceNorm.data,
            tokenCount,
            modelDimension,
            model.rmsNormEpsilon);
        if (!DownloadTrace(deviceNorm, tracePrefix + "ffn_norm", result))
        {
            cudaEventDestroy(start);
            cudaEventDestroy(stop);
            return result;
        }
        if (!RunFfnForwardCublas(
                deviceNorm, deviceWUp, deviceBUp, deviceWDown, deviceBDown,
                deviceFfnHidden, deviceFfnDelta,
                tokenCount, modelDimension, ffDimension, result.error))
        {
            cudaEventDestroy(start);
            cudaEventDestroy(stop);
            return result;
        }
        if (!DownloadTrace(deviceFfnDelta, tracePrefix + "ffn_delta", result))
        {
            cudaEventDestroy(start);
            cudaEventDestroy(stop);
            return result;
        }
        AddInPlaceKernel<<<activationBlocks, THREAD_COUNT>>>(
            deviceState.data,
            deviceFfnDelta.data,
            static_cast<int>(activationCount));
        if (!DownloadTrace(deviceState, tracePrefix + "post_ffn_residual", result))
        {
            cudaEventDestroy(start);
            cudaEventDestroy(stop);
            return result;
        }
    }

    const int finalNormBlocks =
        (static_cast<int>(finalNormCount) + THREAD_COUNT - 1) / THREAD_COUNT;
    RmsNormForwardKernel<<<finalNormBlocks, THREAD_COUNT>>>(
        deviceState.data,
        deviceFinalNormGain.data,
        deviceFinalNorm.data,
        activeTokenCount,
        modelDimension,
        model.rmsNormEpsilon);
    if (!DownloadTrace(deviceFinalNorm, "trace.final_norm", result))
    {
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        return result;
    }
    cublasHandle_t handle = nullptr;
    if (!ReusableCublasHandle::Instance().Get(handle, result.error) ||
        !RunTiedOutputForwardCublas(
            handle, deviceFinalNorm, deviceEmbedding, deviceLogits,
            activeTokenCount, model.vocabSize, modelDimension, result.error))
    {
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        return result;
    }
    if (!DownloadTrace(deviceLogits, "trace.logits", result))
    {
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        return result;
    }
    const int lossBlocks = (activeTokenCount + THREAD_COUNT - 1) / THREAD_COUNT;
    CrossEntropyBatchKernel<<<lossBlocks, THREAD_COUNT>>>(
        deviceLogits.data,
        deviceTokens.data,
        deviceTokenLosses.data,
        activeTokenCount,
        model.vocabSize);
    if (!DownloadTrace(deviceTokenLosses, "trace.token_losses", result))
    {
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        return result;
    }
    MeanLossKernel<<<1, 1>>>(
        deviceTokenLosses.data,
        deviceMeanLoss.data,
        activeTokenCount);

    CudaTransformerTensorResult timingResult;
    const bool kernelPassed = FinishTimedKernel(start, stop, timingResult);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    if (!kernelPassed)
    {
        result.error = timingResult.error;
        return result;
    }
    result.elapsedMilliseconds = timingResult.elapsedMilliseconds;
    std::vector<float> lossValues;
    if (!deviceMeanLoss.Download(lossValues, result.error))
    {
        return result;
    }
    result.loss = lossValues[0];
    result.traces["output.loss"] = lossValues;
    result.success = true;
    return result;
}

CudaTransformerBackwardResult CudaDenseTransformerReference::RunWholeModelBackward(
    const CudaDenseTransformerModel& model,
    const std::vector<int>& tokens,
    int deviceIndex,
    bool useFlashAttention,
    const CudaWholeModelForwardResult* preparedForward)
{
    CudaTransformerBackwardResult result;
    CudaWholeModelForwardResult ownedForward;
    const CudaWholeModelForwardResult* forward = preparedForward;
    if (forward == nullptr)
    {
        ownedForward = RunWholeModelForward(
            model,
            tokens,
            deviceIndex,
            useFlashAttention);
        forward = &ownedForward;
    }
    else
    {
        result.usedPreparedForward = true;
    }
    if (!forward->success || forward->deviceIndex != deviceIndex)
    {
        result.error = "whole-model forward prerequisite failed: " + forward->error;
        return result;
    }
    result.deviceIndex = forward->deviceIndex;
    result.deviceName = forward->deviceName;

    const int tokenCount = static_cast<int>(tokens.size());
    const int activeTokenCount = tokenCount - 1;
    const int modelDimension = model.modelDimension;
    const int ffDimension = model.ffDimension;
    const int headCount = model.headCount;
    const size_t activationCount = static_cast<size_t>(tokenCount) * modelDimension;
    const size_t activeActivationCount =
        static_cast<size_t>(activeTokenCount) * modelDimension;
    const size_t matrixCount = static_cast<size_t>(modelDimension) * modelDimension;
    const size_t logitsCount = static_cast<size_t>(activeTokenCount) * model.vocabSize;
    const size_t probabilityCount =
        static_cast<size_t>(tokenCount) * headCount * tokenCount;

    DeviceIntBuffer deviceTokens;
    DeviceFloatBuffer deviceEmbedding;
    DeviceFloatBuffer deviceFinalNormGain;
    DeviceFloatBuffer deviceFinalState;
    DeviceFloatBuffer deviceFinalNorm;
    DeviceFloatBuffer deviceLogits;
    DeviceFloatBuffer deviceLogitsGradient;
    DeviceFloatBuffer deviceFinalNormGradient;
    DeviceFloatBuffer deviceEmbeddingGradient;
    DeviceFloatBuffer deviceStateGradient;
    DeviceFloatBuffer deviceFinalNormGainGradient;
    const std::string finalStateTrace =
        "trace.layer" + std::to_string(model.layerCount - 1) + ".post_ffn_residual";
    if (!deviceTokens.Allocate(tokens.size(), result.error) ||
        !deviceTokens.Upload(tokens, result.error) ||
        !UploadBackwardBuffer(deviceEmbedding, model.tokenEmbedding, result) ||
        !UploadBackwardBuffer(deviceFinalNormGain, model.finalNormGain, result) ||
        !UploadBackwardBuffer(deviceFinalState, forward->traces.at(finalStateTrace), result) ||
        !UploadBackwardBuffer(deviceFinalNorm, forward->traces.at("trace.final_norm"), result) ||
        !UploadBackwardBuffer(deviceLogits, forward->traces.at("trace.logits"), result) ||
        !deviceLogitsGradient.Allocate(logitsCount, result.error) ||
        !deviceFinalNormGradient.Allocate(activeActivationCount, result.error) ||
        !deviceEmbeddingGradient.Allocate(model.tokenEmbedding.size(), result.error) ||
        !deviceStateGradient.Allocate(activationCount, result.error) ||
        !deviceFinalNormGainGradient.Allocate(model.finalNormGain.size(), result.error) ||
        !deviceStateGradient.Zero(result.error))
    {
        return result;
    }

    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    if (cudaEventCreate(&start) != cudaSuccess || cudaEventCreate(&stop) != cudaSuccess)
    {
        if (start != nullptr) cudaEventDestroy(start);
        if (stop != nullptr) cudaEventDestroy(stop);
        result.error = "failed to create CUDA timing events";
        return result;
    }
    cudaEventRecord(start);

    float attentionMilliseconds = 0.0f;
    float ropeMilliseconds = 0.0f;
    float outputProjectionMilliseconds = 0.0f;
    float ffnMilliseconds = 0.0f;
    float embeddingMilliseconds = 0.0f;
    float rmsNormMilliseconds = 0.0f;
    CudaEventAccumulator breakdownTimer = CudaEventAccumulator::Create();
    const int lossBlocks = (activeTokenCount + THREAD_COUNT - 1) / THREAD_COUNT;
    CrossEntropyBatchBackwardKernel<<<lossBlocks, THREAD_COUNT>>>(
        deviceLogits.data,
        deviceTokens.data,
        deviceLogitsGradient.data,
        activeTokenCount,
        model.vocabSize);
    cublasHandle_t handle = nullptr;
    if (!ReusableCublasHandle::Instance().Get(handle, result.error) ||
        !RunTiedOutputBackwardCublas(
            handle, deviceFinalNorm, deviceEmbedding, deviceLogitsGradient,
            deviceFinalNormGradient, deviceEmbeddingGradient,
            activeTokenCount, model.vocabSize, modelDimension, result.error))
    {
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        return result;
    }
    RmsNormBackwardKernel<<<activeTokenCount, THREAD_COUNT>>>(
        deviceFinalState.data,
        deviceFinalNormGain.data,
        deviceFinalNormGradient.data,
        deviceStateGradient.data,
        deviceFinalNormGainGradient.data,
        activeTokenCount,
        modelDimension,
        model.rmsNormEpsilon);

    for (int layerIndex = model.layerCount - 1; layerIndex >= 0; --layerIndex)
    {
        const CudaDenseTransformerLayer& layer = model.layers[static_cast<size_t>(layerIndex)];
        const std::string tracePrefix = "trace.layer" + std::to_string(layerIndex) + ".";
        const std::string parameterPrefix = "grad.layer" + std::to_string(layerIndex) + ".";
        const std::string preAttentionTrace = layerIndex == 0
            ? "trace.embedding_residual"
            : "trace.layer" + std::to_string(layerIndex - 1) + ".post_ffn_residual";

        DeviceFloatBuffer devicePreAttentionState;
        DeviceFloatBuffer deviceAttentionNorm;
        DeviceFloatBuffer devicePostAttentionState;
        DeviceFloatBuffer deviceFfnNorm;
        DeviceFloatBuffer deviceAttentionNormGain;
        DeviceFloatBuffer deviceWq;
        DeviceFloatBuffer deviceWk;
        DeviceFloatBuffer deviceWv;
        DeviceFloatBuffer deviceWo;
        DeviceFloatBuffer deviceFfnNormGain;
        DeviceFloatBuffer deviceWUp;
        DeviceFloatBuffer deviceBUp;
        DeviceFloatBuffer deviceWDown;
        DeviceFloatBuffer deviceResidualGradient;
        DeviceFloatBuffer deviceNormGradient;
        DeviceFloatBuffer deviceRmsInputGradient;
        DeviceFloatBuffer deviceAttentionNormGainGradient;
        DeviceFloatBuffer deviceFfnNormGainGradient;
        DeviceFloatBuffer deviceWqGradient;
        DeviceFloatBuffer deviceWkGradient;
        DeviceFloatBuffer deviceWvGradient;
        DeviceFloatBuffer deviceWoGradient;
        DeviceFloatBuffer deviceWUpGradient;
        DeviceFloatBuffer deviceBUpGradient;
        DeviceFloatBuffer deviceWDownGradient;
        DeviceFloatBuffer deviceBDownGradient;
        DeviceFloatBuffer devicePreActivation;
        DeviceFloatBuffer deviceHidden;
        DeviceFloatBuffer deviceQuery;
        DeviceFloatBuffer deviceKey;
        DeviceFloatBuffer deviceValue;
        DeviceFloatBuffer deviceLogSumExp;
        DeviceFloatBuffer deviceProbabilities;
        DeviceFloatBuffer deviceContext;
        DeviceFloatBuffer deviceQueryGradient;
        DeviceFloatBuffer deviceKeyGradient;
        DeviceFloatBuffer deviceValueGradient;
        DeviceFloatBuffer deviceContextGradient;

        if (!UploadBackwardBuffer(
                devicePreAttentionState, forward->traces.at(preAttentionTrace), result) ||
            !UploadBackwardBuffer(
                deviceAttentionNorm, forward->traces.at(tracePrefix + "attention_norm"), result) ||
            !UploadBackwardBuffer(
                devicePostAttentionState,
                forward->traces.at(tracePrefix + "post_attention_residual"), result) ||
            !UploadBackwardBuffer(
                deviceFfnNorm, forward->traces.at(tracePrefix + "ffn_norm"), result) ||
            !UploadBackwardBuffer(deviceAttentionNormGain, layer.attentionNormGain, result) ||
            !UploadBackwardBuffer(deviceWq, layer.wq, result) ||
            !UploadBackwardBuffer(deviceWk, layer.wk, result) ||
            !UploadBackwardBuffer(deviceWv, layer.wv, result) ||
            !UploadBackwardBuffer(deviceWo, layer.wo, result) ||
            !UploadBackwardBuffer(deviceFfnNormGain, layer.ffnNormGain, result) ||
            !UploadBackwardBuffer(deviceWUp, layer.wUp, result) ||
            !UploadBackwardBuffer(deviceBUp, layer.bUp, result) ||
            !UploadBackwardBuffer(deviceWDown, layer.wDown, result) ||
            !deviceResidualGradient.Allocate(activationCount, result.error) ||
            !deviceNormGradient.Allocate(activationCount, result.error) ||
            !deviceRmsInputGradient.Allocate(activationCount, result.error) ||
            !deviceAttentionNormGainGradient.Allocate(
                static_cast<size_t>(modelDimension), result.error) ||
            !deviceFfnNormGainGradient.Allocate(
                static_cast<size_t>(modelDimension), result.error) ||
            !deviceWqGradient.Allocate(matrixCount, result.error) ||
            !deviceWkGradient.Allocate(matrixCount, result.error) ||
            !deviceWvGradient.Allocate(matrixCount, result.error) ||
            !deviceWoGradient.Allocate(matrixCount, result.error) ||
            !deviceWUpGradient.Allocate(layer.wUp.size(), result.error) ||
            !deviceBUpGradient.Allocate(layer.bUp.size(), result.error) ||
            !deviceWDownGradient.Allocate(layer.wDown.size(), result.error) ||
            !deviceBDownGradient.Allocate(layer.bDown.size(), result.error) ||
            !devicePreActivation.Allocate(
                static_cast<size_t>(tokenCount) * ffDimension, result.error) ||
            !deviceHidden.Allocate(
                static_cast<size_t>(tokenCount) * ffDimension, result.error) ||
            !deviceContext.Allocate(activationCount, result.error) ||
            !deviceQueryGradient.Allocate(activationCount, result.error) ||
            !deviceKeyGradient.Allocate(activationCount, result.error) ||
            !deviceValueGradient.Allocate(activationCount, result.error) ||
            !deviceContextGradient.Allocate(activationCount, result.error) ||
            !CopyDeviceBuffer(
                deviceStateGradient, deviceResidualGradient, activationCount, result.error))
        {
            cudaEventDestroy(start);
            cudaEventDestroy(stop);
            return result;
        }

        if (useFlashAttention)
        {
            if (!UploadBackwardBuffer(
                    deviceQuery,
                    forward->traces.at(tracePrefix + "attention_query"),
                    result) ||
                !UploadBackwardBuffer(
                    deviceKey,
                    forward->traces.at(tracePrefix + "attention_key"),
                    result) ||
                !UploadBackwardBuffer(
                    deviceValue,
                    forward->traces.at(tracePrefix + "attention_value"),
                    result) ||
                !UploadBackwardBuffer(
                    deviceLogSumExp,
                    forward->traces.at(tracePrefix + "attention_lse"),
                    result))
            {
                cudaEventDestroy(start);
                cudaEventDestroy(stop);
                return result;
            }
        }
        else if (!deviceQuery.Allocate(activationCount, result.error) ||
            !deviceKey.Allocate(activationCount, result.error) ||
            !deviceValue.Allocate(activationCount, result.error) ||
            !deviceProbabilities.Allocate(probabilityCount, result.error))
        {
            cudaEventDestroy(start);
            cudaEventDestroy(stop);
            return result;
        }

        if (useFlashAttention && !breakdownTimer.Begin(result.error))
        {
            cudaEventDestroy(start);
            cudaEventDestroy(stop);
            return result;
        }
        const bool ffnPassed = RunFfnBackwardCublas(
                deviceFfnNorm, deviceWUp, deviceBUp, deviceWDown,
                deviceStateGradient, devicePreActivation, deviceHidden,
                deviceNormGradient, deviceWUpGradient, deviceBUpGradient,
                deviceWDownGradient, deviceBDownGradient,
                tokenCount, modelDimension, ffDimension, result.error);
        if (!ffnPassed ||
            (useFlashAttention &&
                !breakdownTimer.End(ffnMilliseconds, result.error)))
        {
            cudaEventDestroy(start);
            cudaEventDestroy(stop);
            return result;
        }
        if (useFlashAttention && !breakdownTimer.Begin(result.error))
        {
            cudaEventDestroy(start);
            cudaEventDestroy(stop);
            return result;
        }
        RmsNormBackwardKernel<<<tokenCount, THREAD_COUNT>>>(
            devicePostAttentionState.data,
            deviceFfnNormGain.data,
            deviceNormGradient.data,
            deviceRmsInputGradient.data,
            deviceFfnNormGainGradient.data,
            tokenCount,
            modelDimension,
            model.rmsNormEpsilon);
        const int activationBlocks =
            (static_cast<int>(activationCount) + THREAD_COUNT - 1) / THREAD_COUNT;
        AddInPlaceKernel<<<activationBlocks, THREAD_COUNT>>>(
            deviceResidualGradient.data,
            deviceRmsInputGradient.data,
            static_cast<int>(activationCount));
        if (useFlashAttention &&
            !breakdownTimer.End(rmsNormMilliseconds, result.error))
        {
            cudaEventDestroy(start);
            cudaEventDestroy(stop);
            return result;
        }

        const bool attentionPassed = useFlashAttention
            ? RunAttentionBackwardFlash(
                deviceAttentionNorm,
                deviceWq,
                deviceWk,
                deviceWv,
                deviceWo,
                deviceResidualGradient,
                deviceQuery,
                deviceKey,
                deviceValue,
                deviceLogSumExp,
                deviceContext,
                deviceQueryGradient,
                deviceKeyGradient,
                deviceValueGradient,
                deviceContextGradient,
                deviceNormGradient,
                deviceWqGradient,
                deviceWkGradient,
                deviceWvGradient,
                deviceWoGradient,
                tokenCount,
                modelDimension,
                headCount,
                attentionMilliseconds,
                ropeMilliseconds,
                outputProjectionMilliseconds,
                result.error)
            : RunAttentionBackwardCublas(
                deviceAttentionNorm, deviceWq, deviceWk, deviceWv, deviceWo,
                deviceResidualGradient, deviceQuery, deviceKey, deviceValue,
                deviceProbabilities, deviceContext, deviceQueryGradient,
                deviceKeyGradient, deviceValueGradient, deviceContextGradient,
                deviceNormGradient, deviceWqGradient, deviceWkGradient,
                deviceWvGradient, deviceWoGradient,
                tokenCount, modelDimension, headCount, result.error);
        if (!attentionPassed)
        {
            cudaEventDestroy(start);
            cudaEventDestroy(stop);
            return result;
        }
        if (useFlashAttention && !breakdownTimer.Begin(result.error))
        {
            cudaEventDestroy(start);
            cudaEventDestroy(stop);
            return result;
        }
        RmsNormBackwardKernel<<<tokenCount, THREAD_COUNT>>>(
            devicePreAttentionState.data,
            deviceAttentionNormGain.data,
            deviceNormGradient.data,
            deviceRmsInputGradient.data,
            deviceAttentionNormGainGradient.data,
            tokenCount,
            modelDimension,
            model.rmsNormEpsilon);
        if (!CopyDeviceBuffer(
                deviceResidualGradient, deviceStateGradient, activationCount, result.error))
        {
            cudaEventDestroy(start);
            cudaEventDestroy(stop);
            return result;
        }
        AddInPlaceKernel<<<activationBlocks, THREAD_COUNT>>>(
            deviceStateGradient.data,
            deviceRmsInputGradient.data,
            static_cast<int>(activationCount));
        if (useFlashAttention &&
            !breakdownTimer.End(rmsNormMilliseconds, result.error))
        {
            cudaEventDestroy(start);
            cudaEventDestroy(stop);
            return result;
        }

        if (!DownloadGradient(
                deviceAttentionNormGainGradient,
                parameterPrefix + "attention_norm_gain",
                result) ||
            !DownloadGradient(deviceWqGradient, parameterPrefix + "wq", result) ||
            !DownloadGradient(deviceWkGradient, parameterPrefix + "wk", result) ||
            !DownloadGradient(deviceWvGradient, parameterPrefix + "wv", result) ||
            !DownloadGradient(deviceWoGradient, parameterPrefix + "wo", result) ||
            !DownloadGradient(
                deviceFfnNormGainGradient,
                parameterPrefix + "ffn_norm_gain",
                result) ||
            !DownloadGradient(deviceWUpGradient, parameterPrefix + "w_up", result) ||
            !DownloadGradient(deviceBUpGradient, parameterPrefix + "b_up", result) ||
            !DownloadGradient(deviceWDownGradient, parameterPrefix + "w_down", result) ||
            !DownloadGradient(deviceBDownGradient, parameterPrefix + "b_down", result))
        {
            cudaEventDestroy(start);
            cudaEventDestroy(stop);
            return result;
        }
    }

    if (useFlashAttention && !breakdownTimer.Begin(result.error))
    {
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        return result;
    }
    EmbeddingLookupBackwardKernel<<<1, 1>>>(
        deviceTokens.data,
        deviceStateGradient.data,
        deviceEmbeddingGradient.data,
        tokenCount,
        modelDimension);
    if (useFlashAttention &&
        !breakdownTimer.End(embeddingMilliseconds, result.error))
    {
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        return result;
    }
    CudaTransformerTensorResult timingResult;
    const bool kernelPassed = FinishTimedKernel(start, stop, timingResult);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    if (!kernelPassed)
    {
        result.error = timingResult.error;
        return result;
    }
    result.elapsedMilliseconds = timingResult.elapsedMilliseconds;
    if (useFlashAttention)
    {
        result.timingMilliseconds["attention_dq_dk_dv"] = attentionMilliseconds;
        result.timingMilliseconds["attention_rope"] = ropeMilliseconds;
        result.timingMilliseconds["attention_output_projection"] =
            outputProjectionMilliseconds;
        result.timingMilliseconds["ffn_gradients"] = ffnMilliseconds;
        result.timingMilliseconds["embedding_gradient"] = embeddingMilliseconds;
        result.timingMilliseconds["rmsnorm_gradients"] = rmsNormMilliseconds;
        const float categorizedMilliseconds = attentionMilliseconds +
            ropeMilliseconds + outputProjectionMilliseconds + ffnMilliseconds +
            embeddingMilliseconds + rmsNormMilliseconds;
        result.timingMilliseconds["other"] = fmaxf(
            0.0f,
            result.elapsedMilliseconds - categorizedMilliseconds);
    }
    if (!DownloadGradient(deviceEmbeddingGradient, "grad.embedding", result) ||
        !DownloadGradient(
            deviceFinalNormGainGradient, "grad.final_norm_gain", result))
    {
        return result;
    }

    result.success = true;
    return result;
}

} // namespace Mina::Slm::Transformer
