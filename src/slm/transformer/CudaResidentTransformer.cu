#include "slm/transformer/CudaResidentTransformer.h"
#include "CudaResidentTransformerInternal.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace Mina::Slm::Transformer
{
namespace
{

#if defined(MINA_RESIDENT_PROFILE) && MINA_RESIDENT_PROFILE
constexpr bool RESIDENT_PROFILE_ENABLED = true;
#else
constexpr bool RESIDENT_PROFILE_ENABLED = false;
#endif

constexpr int THREAD_COUNT = 256;
constexpr int FLASH_QUERY_TILE = 32;
constexpr int FLASH_KEY_TILE = 32;
constexpr int RESIDENT_BACKWARD_QUERY_TILE = 32;
constexpr int RESIDENT_BACKWARD_KEY_TILE = 32;
constexpr int WMMA64_QUERY_TILE = 64;
constexpr int WMMA64_KEY_TILE = 64;
constexpr int WMMA64_BACKWARD_QUERY_TILE = 64;
constexpr int WMMA64_BACKWARD_KEY_TILE = 64;
constexpr int FLASH_WARPS_PER_BLOCK = 8;
constexpr int FLASH_MAX_HEAD_DIMENSION = 64;
constexpr int WMMA_TILE_DIMENSION = 16;
constexpr int WMMA64_THREAD_COUNT = 512;

enum class ResidentGemmPrecision
{
    Fp32 = 0,
    Fp16TensorOp
};

struct ResidentMixedPrecisionConfig
{
    ResidentGemmPrecision gemmPrecision = ResidentGemmPrecision::Fp32;
    int computeCapabilityMajor = 0;
    int computeCapabilityMinor = 0;
};

bool SupportsResidentFp16TensorOps(int major, int minor)
{
    if (major == 8 && minor == 6)
    {
        return true;
    }
    if (major == 8 && minor == 9)
    {
        return true;
    }
    return major >= 9;
}

ResidentMixedPrecisionConfig MakeResidentMixedPrecisionConfig(
    const cudaDeviceProp& properties)
{
    ResidentMixedPrecisionConfig config;
    config.computeCapabilityMajor = properties.major;
    config.computeCapabilityMinor = properties.minor;
    config.gemmPrecision =
        SupportsResidentFp16TensorOps(properties.major, properties.minor)
        ? ResidentGemmPrecision::Fp16TensorOp
        : ResidentGemmPrecision::Fp32;
    return config;
}

__device__ __forceinline__ float FlashHalfMultiply(float left, float right)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    // sm90+: BF16 exists, but this task intentionally keeps FP16.
    return __half2float(__hmul(__float2half_rn(left), __float2half_rn(right)));
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    // sm80-sm89: FP16 tensor-core-capable path.
    return __half2float(__hmul(__float2half_rn(left), __float2half_rn(right)));
#else
    return left * right;
#endif
}

__device__ __forceinline__ float FlashHalfFma(
    float accumulator,
    float left,
    float right)
{
    return accumulator + FlashHalfMultiply(left, right);
}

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

__device__ __forceinline__ void LoadHalfTileFromGlobal(
    const float* source,
    __half* destination,
    int tileRows,
    int headDimension,
    int batchBaseToken,
    int tokenStart,
    int sequenceLength,
    int modelDimension,
    int head)
{
    for (int index = threadIdx.x;
        index < tileRows * headDimension;
        index += blockDim.x)
    {
        const int row = index / headDimension;
        const int dimension = index % headDimension;
        const int localToken = tokenStart + row;
        const int globalToken = batchBaseToken + localToken;
        const float value = localToken < sequenceLength
            ? source[
                globalToken * modelDimension +
                head * headDimension +
                dimension]
            : 0.0f;
        destination[index] = __float2half_rn(value);
    }
}

__device__ __forceinline__ void ComputeWmmaScoreTile32x32x64(
    const __half* queryTile,
    const __half* keyTile,
    float* scoreTile,
    int headDimension)
{
    namespace wmma = nvcuda::wmma;

    const int warp = static_cast<int>(threadIdx.x / 32);
    if (warp >= 4)
    {
        return;
    }

    const int tileRow = warp / 2;
    const int tileColumn = warp % 2;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> accumulator;
    wmma::fill_fragment(accumulator, 0.0f);
    for (int kk = 0; kk < headDimension; kk += WMMA_TILE_DIMENSION)
    {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> queryFragment;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> keyFragment;
        wmma::load_matrix_sync(
            queryFragment,
            queryTile + tileRow * WMMA_TILE_DIMENSION * headDimension + kk,
            headDimension);
        wmma::load_matrix_sync(
            keyFragment,
            keyTile + tileColumn * WMMA_TILE_DIMENSION * headDimension + kk,
            headDimension);
        wmma::mma_sync(accumulator, queryFragment, keyFragment, accumulator);
    }
    wmma::store_matrix_sync(
        scoreTile +
            tileRow * WMMA_TILE_DIMENSION * FLASH_KEY_TILE +
            tileColumn * WMMA_TILE_DIMENSION,
        accumulator,
        FLASH_KEY_TILE,
        wmma::mem_row_major);
}

template<int QueryTileRows, int KeyTileColumns>
__device__ __forceinline__ void ComputeWmmaScoreTile(
    const __half* queryTile,
    const __half* keyTile,
    float* scoreTile,
    int headDimension)
{
    namespace wmma = nvcuda::wmma;

    constexpr int TileRowsPerWarp = QueryTileRows / WMMA_TILE_DIMENSION;
    constexpr int TileColumnsPerWarp = KeyTileColumns / WMMA_TILE_DIMENSION;
    constexpr int WarpCount = TileRowsPerWarp * TileColumnsPerWarp;

    const int warp = static_cast<int>(threadIdx.x / 32);
    if (warp >= WarpCount)
    {
        return;
    }

    const int tileRow = warp / TileColumnsPerWarp;
    const int tileColumn = warp % TileColumnsPerWarp;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> accumulator;
    wmma::fill_fragment(accumulator, 0.0f);
    for (int kk = 0; kk < headDimension; kk += WMMA_TILE_DIMENSION)
    {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> queryFragment;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> keyFragment;
        wmma::load_matrix_sync(
            queryFragment,
            queryTile + tileRow * WMMA_TILE_DIMENSION * headDimension + kk,
            headDimension);
        wmma::load_matrix_sync(
            keyFragment,
            keyTile + tileColumn * WMMA_TILE_DIMENSION * headDimension + kk,
            headDimension);
        wmma::mma_sync(accumulator, queryFragment, keyFragment, accumulator);
    }
    wmma::store_matrix_sync(
        scoreTile +
            tileRow * WMMA_TILE_DIMENSION * KeyTileColumns +
            tileColumn * WMMA_TILE_DIMENSION,
        accumulator,
        KeyTileColumns,
        wmma::mem_row_major);
}

__device__ __forceinline__ void ComputeWmmaProductTile32x32x64(
    const __half* leftTile,
    const __half* rightTile,
    float* outputTile)
{
    namespace wmma = nvcuda::wmma;

    const int warp = static_cast<int>(threadIdx.x / 32);
    if (warp >= 8)
    {
        return;
    }

    const int tileRow = warp / 4;
    const int tileColumn = warp % 4;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> accumulator;
    wmma::fill_fragment(accumulator, 0.0f);
    for (int kk = 0; kk < FLASH_KEY_TILE; kk += WMMA_TILE_DIMENSION)
    {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> leftFragment;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> rightFragment;
        wmma::load_matrix_sync(
            leftFragment,
            leftTile + tileRow * WMMA_TILE_DIMENSION * FLASH_KEY_TILE + kk,
            FLASH_KEY_TILE);
        wmma::load_matrix_sync(
            rightFragment,
            rightTile + kk * FLASH_MAX_HEAD_DIMENSION + tileColumn * WMMA_TILE_DIMENSION,
            FLASH_MAX_HEAD_DIMENSION);
        wmma::mma_sync(accumulator, leftFragment, rightFragment, accumulator);
    }
    wmma::store_matrix_sync(
        outputTile +
            tileRow * WMMA_TILE_DIMENSION * FLASH_MAX_HEAD_DIMENSION +
            tileColumn * WMMA_TILE_DIMENSION,
        accumulator,
        FLASH_MAX_HEAD_DIMENSION,
        wmma::mem_row_major);
}

template<int LeftTileRows, int InnerDimension, int OutputColumns>
__device__ __forceinline__ void ComputeWmmaProductTile(
    const __half* leftTile,
    const __half* rightTile,
    float* outputTile)
{
    namespace wmma = nvcuda::wmma;

    constexpr int TileRowsPerWarp = LeftTileRows / WMMA_TILE_DIMENSION;
    constexpr int TileColumnsPerWarp = OutputColumns / WMMA_TILE_DIMENSION;
    constexpr int WarpCount = TileRowsPerWarp * TileColumnsPerWarp;

    const int warp = static_cast<int>(threadIdx.x / 32);
    if (warp >= WarpCount)
    {
        return;
    }

    const int tileRow = warp / TileColumnsPerWarp;
    const int tileColumn = warp % TileColumnsPerWarp;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> accumulator;
    wmma::fill_fragment(accumulator, 0.0f);
    for (int kk = 0; kk < InnerDimension; kk += WMMA_TILE_DIMENSION)
    {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> leftFragment;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> rightFragment;
        wmma::load_matrix_sync(
            leftFragment,
            leftTile + tileRow * WMMA_TILE_DIMENSION * InnerDimension + kk,
            InnerDimension);
        wmma::load_matrix_sync(
            rightFragment,
            rightTile + kk * OutputColumns + tileColumn * WMMA_TILE_DIMENSION,
            OutputColumns);
        wmma::mma_sync(accumulator, leftFragment, rightFragment, accumulator);
    }
    wmma::store_matrix_sync(
        outputTile +
            tileRow * WMMA_TILE_DIMENSION * OutputColumns +
            tileColumn * WMMA_TILE_DIMENSION,
        accumulator,
        OutputColumns,
        wmma::mem_row_major);
}

__device__ __forceinline__ void TransposeHalfTile32(
    const __half* source,
    __half* destination)
{
    for (int index = threadIdx.x;
         index < FLASH_QUERY_TILE * FLASH_KEY_TILE;
         index += blockDim.x)
    {
        const int row = index / FLASH_KEY_TILE;
        const int column = index % FLASH_KEY_TILE;
        destination[column * FLASH_QUERY_TILE + row] =
            source[row * FLASH_KEY_TILE + column];
    }
}

template<int RowCount, int ColumnCount>
__device__ __forceinline__ void TransposeHalfTile(
    const __half* source,
    __half* destination)
{
    for (int index = threadIdx.x;
         index < RowCount * ColumnCount;
         index += blockDim.x)
    {
        const int row = index / ColumnCount;
        const int column = index % ColumnCount;
        destination[column * RowCount + row] =
            source[row * ColumnCount + column];
    }
}

template<typename T>
__device__ __forceinline__ T* AdvanceSharedPointer(
    unsigned char*& sharedBytes,
    size_t elementCount)
{
    T* pointer = reinterpret_cast<T*>(sharedBytes);
    sharedBytes += sizeof(T) * elementCount;
    return pointer;
}

constexpr size_t ForwardWmma64SharedBytes()
{
    return
        sizeof(__half) * (
            WMMA64_QUERY_TILE * FLASH_MAX_HEAD_DIMENSION +
            WMMA64_KEY_TILE * FLASH_MAX_HEAD_DIMENSION +
            WMMA64_KEY_TILE * FLASH_MAX_HEAD_DIMENSION +
            WMMA64_QUERY_TILE * WMMA64_KEY_TILE) +
        sizeof(float) * (
            WMMA64_QUERY_TILE * WMMA64_KEY_TILE +
            WMMA64_QUERY_TILE * FLASH_MAX_HEAD_DIMENSION +
            WMMA64_QUERY_TILE * FLASH_MAX_HEAD_DIMENSION +
            WMMA64_QUERY_TILE * 3);
}

constexpr size_t BackwardQueryWmma64SharedBytes()
{
    return
        sizeof(__half) * (
            WMMA64_BACKWARD_QUERY_TILE * FLASH_MAX_HEAD_DIMENSION * 4 +
            WMMA64_BACKWARD_QUERY_TILE * WMMA64_BACKWARD_KEY_TILE) +
        sizeof(float) * (
            WMMA64_BACKWARD_QUERY_TILE * WMMA64_BACKWARD_KEY_TILE * 2 +
            WMMA64_BACKWARD_QUERY_TILE * FLASH_MAX_HEAD_DIMENSION +
            WMMA64_BACKWARD_QUERY_TILE);
}

constexpr size_t BackwardKeyWmma64SharedBytes()
{
    return
        sizeof(__half) * (
            WMMA64_BACKWARD_KEY_TILE * FLASH_MAX_HEAD_DIMENSION * 2 +
            WMMA64_BACKWARD_QUERY_TILE * FLASH_MAX_HEAD_DIMENSION * 2 +
            WMMA64_BACKWARD_QUERY_TILE * WMMA64_BACKWARD_KEY_TILE * 2) +
        sizeof(float) * (
            WMMA64_BACKWARD_QUERY_TILE * WMMA64_BACKWARD_KEY_TILE +
            WMMA64_BACKWARD_KEY_TILE * FLASH_MAX_HEAD_DIMENSION * 2);
}

template<typename Kernel>
bool ConfigureWmma64KernelSharedMemory(
    Kernel kernel,
    size_t sharedBytes,
    const char* kernelName,
    std::string& error)
{
    cudaError_t status = cudaFuncSetAttribute(
        kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(sharedBytes));
    if (status != cudaSuccess)
    {
        error = std::string(kernelName) +
            " shared-memory attribute failed: " +
            std::string(cudaGetErrorString(status));
        return false;
    }

    status = cudaFuncSetAttribute(
        kernel,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100);
    if (status != cudaSuccess)
    {
        error = std::string(kernelName) +
            " shared-memory carveout failed: " +
            std::string(cudaGetErrorString(status));
        return false;
    }

    return true;
}

thread_local ResidentMixedPrecisionConfig g_activeResidentMixedPrecisionConfig;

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
            status = cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH);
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

class ResidentProfileRecorder
{
private:
    struct EventPair
    {
        cudaEvent_t start = nullptr;
        cudaEvent_t stop = nullptr;
    };

public:
    ~ResidentProfileRecorder()
    {
        DestroyEventPair(tokenUpload);
        DestroyEventPair(parameterZero);
        DestroyEventPair(forward);
        DestroyEventPair(forwardResidual);
        DestroyEventPair(tiedOutputForward);
        DestroyEventPair(crossEntropyForward);
        DestroyEventPair(backward);
        DestroyEventPair(backwardAttentionRecompute);
        DestroyEventPair(backwardResidual);
        DestroyEventPair(tiedOutputBackward);
        DestroyEventPair(crossEntropyBackward);
        DestroyEventPair(embeddingBackward);
        DestroyEventPair(workspaceInit);
        DestroyEventPair(optimizer);
        DestroyEventPair(lossDownload);
        for (EventPair& pair : attentionBackward)
        {
            DestroyEventPair(pair);
        }
        for (EventPair& pair : ffnBackward)
        {
            DestroyEventPair(pair);
        }
        for (EventPair& pair : rmsNormBackward)
        {
            DestroyEventPair(pair);
        }
        for (EventPair& pair : rmsNormFinalize)
        {
            DestroyEventPair(pair);
        }
    }

    ResidentProfileRecorder(const ResidentProfileRecorder&) = delete;
    ResidentProfileRecorder& operator=(const ResidentProfileRecorder&) = delete;

public:
    ResidentProfileRecorder() = default;

    bool Initialize(int layerCount, std::string& error)
    {
        if (!RESIDENT_PROFILE_ENABLED)
        {
            return true;
        }
        if (initializedLayerCount == layerCount)
        {
            return true;
        }

        attentionBackward.assign(static_cast<size_t>(layerCount), EventPair{});
        ffnBackward.assign(static_cast<size_t>(layerCount), EventPair{});
        rmsNormBackward.assign(static_cast<size_t>(layerCount), EventPair{});
        rmsNormFinalize.assign(static_cast<size_t>(layerCount), EventPair{});
        if (!CreateEventPair(tokenUpload, error) ||
            !CreateEventPair(parameterZero, error) ||
            !CreateEventPair(forward, error) ||
            !CreateEventPair(forwardResidual, error) ||
            !CreateEventPair(tiedOutputForward, error) ||
            !CreateEventPair(crossEntropyForward, error) ||
            !CreateEventPair(backward, error) ||
            !CreateEventPair(backwardAttentionRecompute, error) ||
            !CreateEventPair(backwardResidual, error) ||
            !CreateEventPair(tiedOutputBackward, error) ||
            !CreateEventPair(crossEntropyBackward, error) ||
            !CreateEventPair(embeddingBackward, error) ||
            !CreateEventPair(workspaceInit, error) ||
            !CreateEventPair(optimizer, error) ||
            !CreateEventPair(lossDownload, error))
        {
            return false;
        }
        for (int layerIndex = 0; layerIndex < layerCount; ++layerIndex)
        {
            if (!CreateEventPair(
                    attentionBackward[static_cast<size_t>(layerIndex)],
                    error) ||
                !CreateEventPair(
                    ffnBackward[static_cast<size_t>(layerIndex)],
                    error) ||
                !CreateEventPair(
                    rmsNormBackward[static_cast<size_t>(layerIndex)],
                    error) ||
                !CreateEventPair(
                    rmsNormFinalize[static_cast<size_t>(layerIndex)],
                    error))
            {
                return false;
            }
        }
        initializedLayerCount = layerCount;
        return true;
    }

    bool BeginTokenUpload(std::string& error)
    {
        return Begin(tokenUpload, error);
    }

    bool EndTokenUpload(std::string& error)
    {
        return End(tokenUpload, error);
    }

    bool BeginParameterZero(std::string& error)
    {
        return Begin(parameterZero, error);
    }

    bool EndParameterZero(std::string& error)
    {
        return End(parameterZero, error);
    }

    bool BeginForward(std::string& error)
    {
        return Begin(forward, error);
    }

    bool EndForward(std::string& error)
    {
        return End(forward, error);
    }

    bool BeginForwardResidual(std::string& error)
    {
        return Begin(forwardResidual, error);
    }

    bool EndForwardResidual(std::string& error)
    {
        return End(forwardResidual, error);
    }

    bool BeginTiedOutputForward(std::string& error)
    {
        return Begin(tiedOutputForward, error);
    }

    bool EndTiedOutputForward(std::string& error)
    {
        return End(tiedOutputForward, error);
    }

    bool BeginCrossEntropyForward(std::string& error)
    {
        return Begin(crossEntropyForward, error);
    }

    bool EndCrossEntropyForward(std::string& error)
    {
        return End(crossEntropyForward, error);
    }

    bool BeginBackward(std::string& error)
    {
        return Begin(backward, error);
    }

    bool EndBackward(std::string& error)
    {
        return End(backward, error);
    }

    bool BeginBackwardAttentionRecompute(std::string& error)
    {
        return Begin(backwardAttentionRecompute, error);
    }

    bool EndBackwardAttentionRecompute(std::string& error)
    {
        return End(backwardAttentionRecompute, error);
    }

    bool BeginBackwardResidual(std::string& error)
    {
        return Begin(backwardResidual, error);
    }

    bool EndBackwardResidual(std::string& error)
    {
        return End(backwardResidual, error);
    }

    bool BeginTiedOutputBackward(std::string& error)
    {
        return Begin(tiedOutputBackward, error);
    }

    bool EndTiedOutputBackward(std::string& error)
    {
        return End(tiedOutputBackward, error);
    }

    bool BeginCrossEntropyBackward(std::string& error)
    {
        return Begin(crossEntropyBackward, error);
    }

    bool EndCrossEntropyBackward(std::string& error)
    {
        return End(crossEntropyBackward, error);
    }

    bool BeginEmbeddingBackward(std::string& error)
    {
        return Begin(embeddingBackward, error);
    }

    bool EndEmbeddingBackward(std::string& error)
    {
        return End(embeddingBackward, error);
    }

    bool BeginWorkspaceInit(std::string& error)
    {
        return Begin(workspaceInit, error);
    }

    bool EndWorkspaceInit(std::string& error)
    {
        return End(workspaceInit, error);
    }

    bool BeginOptimizer(std::string& error)
    {
        return Begin(optimizer, error);
    }

    bool EndOptimizer(std::string& error)
    {
        return End(optimizer, error);
    }

    bool BeginLossDownload(std::string& error)
    {
        return Begin(lossDownload, error);
    }

    bool EndLossDownload(std::string& error)
    {
        return End(lossDownload, error);
    }

    bool BeginLayerAttention(int layerIndex, std::string& error)
    {
        return Begin(attentionBackward[static_cast<size_t>(layerIndex)], error);
    }

    bool EndLayerAttention(int layerIndex, std::string& error)
    {
        return End(attentionBackward[static_cast<size_t>(layerIndex)], error);
    }

    bool BeginLayerFfn(int layerIndex, std::string& error)
    {
        return Begin(ffnBackward[static_cast<size_t>(layerIndex)], error);
    }

    bool EndLayerFfn(int layerIndex, std::string& error)
    {
        return End(ffnBackward[static_cast<size_t>(layerIndex)], error);
    }

    bool BeginLayerRmsNorm(int layerIndex, std::string& error)
    {
        return Begin(rmsNormBackward[static_cast<size_t>(layerIndex)], error);
    }

    bool EndLayerRmsNorm(int layerIndex, std::string& error)
    {
        return End(rmsNormBackward[static_cast<size_t>(layerIndex)], error);
    }

    bool BeginLayerRmsNormFinalize(int layerIndex, std::string& error)
    {
        return Begin(rmsNormFinalize[static_cast<size_t>(layerIndex)], error);
    }

    bool EndLayerRmsNormFinalize(int layerIndex, std::string& error)
    {
        return End(rmsNormFinalize[static_cast<size_t>(layerIndex)], error);
    }

    bool Finalize(
        CudaResidentTransformerProfileSnapshot& snapshot,
        std::string& error)
    {
        snapshot = {};
        if (!RESIDENT_PROFILE_ENABLED)
        {
            return true;
        }

        const cudaError_t synchronizeStatus = cudaEventSynchronize(lossDownload.stop);
        if (synchronizeStatus != cudaSuccess)
        {
            error = "resident profile synchronize failed: " +
                std::string(cudaGetErrorString(synchronizeStatus));
            return false;
        }

        snapshot.available = true;
        snapshot.layers.assign(
            attentionBackward.size(),
            CudaResidentTransformerLayerProfile{});
        if (!ElapsedMilliseconds(tokenUpload, snapshot.tokenUploadMilliseconds, error) ||
            !ElapsedMilliseconds(
                parameterZero,
                snapshot.parameterZeroMilliseconds,
                error) ||
            !ElapsedMilliseconds(forward, snapshot.forwardMilliseconds, error) ||
            !ElapsedMilliseconds(
                forwardResidual,
                snapshot.forwardResidualMilliseconds,
                error) ||
            !ElapsedMilliseconds(
                tiedOutputForward,
                snapshot.tiedOutputForwardMilliseconds,
                error) ||
            !ElapsedMilliseconds(
                crossEntropyForward,
                snapshot.crossEntropyForwardMilliseconds,
                error) ||
            !ElapsedMilliseconds(backward, snapshot.backwardMilliseconds, error) ||
            !ElapsedMilliseconds(
                backwardAttentionRecompute,
                snapshot.backwardAttentionRecomputeMilliseconds,
                error) ||
            !ElapsedMilliseconds(
                backwardResidual,
                snapshot.backwardResidualMilliseconds,
                error) ||
            !ElapsedMilliseconds(
                tiedOutputBackward,
                snapshot.tiedOutputBackwardMilliseconds,
                error) ||
            !ElapsedMilliseconds(
                crossEntropyBackward,
                snapshot.crossEntropyBackwardMilliseconds,
                error) ||
            !ElapsedMilliseconds(
                embeddingBackward,
                snapshot.embeddingBackwardMilliseconds,
                error) ||
            !ElapsedMilliseconds(
                workspaceInit,
                snapshot.workspaceInitMilliseconds,
                error) ||
            !ElapsedMilliseconds(optimizer, snapshot.optimizerMilliseconds, error))
        {
            return false;
        }
        if (!ElapsedMilliseconds(lossDownload, snapshot.lossDownloadMilliseconds, error))
        {
            return false;
        }
        for (size_t index = 0; index < attentionBackward.size(); ++index)
        {
            if (!ElapsedMilliseconds(
                    attentionBackward[index],
                    snapshot.layers[index].attentionBackwardMilliseconds,
                    error) ||
                !ElapsedMilliseconds(
                    ffnBackward[index],
                    snapshot.layers[index].ffnBackwardMilliseconds,
                    error) ||
                !ElapsedMilliseconds(
                    rmsNormBackward[index],
                    snapshot.layers[index].rmsNormBackwardMilliseconds,
                    error))
            {
                return false;
            }
            float finalizeMilliseconds = 0.0f;
            if (!ElapsedMilliseconds(
                    rmsNormFinalize[index],
                    finalizeMilliseconds,
                    error))
            {
                return false;
            }
            snapshot.layers[index].rmsNormBackwardMilliseconds += finalizeMilliseconds;
        }
        return true;
    }

private:
    static void DestroyEventPair(EventPair& pair)
    {
        if (pair.start != nullptr)
        {
            cudaEventDestroy(pair.start);
            pair.start = nullptr;
        }
        if (pair.stop != nullptr)
        {
            cudaEventDestroy(pair.stop);
            pair.stop = nullptr;
        }
    }

    static bool CreateEventPair(EventPair& pair, std::string& error)
    {
        if (!RESIDENT_PROFILE_ENABLED)
        {
            return true;
        }
        if (pair.start != nullptr && pair.stop != nullptr)
        {
            return true;
        }
        if (cudaEventCreate(&pair.start) != cudaSuccess ||
            cudaEventCreate(&pair.stop) != cudaSuccess)
        {
            error = "failed to create resident profile CUDA events";
            return false;
        }
        return true;
    }

    static bool Begin(EventPair& pair, std::string& error)
    {
        if (!RESIDENT_PROFILE_ENABLED)
        {
            return true;
        }
        const cudaError_t status = cudaEventRecord(pair.start);
        if (status != cudaSuccess)
        {
            error = "resident profile start failed: " +
                std::string(cudaGetErrorString(status));
            return false;
        }
        return true;
    }

    static bool End(EventPair& pair, std::string& error)
    {
        if (!RESIDENT_PROFILE_ENABLED)
        {
            return true;
        }
        const cudaError_t status = cudaEventRecord(pair.stop);
        if (status != cudaSuccess)
        {
            error = "resident profile stop failed: " +
                std::string(cudaGetErrorString(status));
            return false;
        }
        return true;
    }

    static bool ElapsedMilliseconds(
        EventPair& pair,
        float& milliseconds,
        std::string& error)
    {
        if (!RESIDENT_PROFILE_ENABLED)
        {
            milliseconds = 0.0f;
            return true;
        }
        const cudaError_t status = cudaEventElapsedTime(
            &milliseconds,
            pair.start,
            pair.stop);
        if (status != cudaSuccess)
        {
            error = "resident profile elapsed time failed: " +
                std::string(cudaGetErrorString(status));
            return false;
        }
        return true;
    }

private:
    int initializedLayerCount = -1;
    EventPair tokenUpload;
    EventPair parameterZero;
    EventPair forward;
    EventPair forwardResidual;
    EventPair tiedOutputForward;
    EventPair crossEntropyForward;
    EventPair backward;
    EventPair backwardAttentionRecompute;
    EventPair backwardResidual;
    EventPair tiedOutputBackward;
    EventPair crossEntropyBackward;
    EventPair embeddingBackward;
    EventPair workspaceInit;
    EventPair optimizer;
    EventPair lossDownload;
    std::vector<EventPair> attentionBackward;
    std::vector<EventPair> ffnBackward;
    std::vector<EventPair> rmsNormBackward;
    std::vector<EventPair> rmsNormFinalize;
};

__global__ void ConvertFloatToHalfKernel(
    const float* input,
    __half* output,
    int elementCount)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= elementCount)
    {
        return;
    }
    output[index] = __float2half_rn(input[index]);
}

__global__ void ConvertHalfToFloatKernel(
    const __half* input,
    float* output,
    int elementCount)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= elementCount)
    {
        return;
    }
    output[index] = __half2float(input[index]);
}

__global__ void ScaleInPlaceKernel(float* data, int count, float scale)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count)
        data[index] *= scale;
}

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
    std::string& error,
    const __half* rightHalfOverride = nullptr)
{
    class DeviceHalfBuffer
    {
    public:
        ~DeviceHalfBuffer()
        {
            Reset();
        }

        DeviceHalfBuffer(const DeviceHalfBuffer&) = delete;
        DeviceHalfBuffer& operator=(const DeviceHalfBuffer&) = delete;

    public:
        DeviceHalfBuffer() = default;

        bool EnsureCapacity(size_t elementCount, std::string& bufferError)
        {
            count = elementCount;
            if (capacity >= elementCount)
            {
                return true;
            }
            Reset();
            const cudaError_t status = cudaMalloc(&data, elementCount * sizeof(__half));
            if (status != cudaSuccess)
            {
                bufferError = "cudaMalloc half failed: " +
                    std::string(cudaGetErrorString(status));
                return false;
            }
            count = elementCount;
            capacity = elementCount;
            return true;
        }

        void Reset()
        {
            if (data != nullptr)
            {
                cudaFree(data);
                data = nullptr;
            }
            count = 0;
            capacity = 0;
        }

    public:
        __half* data = nullptr;
        size_t count = 0;
        size_t capacity = 0;
    };

    class ReusableHalfConversionBuffers
    {
    public:
        ReusableHalfConversionBuffers(const ReusableHalfConversionBuffers&) = delete;
        ReusableHalfConversionBuffers& operator=(
            const ReusableHalfConversionBuffers&) = delete;

    public:
        static ReusableHalfConversionBuffers& Instance()
        {
            static thread_local ReusableHalfConversionBuffers instance;
            return instance;
        }

        bool Convert(
            const float* leftInput,
            size_t leftCount,
            const float* rightInput,
            size_t rightCount,
            __half*& leftOutput,
            __half*& rightOutput,
            std::string& conversionError)
        {
            int selectedDevice = -1;
            const cudaError_t deviceStatus = cudaGetDevice(&selectedDevice);
            if (deviceStatus != cudaSuccess)
            {
                conversionError = "cudaGetDevice for half conversion failed: " +
                    std::string(cudaGetErrorString(deviceStatus));
                return false;
            }
            if (deviceIndex != selectedDevice)
            {
                left.Reset();
                right.Reset();
                deviceIndex = selectedDevice;
            }

            if (!left.EnsureCapacity(leftCount, conversionError) ||
                !right.EnsureCapacity(rightCount, conversionError))
            {
                return false;
            }

            const int leftBlocks = static_cast<int>(
                (leftCount + THREAD_COUNT - 1) / THREAD_COUNT);
            const int rightBlocks = static_cast<int>(
                (rightCount + THREAD_COUNT - 1) / THREAD_COUNT);
            ConvertFloatToHalfKernel<<<leftBlocks, THREAD_COUNT>>>(
                leftInput,
                left.data,
                static_cast<int>(leftCount));
            ConvertFloatToHalfKernel<<<rightBlocks, THREAD_COUNT>>>(
                rightInput,
                right.data,
                static_cast<int>(rightCount));
            const cudaError_t status = cudaGetLastError();
            if (status != cudaSuccess)
            {
                conversionError = "float-to-half conversion launch failed: " +
                    std::string(cudaGetErrorString(status));
                return false;
            }

            leftOutput = left.data;
            rightOutput = right.data;
            return true;
        }

        bool ConvertLeft(
            const float* leftInput,
            size_t leftCount,
            __half*& leftOutput,
            std::string& conversionError)
        {
            int selectedDevice = -1;
            const cudaError_t deviceStatus = cudaGetDevice(&selectedDevice);
            if (deviceStatus != cudaSuccess)
            {
                conversionError = "cudaGetDevice for half conversion failed: " +
                    std::string(cudaGetErrorString(deviceStatus));
                return false;
            }
            if (deviceIndex != selectedDevice)
            {
                left.Reset();
                right.Reset();
                deviceIndex = selectedDevice;
            }

            if (!left.EnsureCapacity(leftCount, conversionError))
            {
                return false;
            }

            const int leftBlocks = static_cast<int>(
                (leftCount + THREAD_COUNT - 1) / THREAD_COUNT);
            ConvertFloatToHalfKernel<<<leftBlocks, THREAD_COUNT>>>(
                leftInput,
                left.data,
                static_cast<int>(leftCount));
            const cudaError_t status = cudaGetLastError();
            if (status != cudaSuccess)
            {
                conversionError = "left float-to-half conversion launch failed: " +
                    std::string(cudaGetErrorString(status));
                return false;
            }

            leftOutput = left.data;
            return true;
        }

    private:
        ReusableHalfConversionBuffers() = default;

        int deviceIndex = -1;
        DeviceHalfBuffer left;
        DeviceHalfBuffer right;
    };

    const cublasOperation_t rightOperation =
        transposeRight ? CUBLAS_OP_T : CUBLAS_OP_N;
    const cublasOperation_t leftOperation =
        transposeLeft ? CUBLAS_OP_T : CUBLAS_OP_N;
    const int rightLeadingDimension = transposeRight ? reduction : columns;
    const int leftLeadingDimension = transposeLeft ? rows : reduction;
    cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
    if (g_activeResidentMixedPrecisionConfig.gemmPrecision ==
        ResidentGemmPrecision::Fp16TensorOp)
    {
        __half* leftHalf = nullptr;
        __half* rightHalf = nullptr;
        if (rightHalfOverride != nullptr)
        {
            if (!ReusableHalfConversionBuffers::Instance().ConvertLeft(
                    left,
                    static_cast<size_t>(rows) * reduction,
                    leftHalf,
                    error))
            {
                return false;
            }
            rightHalf = const_cast<__half*>(rightHalfOverride);
        }
        else if (!ReusableHalfConversionBuffers::Instance().Convert(
                     left,
                     static_cast<size_t>(rows) * reduction,
                     right,
                     static_cast<size_t>(reduction) * columns,
                     leftHalf,
                     rightHalf,
                     error))
        {
            return false;
        }

        status = cublasGemmEx(
            handle,
            rightOperation,
            leftOperation,
            columns,
            rows,
            reduction,
            &alpha,
            rightHalf,
            CUDA_R_16F,
            rightLeadingDimension,
            leftHalf,
            CUDA_R_16F,
            leftLeadingDimension,
            &beta,
            output,
            CUDA_R_32F,
            columns,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
    else
    {
        status = cublasSgemm(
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
    }
    if (status != CUBLAS_STATUS_SUCCESS)
    {
        error = "row-major GEMM failed: " + std::string(CublasStatusName(status));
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

bool RunRowMajorGemmFp32(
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
        error = "fp32 row-major GEMM failed: " + std::string(CublasStatusName(status));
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
    bool EnsureCapacity(size_t elementCount, std::string& error)
    {
        count = elementCount;
        if (capacity >= elementCount)
        {
            return true;
        }
        Reset();
        const cudaError_t status = cudaMalloc(&data, elementCount * sizeof(float));
        if (status != cudaSuccess)
        {
            error = "cudaMalloc failed: " + std::string(cudaGetErrorString(status));
            data = nullptr;
            count = 0;
            return false;
        }
        capacity = elementCount;
        count = elementCount;
        return true;
    }

    bool Allocate(size_t elementCount, std::string& error)
    {
        count = elementCount;
        capacity = elementCount;
        const cudaError_t status = cudaMalloc(&data, count * sizeof(float));
        if (status != cudaSuccess)
        {
            error = "cudaMalloc failed: " + std::string(cudaGetErrorString(status));
            data = nullptr;
            count = 0;
            capacity = 0;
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

    void Reset()
    {
        if (data != nullptr)
        {
            cudaFree(data);
            data = nullptr;
        }
        count = 0;
        capacity = 0;
    }

public:
    float* data = nullptr;
    size_t count = 0;
    size_t capacity = 0;
};

class DeviceHalfBuffer
{
public:
    DeviceHalfBuffer() = default;

    ~DeviceHalfBuffer()
    {
        if (data != nullptr)
        {
            cudaFree(data);
        }
    }

    DeviceHalfBuffer(const DeviceHalfBuffer&) = delete;
    DeviceHalfBuffer& operator=(const DeviceHalfBuffer&) = delete;

public:
    bool Allocate(size_t elementCount, std::string& error)
    {
        count = elementCount;
        capacity = elementCount;
        const cudaError_t status = cudaMalloc(&data, count * sizeof(__half));
        if (status != cudaSuccess)
        {
            error = "cudaMalloc half failed: " + std::string(cudaGetErrorString(status));
            data = nullptr;
            count = 0;
            capacity = 0;
            return false;
        }
        return true;
    }

    bool EnsureCapacity(size_t elementCount, std::string& error)
    {
        count = elementCount;
        if (capacity >= elementCount)
        {
            return true;
        }
        Reset();
        const cudaError_t status = cudaMalloc(&data, elementCount * sizeof(__half));
        if (status != cudaSuccess)
        {
            error = "cudaMalloc half failed: " + std::string(cudaGetErrorString(status));
            data = nullptr;
            count = 0;
            capacity = 0;
            return false;
        }
        count = elementCount;
        capacity = elementCount;
        return true;
    }

    bool Zero(std::string& error)
    {
        const cudaError_t status = cudaMemset(data, 0, count * sizeof(__half));
        if (status != cudaSuccess)
        {
            error = "cudaMemset half failed: " + std::string(cudaGetErrorString(status));
            return false;
        }
        return true;
    }

    void Reset()
    {
        if (data != nullptr)
        {
            cudaFree(data);
            data = nullptr;
        }
        count = 0;
        capacity = 0;
    }

public:
    __half* data = nullptr;
    size_t count = 0;
    size_t capacity = 0;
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

class DeviceInt8Buffer
{
public:
    DeviceInt8Buffer() = default;

    ~DeviceInt8Buffer()
    {
        if (data != nullptr)
        {
            cudaFree(data);
        }
    }

    DeviceInt8Buffer(const DeviceInt8Buffer&) = delete;
    DeviceInt8Buffer& operator=(const DeviceInt8Buffer&) = delete;

public:
    bool Allocate(size_t elementCount, std::string& error)
    {
        count = elementCount;
        const cudaError_t status = cudaMalloc(&data, count * sizeof(int8_t));
        if (status != cudaSuccess)
        {
            error = "cudaMalloc int8 failed: " + std::string(cudaGetErrorString(status));
            data = nullptr;
            count = 0;
            return false;
        }
        return true;
    }

    bool Zero(std::string& error)
    {
        const cudaError_t status = cudaMemset(data, 0, count * sizeof(int8_t));
        if (status != cudaSuccess)
        {
            error = "cudaMemset int8 failed: " + std::string(cudaGetErrorString(status));
            return false;
        }
        return true;
    }

public:
    int8_t* data = nullptr;
    size_t count = 0;
};

bool ConvertFloatBufferToHalf(
    const DeviceFloatBuffer& source,
    DeviceHalfBuffer& destination,
    size_t elementCount,
    std::string& error)
{
    if (!destination.EnsureCapacity(elementCount, error))
    {
        return false;
    }
    const int blocks = static_cast<int>(
        (elementCount + THREAD_COUNT - 1) / THREAD_COUNT);
    ConvertFloatToHalfKernel<<<blocks, THREAD_COUNT>>>(
        source.data,
        destination.data,
        static_cast<int>(elementCount));
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess)
    {
        error = "ConvertFloatBufferToHalf launch failed: " +
            std::string(cudaGetErrorString(status));
        return false;
    }
    return true;
}

bool ConvertHalfBufferToFloat(
    const DeviceHalfBuffer& source,
    DeviceFloatBuffer& destination,
    size_t elementCount,
    std::string& error)
{
    if (destination.count < elementCount)
    {
        error = "ConvertHalfBufferToFloat destination capacity is too small";
        return false;
    }
    const int blocks = static_cast<int>(
        (elementCount + THREAD_COUNT - 1) / THREAD_COUNT);
    ConvertHalfToFloatKernel<<<blocks, THREAD_COUNT>>>(
        source.data,
        destination.data,
        static_cast<int>(elementCount));
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess)
    {
        error = "ConvertHalfBufferToFloat launch failed: " +
            std::string(cudaGetErrorString(status));
        return false;
    }
    return true;
}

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
    float epsilon,
    float gainGradBeta)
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
            gainGradient[column] = gainGradBeta * gainGradient[column];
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
    int batchCount,
    int headCount,
    int headDimension)
{
    const int pairsPerHead = headDimension / 2;
    const int pairIndex = blockIdx.x * blockDim.x + threadIdx.x;
    const int pairsPerToken = headCount * pairsPerHead;
    const int totalTokenCount = sequenceLength * batchCount;
    const int pairCount = totalTokenCount * pairsPerToken;
    if (pairIndex >= pairCount)
    {
        return;
    }

    const int token = pairIndex / pairsPerToken;
    const int localToken = token % sequenceLength;
    const int tokenPair = pairIndex % pairsPerToken;
    const int head = tokenPair / pairsPerHead;
    const int pairInHead = tokenPair % pairsPerHead;
    const int dimension = pairInHead * 2;
    const int modelDimension = headCount * headDimension;
    const int base = token * modelDimension + head * headDimension + dimension;
    const float theta = powf(
        10000.0f,
        -static_cast<float>(dimension) / static_cast<float>(headDimension));
    const float angle = static_cast<float>(localToken) * theta;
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
    int batchCount,
    int headCount,
    int headDimension)
{
    const int pairsPerHead = headDimension / 2;
    const int pairIndex = blockIdx.x * blockDim.x + threadIdx.x;
    const int pairsPerToken = headCount * pairsPerHead;
    const int totalTokenCount = sequenceLength * batchCount;
    const int pairCount = totalTokenCount * pairsPerToken;
    if (pairIndex >= pairCount)
    {
        return;
    }
    const int token = pairIndex / pairsPerToken;
    const int localToken = token % sequenceLength;
    const int tokenPair = pairIndex % pairsPerToken;
    const int head = tokenPair / pairsPerHead;
    const int dimension = (tokenPair % pairsPerHead) * 2;
    const int base = token * headCount * headDimension +
        head * headDimension + dimension;
    const float theta = powf(
        10000.0f,
        -static_cast<float>(dimension) / static_cast<float>(headDimension));
    const float angle = static_cast<float>(localToken) * theta;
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
    int sequenceLength,
    int batchCount,
    int modelDimension)
{
    const int flatIndex = blockIdx.x * blockDim.x + threadIdx.x;
    const int elementCount = sequenceLength * batchCount * modelDimension;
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

__global__ void AddKernel(
    const float* left,
    const float* right,
    float* output,
    int elementCount)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < elementCount)
    {
        output[index] = left[index] + right[index];
    }
}

__global__ void ZeroElementsKernel(float* buffer, int elementCount)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < elementCount)
    {
        buffer[index] = 0.0f;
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
    int batchCount,
    int modelDimension,
    int headCount,
    int headDimension)
{
    __shared__ float queryTile[FLASH_WARPS_PER_BLOCK][FLASH_MAX_HEAD_DIMENSION];
    __shared__ float keyTile[RESIDENT_BACKWARD_KEY_TILE][FLASH_MAX_HEAD_DIMENSION];
    __shared__ float valueTile[RESIDENT_BACKWARD_KEY_TILE][FLASH_MAX_HEAD_DIMENSION];
    __shared__ float scoreTile[FLASH_WARPS_PER_BLOCK][FLASH_KEY_TILE];

    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int secondDimension = lane + 32;
    const int batchIndex = blockIdx.y / headCount;
    const int head = blockIdx.y % headCount;
    const int batchBaseToken = batchIndex * sequenceLength;
    const int queryTileStart = blockIdx.x * RESIDENT_BACKWARD_QUERY_TILE;
    const float scale = rsqrtf(static_cast<float>(headDimension));

    for (int queryWave = 0; queryWave < RESIDENT_BACKWARD_QUERY_TILE;
         queryWave += FLASH_WARPS_PER_BLOCK)
    {
        const int localQueryToken = queryTileStart + queryWave + warp;
        const bool activeQuery =
            batchIndex < batchCount &&
            localQueryToken < sequenceLength;
        for (int index = threadIdx.x;
             index < FLASH_WARPS_PER_BLOCK * headDimension;
             index += blockDim.x)
        {
            const int queryRow = index / headDimension;
            const int dimension = index % headDimension;
            const int localToken = queryTileStart + queryWave + queryRow;
            const int globalToken = batchBaseToken + localToken;
            queryTile[queryRow][dimension] =
                batchIndex < batchCount && localToken < sequenceLength
                ? query[
                    globalToken * modelDimension +
                    head * headDimension +
                    dimension]
                : 0.0f;
        }
        __syncthreads();

        float runningMaximum = -FLT_MAX;
        float runningSum = 0.0f;
        float outputFirst = 0.0f;
        float outputSecond = 0.0f;

        const int finalKeyTile = activeQuery
            ? (localQueryToken / FLASH_KEY_TILE) * FLASH_KEY_TILE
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
                const int globalToken = batchBaseToken + token;
                const int sourceIndex =
                    globalToken * modelDimension +
                    head * headDimension +
                    dimension;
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
                        dot = FlashHalfMultiply(
                            queryTile[warp][lane],
                            keyTile[keyOffset][lane]);
                    }
                    if (secondDimension < headDimension)
                    {
                        dot = FlashHalfFma(
                            dot,
                            queryTile[warp][secondDimension],
                            keyTile[keyOffset][secondDimension]);
                    }
                    dot = WarpReduceSum(dot);
                    if (lane == 0)
                    {
                        const int keyToken = keyTileStart + keyOffset;
                        scoreTile[warp][keyOffset] =
                            keyToken <= localQueryToken && keyToken < sequenceLength
                            ? dot * scale
                            : -FLT_MAX;
                    }
                }
                __syncwarp();

                const int laneKeyToken = keyTileStart + lane;
                const bool laneKeyActive =
                    laneKeyToken <= localQueryToken && laneKeyToken < sequenceLength;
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
                        if (keyToken <= localQueryToken && keyToken < sequenceLength)
                        {
                            const float weight =
                                expf(scoreTile[warp][keyOffset] - newMaximum);
                            outputFirst = FlashHalfFma(
                                outputFirst,
                                weight,
                                valueTile[keyOffset][lane]);
                            if (secondDimension < headDimension)
                            {
                                outputSecond = FlashHalfFma(
                                    outputSecond,
                                    weight,
                                    valueTile[keyOffset][secondDimension]);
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
                (batchBaseToken + localQueryToken) * modelDimension +
                head * headDimension;
            context[outputBase + lane] = outputFirst / runningSum;
            if (secondDimension < headDimension)
            {
                context[outputBase + secondDimension] = outputSecond / runningSum;
            }
            if (lane == 0)
            {
                logSumExp[
                    (batchBaseToken + localQueryToken) * headCount + head] =
                    logf(runningSum) + runningMaximum;
            }
        }
        __syncthreads();
    }
}

__global__ void FlashAttentionForwardWmmaKernel(
    const float* query,
    const float* key,
    const float* value,
    float* context,
    float* logSumExp,
    int sequenceLength,
    int batchCount,
    int modelDimension,
    int headCount,
    int headDimension)
{
    __shared__ __half queryTile[FLASH_QUERY_TILE][FLASH_MAX_HEAD_DIMENSION];
    __shared__ __half keyTile[FLASH_KEY_TILE][FLASH_MAX_HEAD_DIMENSION];
    __shared__ __half valueTile[FLASH_KEY_TILE][FLASH_MAX_HEAD_DIMENSION];
    __shared__ __half probabilityTile[FLASH_QUERY_TILE][FLASH_KEY_TILE];
    __shared__ float scoreTile[FLASH_QUERY_TILE][FLASH_KEY_TILE];
    __shared__ float contextTile[FLASH_QUERY_TILE][FLASH_MAX_HEAD_DIMENSION];
    __shared__ float runningMaximumTile[FLASH_QUERY_TILE];
    __shared__ float runningSumTile[FLASH_QUERY_TILE];
    __shared__ float previousScaleTile[FLASH_QUERY_TILE];
    __shared__ float outputTile[FLASH_QUERY_TILE][FLASH_MAX_HEAD_DIMENSION];

    const int batchIndex = blockIdx.y / headCount;
    const int head = blockIdx.y % headCount;
    const int batchBaseToken = batchIndex * sequenceLength;
    const int queryTileStart = blockIdx.x * FLASH_QUERY_TILE;
    const int rowCount = queryTileStart + FLASH_QUERY_TILE <= sequenceLength
        ? FLASH_QUERY_TILE
        : sequenceLength - queryTileStart;
    const float scale = rsqrtf(static_cast<float>(headDimension));

    LoadHalfTileFromGlobal(
        query,
        &queryTile[0][0],
        FLASH_QUERY_TILE,
        headDimension,
        batchBaseToken,
        queryTileStart,
        sequenceLength,
        modelDimension,
        head);
    for (int row = threadIdx.x; row < FLASH_QUERY_TILE; row += blockDim.x)
    {
        runningMaximumTile[row] = row < rowCount ? -FLT_MAX : 0.0f;
        runningSumTile[row] = 0.0f;
        previousScaleTile[row] = 0.0f;
    }
    for (int index = threadIdx.x;
         index < FLASH_QUERY_TILE * FLASH_MAX_HEAD_DIMENSION;
         index += blockDim.x)
    {
        outputTile[index / FLASH_MAX_HEAD_DIMENSION]
                  [index % FLASH_MAX_HEAD_DIMENSION] = 0.0f;
    }
    __syncthreads();

    for (int keyTileStart = 0;
         keyTileStart < sequenceLength;
         keyTileStart += FLASH_KEY_TILE)
    {
        const int columnCount =
            keyTileStart + FLASH_KEY_TILE <= sequenceLength
            ? FLASH_KEY_TILE
            : sequenceLength - keyTileStart;
        LoadHalfTileFromGlobal(
            key,
            &keyTile[0][0],
            FLASH_KEY_TILE,
            headDimension,
            batchBaseToken,
            keyTileStart,
            sequenceLength,
            modelDimension,
            head);
        LoadHalfTileFromGlobal(
            value,
            &valueTile[0][0],
            FLASH_KEY_TILE,
            headDimension,
            batchBaseToken,
            keyTileStart,
            sequenceLength,
            modelDimension,
            head);
        __syncthreads();

        ComputeWmmaScoreTile32x32x64(
            &queryTile[0][0],
            &keyTile[0][0],
            &scoreTile[0][0],
            headDimension);
        __syncthreads();

        for (int index = threadIdx.x;
             index < FLASH_QUERY_TILE * FLASH_KEY_TILE;
             index += blockDim.x)
        {
            probabilityTile[index / FLASH_KEY_TILE]
                           [index % FLASH_KEY_TILE] = __float2half_rn(0.0f);
        }
        __syncthreads();

        for (int row = threadIdx.x; row < rowCount; row += blockDim.x)
        {
            const int queryToken = queryTileStart + row;
            float tileMaximum = -FLT_MAX;
            for (int column = 0; column < columnCount; ++column)
            {
                const int keyToken = keyTileStart + column;
                if (keyToken <= queryToken)
                {
                    const float scaledScore = scoreTile[row][column] * scale;
                    scoreTile[row][column] = scaledScore;
                    tileMaximum = fmaxf(tileMaximum, scaledScore);
                }
            }

            const float runningMaximum = runningMaximumTile[row];
            const float newMaximum = fmaxf(runningMaximum, tileMaximum);
            const float previousScale = runningMaximum == -FLT_MAX
                ? 0.0f
                : expf(runningMaximum - newMaximum);
            float tileSum = 0.0f;
            for (int column = 0; column < columnCount; ++column)
            {
                const int keyToken = keyTileStart + column;
                const float weight = keyToken <= queryToken
                    ? expf(scoreTile[row][column] - newMaximum)
                    : 0.0f;
                probabilityTile[row][column] = __float2half_rn(weight);
                tileSum += weight;
            }

            previousScaleTile[row] = previousScale;
            runningMaximumTile[row] = newMaximum;
            runningSumTile[row] = previousScale * runningSumTile[row] + tileSum;
        }
        __syncthreads();

        for (int index = threadIdx.x;
             index < rowCount * headDimension;
             index += blockDim.x)
        {
            const int row = index / headDimension;
            const int dimension = index % headDimension;
            outputTile[row][dimension] *= previousScaleTile[row];
        }
        __syncthreads();

        ComputeWmmaProductTile32x32x64(
            &probabilityTile[0][0],
            &valueTile[0][0],
            &contextTile[0][0]);
        __syncthreads();

        for (int index = threadIdx.x;
             index < rowCount * headDimension;
             index += blockDim.x)
        {
            const int row = index / headDimension;
            const int dimension = index % headDimension;
            outputTile[row][dimension] += contextTile[row][dimension];
        }
        __syncthreads();
    }

    for (int index = threadIdx.x;
         index < rowCount * headDimension;
         index += blockDim.x)
    {
        const int row = index / headDimension;
        const int dimension = index % headDimension;
        const int queryToken = batchBaseToken + queryTileStart + row;
        context[queryToken * modelDimension + head * headDimension + dimension] =
            outputTile[row][dimension] / runningSumTile[row];
    }
    for (int row = threadIdx.x; row < rowCount; row += blockDim.x)
    {
        const int queryToken = batchBaseToken + queryTileStart + row;
        logSumExp[queryToken * headCount + head] =
            logf(runningSumTile[row]) + runningMaximumTile[row];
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
    int batchCount,
    int modelDimension,
    int headCount,
    int headDimension)
{
    __shared__ float keyTile[FLASH_KEY_TILE][FLASH_MAX_HEAD_DIMENSION];
    __shared__ float valueTile[FLASH_KEY_TILE][FLASH_MAX_HEAD_DIMENSION];

    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int secondDimension = lane + 32;
    const int batchIndex = blockIdx.y / headCount;
    const int head = blockIdx.y % headCount;
    const int batchBaseToken = batchIndex * sequenceLength;
    const int queryTileStart = blockIdx.x * FLASH_QUERY_TILE;
    const float scale = rsqrtf(static_cast<float>(headDimension));

    for (int queryWave = 0; queryWave < FLASH_QUERY_TILE;
         queryWave += FLASH_WARPS_PER_BLOCK)
    {
        const int queryToken = queryTileStart + queryWave + warp;
        const bool activeQuery =
            batchIndex < batchCount &&
            queryToken < sequenceLength;
        const int globalQueryToken = batchBaseToken + queryToken;
        const int queryBase =
            globalQueryToken * modelDimension + head * headDimension;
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
            ? logSumExp[globalQueryToken * headCount + head]
            : 0.0f;
        const int finalKeyTile = activeQuery
            ? (queryToken / RESIDENT_BACKWARD_KEY_TILE) * RESIDENT_BACKWARD_KEY_TILE
            : -1;

        float rowSoftmaxDot = 0.0f;
        float contextFirst = 0.0f;
        float contextSecond = 0.0f;
        for (int keyTileStart = 0;
             keyTileStart <= finalKeyTile;
             keyTileStart += RESIDENT_BACKWARD_KEY_TILE)
        {
            for (int index = threadIdx.x;
                 index < RESIDENT_BACKWARD_KEY_TILE * headDimension;
                 index += blockDim.x)
            {
                const int keyOffset = index / headDimension;
                const int dimension = index % headDimension;
                const int keyToken = keyTileStart + keyOffset;
                const int globalKeyToken = batchBaseToken + keyToken;
                const int sourceIndex =
                    globalKeyToken * modelDimension +
                    head * headDimension +
                    dimension;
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
                for (int keyOffset = 0; keyOffset < RESIDENT_BACKWARD_KEY_TILE; ++keyOffset)
                {
                    const int keyToken = keyTileStart + keyOffset;
                    if (keyToken <= queryToken && keyToken < sequenceLength)
                    {
                        float score = lane < headDimension
                            ? FlashHalfMultiply(
                                queryFirst,
                                keyTile[keyOffset][lane])
                            : 0.0f;
                        float probabilityGradient = lane < headDimension
                            ? FlashHalfMultiply(
                                contextGradientFirst,
                                valueTile[keyOffset][lane])
                            : 0.0f;
                        if (secondDimension < headDimension)
                        {
                            score = FlashHalfFma(
                                score,
                                querySecond,
                                keyTile[keyOffset][secondDimension]);
                            probabilityGradient = FlashHalfFma(
                                probabilityGradient,
                                contextGradientSecond,
                                valueTile[keyOffset][secondDimension]);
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
                            contextFirst = FlashHalfFma(
                                contextFirst,
                                probability,
                                valueTile[keyOffset][lane]);
                            if (secondDimension < headDimension)
                            {
                                contextSecond = FlashHalfFma(
                                    contextSecond,
                                    probability,
                                    valueTile[keyOffset][secondDimension]);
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
                softmaxDot[globalQueryToken * headCount + head] = rowSoftmaxDot;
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
             keyTileStart += RESIDENT_BACKWARD_KEY_TILE)
        {
            for (int index = threadIdx.x;
                 index < RESIDENT_BACKWARD_KEY_TILE * headDimension;
                 index += blockDim.x)
            {
                const int keyOffset = index / headDimension;
                const int dimension = index % headDimension;
                const int keyToken = keyTileStart + keyOffset;
                const int globalKeyToken = batchBaseToken + keyToken;
                const int sourceIndex =
                    globalKeyToken * modelDimension +
                    head * headDimension +
                    dimension;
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
                for (int keyOffset = 0; keyOffset < RESIDENT_BACKWARD_KEY_TILE; ++keyOffset)
                {
                    const int keyToken = keyTileStart + keyOffset;
                    if (keyToken <= queryToken && keyToken < sequenceLength)
                    {
                        float score = lane < headDimension
                            ? FlashHalfMultiply(
                                queryFirst,
                                keyTile[keyOffset][lane])
                            : 0.0f;
                        float probabilityGradient = lane < headDimension
                            ? FlashHalfMultiply(
                                contextGradientFirst,
                                valueTile[keyOffset][lane])
                            : 0.0f;
                        if (secondDimension < headDimension)
                        {
                            score = FlashHalfFma(
                                score,
                                querySecond,
                                keyTile[keyOffset][secondDimension]);
                            probabilityGradient = FlashHalfFma(
                                probabilityGradient,
                                contextGradientSecond,
                                valueTile[keyOffset][secondDimension]);
                        }
                        score = WarpReduceSum(score) * scale;
                        probabilityGradient = WarpReduceSum(probabilityGradient);
                        const float probability = expf(score - rowLogSumExp);
                        const float scoreGradient = probability *
                            (probabilityGradient - rowSoftmaxDot) * scale;
                        if (lane < headDimension)
                        {
                            queryGradientFirst = FlashHalfFma(
                                queryGradientFirst,
                                scoreGradient,
                                keyTile[keyOffset][lane]);
                            if (secondDimension < headDimension)
                            {
                                queryGradientSecond = FlashHalfFma(
                                    queryGradientSecond,
                                    scoreGradient,
                                    keyTile[keyOffset][secondDimension]);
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
    int batchCount,
    int modelDimension,
    int headCount,
    int headDimension)
{
    __shared__ float queryTile[RESIDENT_BACKWARD_QUERY_TILE][FLASH_MAX_HEAD_DIMENSION];
    __shared__ float contextGradientTile[RESIDENT_BACKWARD_QUERY_TILE][FLASH_MAX_HEAD_DIMENSION];
    __shared__ float logSumExpTile[RESIDENT_BACKWARD_QUERY_TILE];
    __shared__ float softmaxDotTile[RESIDENT_BACKWARD_QUERY_TILE];

    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int secondDimension = lane + 32;
    const int batchIndex = blockIdx.y / headCount;
    const int head = blockIdx.y % headCount;
    const int batchBaseToken = batchIndex * sequenceLength;
    const int keyTileStart = blockIdx.x * RESIDENT_BACKWARD_KEY_TILE;
    const float scale = rsqrtf(static_cast<float>(headDimension));

    for (int keyWave = 0; keyWave < RESIDENT_BACKWARD_KEY_TILE;
         keyWave += FLASH_WARPS_PER_BLOCK)
    {
        const int keyToken = keyTileStart + keyWave + warp;
        const bool activeKey =
            batchIndex < batchCount &&
            keyToken < sequenceLength;
        const int keyBase =
            (batchBaseToken + keyToken) * modelDimension +
            head * headDimension;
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
            ? (keyToken / RESIDENT_BACKWARD_QUERY_TILE) * RESIDENT_BACKWARD_QUERY_TILE
            : sequenceLength;
        for (int queryTileStart = firstQueryTile;
             queryTileStart < sequenceLength;
             queryTileStart += RESIDENT_BACKWARD_QUERY_TILE)
        {
            for (int index = threadIdx.x;
                 index < RESIDENT_BACKWARD_QUERY_TILE;
                 index += blockDim.x)
            {
                const int queryToken = queryTileStart + index;
                logSumExpTile[index] = queryToken < sequenceLength
                    ? logSumExp[(batchBaseToken + queryToken) * headCount + head]
                    : 0.0f;
                softmaxDotTile[index] = queryToken < sequenceLength
                    ? softmaxDot[(batchBaseToken + queryToken) * headCount + head]
                    : 0.0f;
            }
            for (int index = threadIdx.x;
                 index < RESIDENT_BACKWARD_QUERY_TILE * headDimension;
                 index += blockDim.x)
            {
                const int queryOffset = index / headDimension;
                const int dimension = index % headDimension;
                const int queryToken = queryTileStart + queryOffset;
                const int sourceIndex =
                    (batchBaseToken + queryToken) * modelDimension +
                    head * headDimension +
                    dimension;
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
                for (int queryOffset = 0; queryOffset < RESIDENT_BACKWARD_QUERY_TILE; ++queryOffset)
                {
                    const int queryToken = queryTileStart + queryOffset;
                    if (queryToken >= keyToken && queryToken < sequenceLength)
                    {
                        float score = lane < headDimension
                            ? FlashHalfMultiply(
                                queryTile[queryOffset][lane],
                                keyFirst)
                            : 0.0f;
                        float probabilityGradient = lane < headDimension
                            ? FlashHalfMultiply(
                                contextGradientTile[queryOffset][lane],
                                valueFirst)
                            : 0.0f;
                        if (secondDimension < headDimension)
                        {
                            score = FlashHalfFma(
                                score,
                                queryTile[queryOffset][secondDimension],
                                keySecond);
                            probabilityGradient = FlashHalfFma(
                                probabilityGradient,
                                contextGradientTile[queryOffset][secondDimension],
                                valueSecond);
                        }
                        score = WarpReduceSum(score) * scale;
                        probabilityGradient = WarpReduceSum(probabilityGradient);
                        const float probability = expf(score - logSumExpTile[queryOffset]);
                        const float scoreGradient = probability *
                            (probabilityGradient - softmaxDotTile[queryOffset]) * scale;
                        if (lane < headDimension)
                        {
                            keyGradientFirst = FlashHalfFma(
                                keyGradientFirst,
                                scoreGradient,
                                queryTile[queryOffset][lane]);
                            valueGradientFirst = FlashHalfFma(
                                valueGradientFirst,
                                probability,
                                contextGradientTile[queryOffset][lane]);
                            if (secondDimension < headDimension)
                            {
                                keyGradientSecond = FlashHalfFma(
                                    keyGradientSecond,
                                    scoreGradient,
                                    queryTile[queryOffset][secondDimension]);
                                valueGradientSecond = FlashHalfFma(
                                    valueGradientSecond,
                                    probability,
                                    contextGradientTile[queryOffset][secondDimension]);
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

__global__ void FlashAttentionBackwardQueryWmmaKernel(
    const float* query,
    const float* key,
    const float* value,
    const float* contextGradient,
    const float* logSumExp,
    float* context,
    float* softmaxDot,
    float* queryGradient,
    int sequenceLength,
    int batchCount,
    int modelDimension,
    int headCount,
    int headDimension)
{
    __shared__ __half queryTile[FLASH_QUERY_TILE][FLASH_MAX_HEAD_DIMENSION];
    __shared__ __half keyTile[FLASH_KEY_TILE][FLASH_MAX_HEAD_DIMENSION];
    __shared__ __half valueTile[FLASH_KEY_TILE][FLASH_MAX_HEAD_DIMENSION];
    __shared__ __half contextGradientTile[FLASH_QUERY_TILE][FLASH_MAX_HEAD_DIMENSION];
    __shared__ __half dSTile[FLASH_QUERY_TILE][FLASH_KEY_TILE];
    __shared__ float scoreTile[FLASH_QUERY_TILE][FLASH_KEY_TILE];
    __shared__ float probabilityGradientTile[FLASH_QUERY_TILE][FLASH_KEY_TILE];
    __shared__ float productTile[FLASH_QUERY_TILE][FLASH_MAX_HEAD_DIMENSION];
    __shared__ float queryGradientTile[FLASH_QUERY_TILE][FLASH_MAX_HEAD_DIMENSION];
    __shared__ float rowSoftmaxDotTile[FLASH_QUERY_TILE];

    (void)context;

    const int batchIndex = blockIdx.y / headCount;
    const int head = blockIdx.y % headCount;
    const int batchBaseToken = batchIndex * sequenceLength;
    const int queryTileStart = blockIdx.x * FLASH_QUERY_TILE;
    const int rowCount = queryTileStart + FLASH_QUERY_TILE <= sequenceLength
        ? FLASH_QUERY_TILE
        : sequenceLength - queryTileStart;
    const float scale = rsqrtf(static_cast<float>(headDimension));

    LoadHalfTileFromGlobal(
        query,
        &queryTile[0][0],
        FLASH_QUERY_TILE,
        headDimension,
        batchBaseToken,
        queryTileStart,
        sequenceLength,
        modelDimension,
        head);
    LoadHalfTileFromGlobal(
        contextGradient,
        &contextGradientTile[0][0],
        FLASH_QUERY_TILE,
        headDimension,
        batchBaseToken,
        queryTileStart,
        sequenceLength,
        modelDimension,
        head);
    for (int index = threadIdx.x;
         index < FLASH_QUERY_TILE * FLASH_MAX_HEAD_DIMENSION;
         index += blockDim.x)
    {
        queryGradientTile[index / FLASH_MAX_HEAD_DIMENSION]
                         [index % FLASH_MAX_HEAD_DIMENSION] = 0.0f;
    }
    for (int row = threadIdx.x; row < FLASH_QUERY_TILE; row += blockDim.x)
    {
        rowSoftmaxDotTile[row] = 0.0f;
    }
    __syncthreads();

    for (int keyTileStart = 0;
         keyTileStart < sequenceLength;
         keyTileStart += FLASH_KEY_TILE)
    {
        const int columnCount =
            keyTileStart + FLASH_KEY_TILE <= sequenceLength
            ? FLASH_KEY_TILE
            : sequenceLength - keyTileStart;
        LoadHalfTileFromGlobal(
            key,
            &keyTile[0][0],
            FLASH_KEY_TILE,
            headDimension,
            batchBaseToken,
            keyTileStart,
            sequenceLength,
            modelDimension,
            head);
        LoadHalfTileFromGlobal(
            value,
            &valueTile[0][0],
            FLASH_KEY_TILE,
            headDimension,
            batchBaseToken,
            keyTileStart,
            sequenceLength,
            modelDimension,
            head);
        __syncthreads();

        ComputeWmmaScoreTile32x32x64(
            &queryTile[0][0],
            &keyTile[0][0],
            &scoreTile[0][0],
            headDimension);
        __syncthreads();
        ComputeWmmaScoreTile32x32x64(
            &contextGradientTile[0][0],
            &valueTile[0][0],
            &probabilityGradientTile[0][0],
            headDimension);
        __syncthreads();

        for (int row = threadIdx.x; row < rowCount; row += blockDim.x)
        {
            const int queryToken = queryTileStart + row;
            const float rowLogSumExp =
                logSumExp[(batchBaseToken + queryToken) * headCount + head];
            float rowSoftmaxDot = 0.0f;
            for (int column = 0; column < columnCount; ++column)
            {
                const int keyToken = keyTileStart + column;
                if (keyToken <= queryToken && keyToken < sequenceLength)
                {
                    const float score = scoreTile[row][column] * scale;
                    const float probability = expf(score - rowLogSumExp);
                    rowSoftmaxDot = fmaf(
                        probabilityGradientTile[row][column],
                        probability,
                        rowSoftmaxDot);
                }
            }
            rowSoftmaxDotTile[row] += rowSoftmaxDot;
        }
        __syncthreads();
    }

    for (int row = threadIdx.x; row < rowCount; row += blockDim.x)
    {
        const int queryToken = queryTileStart + row;
        softmaxDot[(batchBaseToken + queryToken) * headCount + head] =
            rowSoftmaxDotTile[row];
    }
    __syncthreads();

    for (int keyTileStart = 0;
         keyTileStart < sequenceLength;
         keyTileStart += FLASH_KEY_TILE)
    {
        const int columnCount =
            keyTileStart + FLASH_KEY_TILE <= sequenceLength
            ? FLASH_KEY_TILE
            : sequenceLength - keyTileStart;
        LoadHalfTileFromGlobal(
            key,
            &keyTile[0][0],
            FLASH_KEY_TILE,
            headDimension,
            batchBaseToken,
            keyTileStart,
            sequenceLength,
            modelDimension,
            head);
        LoadHalfTileFromGlobal(
            value,
            &valueTile[0][0],
            FLASH_KEY_TILE,
            headDimension,
            batchBaseToken,
            keyTileStart,
            sequenceLength,
            modelDimension,
            head);
        __syncthreads();

        ComputeWmmaScoreTile32x32x64(
            &queryTile[0][0],
            &keyTile[0][0],
            &scoreTile[0][0],
            headDimension);
        __syncthreads();
        ComputeWmmaScoreTile32x32x64(
            &contextGradientTile[0][0],
            &valueTile[0][0],
            &probabilityGradientTile[0][0],
            headDimension);
        __syncthreads();

        for (int index = threadIdx.x;
             index < rowCount * columnCount;
             index += blockDim.x)
        {
            const int row = index / columnCount;
            const int column = index % columnCount;
            const int queryToken = queryTileStart + row;
            const int keyToken = keyTileStart + column;
            float scoreGradient = 0.0f;
            if (keyToken <= queryToken && keyToken < sequenceLength)
            {
                const float score = scoreTile[row][column] * scale;
                const float probability = expf(
                    score -
                    logSumExp[(batchBaseToken + queryToken) * headCount + head]);
                scoreGradient = probability *
                    (probabilityGradientTile[row][column] - rowSoftmaxDotTile[row]) *
                    scale;
            }
            dSTile[row][column] = __float2half_rn(scoreGradient);
        }
        __syncthreads();

        ComputeWmmaProductTile32x32x64(
            &dSTile[0][0],
            &keyTile[0][0],
            &productTile[0][0]);
        __syncthreads();

        for (int index = threadIdx.x;
             index < rowCount * headDimension;
             index += blockDim.x)
        {
            const int row = index / headDimension;
            const int dimension = index % headDimension;
            queryGradientTile[row][dimension] += productTile[row][dimension];
        }
        __syncthreads();
    }

    for (int index = threadIdx.x;
         index < rowCount * headDimension;
         index += blockDim.x)
    {
        const int row = index / headDimension;
        const int dimension = index % headDimension;
        const int queryToken = batchBaseToken + queryTileStart + row;
        queryGradient[
            queryToken * modelDimension + head * headDimension + dimension] =
            queryGradientTile[row][dimension];
    }
}

__global__ void FlashAttentionBackwardKeyWmmaKernel(
    const float* query,
    const float* key,
    const float* value,
    const float* contextGradient,
    const float* logSumExp,
    const float* softmaxDot,
    float* keyGradient,
    float* valueGradient,
    int sequenceLength,
    int batchCount,
    int modelDimension,
    int headCount,
    int headDimension)
{
    __shared__ __half keyTile[FLASH_KEY_TILE][FLASH_MAX_HEAD_DIMENSION];
    __shared__ __half valueTile[FLASH_KEY_TILE][FLASH_MAX_HEAD_DIMENSION];
    __shared__ __half queryTile[FLASH_QUERY_TILE][FLASH_MAX_HEAD_DIMENSION];
    __shared__ __half contextGradientTile[FLASH_QUERY_TILE][FLASH_MAX_HEAD_DIMENSION];
    __shared__ __half probabilityTile[FLASH_QUERY_TILE][FLASH_KEY_TILE];
    __shared__ __half dSTile[FLASH_QUERY_TILE][FLASH_KEY_TILE];
    __shared__ __half transposeTile[FLASH_QUERY_TILE][FLASH_KEY_TILE];
    __shared__ float scoreTile[FLASH_QUERY_TILE][FLASH_KEY_TILE];
    __shared__ float probabilityGradientTile[FLASH_QUERY_TILE][FLASH_KEY_TILE];
    __shared__ float productTile[FLASH_QUERY_TILE][FLASH_MAX_HEAD_DIMENSION];
    __shared__ float keyGradientTile[FLASH_KEY_TILE][FLASH_MAX_HEAD_DIMENSION];
    __shared__ float valueGradientTile[FLASH_KEY_TILE][FLASH_MAX_HEAD_DIMENSION];

    const int batchIndex = blockIdx.y / headCount;
    const int head = blockIdx.y % headCount;
    const int batchBaseToken = batchIndex * sequenceLength;
    const int keyTileStart = blockIdx.x * FLASH_KEY_TILE;
    const int keyCount = keyTileStart + FLASH_KEY_TILE <= sequenceLength
        ? FLASH_KEY_TILE
        : sequenceLength - keyTileStart;
    const float scale = rsqrtf(static_cast<float>(headDimension));

    LoadHalfTileFromGlobal(
        key,
        &keyTile[0][0],
        FLASH_KEY_TILE,
        headDimension,
        batchBaseToken,
        keyTileStart,
        sequenceLength,
        modelDimension,
        head);
    LoadHalfTileFromGlobal(
        value,
        &valueTile[0][0],
        FLASH_KEY_TILE,
        headDimension,
        batchBaseToken,
        keyTileStart,
        sequenceLength,
        modelDimension,
        head);
    for (int index = threadIdx.x;
         index < FLASH_KEY_TILE * FLASH_MAX_HEAD_DIMENSION;
         index += blockDim.x)
    {
        keyGradientTile[index / FLASH_MAX_HEAD_DIMENSION]
                       [index % FLASH_MAX_HEAD_DIMENSION] = 0.0f;
        valueGradientTile[index / FLASH_MAX_HEAD_DIMENSION]
                         [index % FLASH_MAX_HEAD_DIMENSION] = 0.0f;
    }
    __syncthreads();

    for (int queryTileStart = keyTileStart;
         queryTileStart < sequenceLength;
         queryTileStart += FLASH_QUERY_TILE)
    {
        const int rowCount = queryTileStart + FLASH_QUERY_TILE <= sequenceLength
            ? FLASH_QUERY_TILE
            : sequenceLength - queryTileStart;
        LoadHalfTileFromGlobal(
            query,
            &queryTile[0][0],
            FLASH_QUERY_TILE,
            headDimension,
            batchBaseToken,
            queryTileStart,
            sequenceLength,
            modelDimension,
            head);
        LoadHalfTileFromGlobal(
            contextGradient,
            &contextGradientTile[0][0],
            FLASH_QUERY_TILE,
            headDimension,
            batchBaseToken,
            queryTileStart,
            sequenceLength,
            modelDimension,
            head);
        __syncthreads();

        ComputeWmmaScoreTile32x32x64(
            &queryTile[0][0],
            &keyTile[0][0],
            &scoreTile[0][0],
            headDimension);
        __syncthreads();
        ComputeWmmaScoreTile32x32x64(
            &contextGradientTile[0][0],
            &valueTile[0][0],
            &probabilityGradientTile[0][0],
            headDimension);
        __syncthreads();

        for (int index = threadIdx.x;
             index < rowCount * keyCount;
             index += blockDim.x)
        {
            const int row = index / keyCount;
            const int column = index % keyCount;
            const int queryToken = queryTileStart + row;
            const int keyToken = keyTileStart + column;
            float probability = 0.0f;
            float scoreGradient = 0.0f;
            if (queryToken >= keyToken && queryToken < sequenceLength)
            {
                const float score = scoreTile[row][column] * scale;
                probability = expf(
                    score -
                    logSumExp[(batchBaseToken + queryToken) * headCount + head]);
                scoreGradient = probability *
                    (probabilityGradientTile[row][column] -
                        softmaxDot[(batchBaseToken + queryToken) * headCount + head]) *
                    scale;
            }
            probabilityTile[row][column] = __float2half_rn(probability);
            dSTile[row][column] = __float2half_rn(scoreGradient);
        }
        __syncthreads();

        TransposeHalfTile32(&probabilityTile[0][0], &transposeTile[0][0]);
        __syncthreads();
        ComputeWmmaProductTile32x32x64(
            &transposeTile[0][0],
            &contextGradientTile[0][0],
            &productTile[0][0]);
        __syncthreads();
        for (int index = threadIdx.x;
             index < keyCount * headDimension;
             index += blockDim.x)
        {
            const int row = index / headDimension;
            const int dimension = index % headDimension;
            valueGradientTile[row][dimension] += productTile[row][dimension];
        }
        __syncthreads();

        TransposeHalfTile32(&dSTile[0][0], &transposeTile[0][0]);
        __syncthreads();
        ComputeWmmaProductTile32x32x64(
            &transposeTile[0][0],
            &queryTile[0][0],
            &productTile[0][0]);
        __syncthreads();
        for (int index = threadIdx.x;
             index < keyCount * headDimension;
             index += blockDim.x)
        {
            const int row = index / headDimension;
            const int dimension = index % headDimension;
            keyGradientTile[row][dimension] += productTile[row][dimension];
        }
        __syncthreads();
    }

    for (int index = threadIdx.x;
         index < keyCount * headDimension;
         index += blockDim.x)
    {
        const int row = index / headDimension;
        const int dimension = index % headDimension;
        const int keyToken = batchBaseToken + keyTileStart + row;
        keyGradient[
            keyToken * modelDimension + head * headDimension + dimension] =
            keyGradientTile[row][dimension];
        valueGradient[
            keyToken * modelDimension + head * headDimension + dimension] =
            valueGradientTile[row][dimension];
    }
}

__global__ void FlashAttentionForwardWmma64Kernel(
    const float* query,
    const float* key,
    const float* value,
    float* context,
    float* logSumExp,
    int sequenceLength,
    int batchCount,
    int modelDimension,
    int headCount,
    int headDimension)
{
    extern __shared__ unsigned char sharedBytesRaw[];
    unsigned char* sharedBytes = sharedBytesRaw;
    __half* queryTile = AdvanceSharedPointer<__half>(
        sharedBytes,
        WMMA64_QUERY_TILE * FLASH_MAX_HEAD_DIMENSION);
    __half* keyTile = AdvanceSharedPointer<__half>(
        sharedBytes,
        WMMA64_KEY_TILE * FLASH_MAX_HEAD_DIMENSION);
    __half* valueTile = AdvanceSharedPointer<__half>(
        sharedBytes,
        WMMA64_KEY_TILE * FLASH_MAX_HEAD_DIMENSION);
    __half* probabilityTile = AdvanceSharedPointer<__half>(
        sharedBytes,
        WMMA64_QUERY_TILE * WMMA64_KEY_TILE);
    float* scoreTile = AdvanceSharedPointer<float>(
        sharedBytes,
        WMMA64_QUERY_TILE * WMMA64_KEY_TILE);
    float* contextTile = AdvanceSharedPointer<float>(
        sharedBytes,
        WMMA64_QUERY_TILE * FLASH_MAX_HEAD_DIMENSION);
    float* outputTile = AdvanceSharedPointer<float>(
        sharedBytes,
        WMMA64_QUERY_TILE * FLASH_MAX_HEAD_DIMENSION);
    float* runningMaximumTile = AdvanceSharedPointer<float>(
        sharedBytes,
        WMMA64_QUERY_TILE);
    float* runningSumTile = AdvanceSharedPointer<float>(
        sharedBytes,
        WMMA64_QUERY_TILE);
    float* previousScaleTile = AdvanceSharedPointer<float>(
        sharedBytes,
        WMMA64_QUERY_TILE);

    const int batchIndex = blockIdx.y / headCount;
    const int head = blockIdx.y % headCount;
    const int batchBaseToken = batchIndex * sequenceLength;
    const int queryTileStart = blockIdx.x * WMMA64_QUERY_TILE;
    const int rowCount = queryTileStart + WMMA64_QUERY_TILE <= sequenceLength
        ? WMMA64_QUERY_TILE
        : sequenceLength - queryTileStart;
    const float scale = rsqrtf(static_cast<float>(headDimension));

    LoadHalfTileFromGlobal(
        query,
        queryTile,
        WMMA64_QUERY_TILE,
        headDimension,
        batchBaseToken,
        queryTileStart,
        sequenceLength,
        modelDimension,
        head);
    for (int row = threadIdx.x; row < WMMA64_QUERY_TILE; row += blockDim.x)
    {
        runningMaximumTile[row] = row < rowCount ? -FLT_MAX : 0.0f;
        runningSumTile[row] = 0.0f;
        previousScaleTile[row] = 0.0f;
    }
    for (int index = threadIdx.x;
         index < WMMA64_QUERY_TILE * FLASH_MAX_HEAD_DIMENSION;
         index += blockDim.x)
    {
        outputTile[index] = 0.0f;
    }
    __syncthreads();

    for (int keyTileStart = 0;
         keyTileStart < sequenceLength;
         keyTileStart += WMMA64_KEY_TILE)
    {
        const int columnCount =
            keyTileStart + WMMA64_KEY_TILE <= sequenceLength
            ? WMMA64_KEY_TILE
            : sequenceLength - keyTileStart;
        LoadHalfTileFromGlobal(
            key,
            keyTile,
            WMMA64_KEY_TILE,
            headDimension,
            batchBaseToken,
            keyTileStart,
            sequenceLength,
            modelDimension,
            head);
        LoadHalfTileFromGlobal(
            value,
            valueTile,
            WMMA64_KEY_TILE,
            headDimension,
            batchBaseToken,
            keyTileStart,
            sequenceLength,
            modelDimension,
            head);
        __syncthreads();

        ComputeWmmaScoreTile<WMMA64_QUERY_TILE, WMMA64_KEY_TILE>(
            queryTile,
            keyTile,
            scoreTile,
            headDimension);
        __syncthreads();

        for (int index = threadIdx.x;
             index < WMMA64_QUERY_TILE * WMMA64_KEY_TILE;
             index += blockDim.x)
        {
            probabilityTile[index] = __float2half_rn(0.0f);
        }
        __syncthreads();

        for (int row = threadIdx.x; row < rowCount; row += blockDim.x)
        {
            const int queryToken = queryTileStart + row;
            float tileMaximum = -FLT_MAX;
            for (int column = 0; column < columnCount; ++column)
            {
                const int keyToken = keyTileStart + column;
                if (keyToken <= queryToken)
                {
                    const float scaledScore =
                        scoreTile[row * WMMA64_KEY_TILE + column] * scale;
                    scoreTile[row * WMMA64_KEY_TILE + column] = scaledScore;
                    tileMaximum = fmaxf(tileMaximum, scaledScore);
                }
            }

            const float runningMaximum = runningMaximumTile[row];
            const float newMaximum = fmaxf(runningMaximum, tileMaximum);
            const float previousScale = runningMaximum == -FLT_MAX
                ? 0.0f
                : expf(runningMaximum - newMaximum);
            float tileSum = 0.0f;
            for (int column = 0; column < columnCount; ++column)
            {
                const int keyToken = keyTileStart + column;
                const float weight = keyToken <= queryToken
                    ? expf(scoreTile[row * WMMA64_KEY_TILE + column] - newMaximum)
                    : 0.0f;
                probabilityTile[row * WMMA64_KEY_TILE + column] =
                    __float2half_rn(weight);
                tileSum += weight;
            }

            previousScaleTile[row] = previousScale;
            runningMaximumTile[row] = newMaximum;
            runningSumTile[row] = previousScale * runningSumTile[row] + tileSum;
        }
        __syncthreads();

        for (int index = threadIdx.x;
             index < rowCount * headDimension;
             index += blockDim.x)
        {
            const int row = index / headDimension;
            const int dimension = index % headDimension;
            outputTile[row * FLASH_MAX_HEAD_DIMENSION + dimension] *=
                previousScaleTile[row];
        }
        __syncthreads();

        ComputeWmmaProductTile<WMMA64_QUERY_TILE, WMMA64_KEY_TILE, FLASH_MAX_HEAD_DIMENSION>(
            probabilityTile,
            valueTile,
            contextTile);
        __syncthreads();

        for (int index = threadIdx.x;
             index < rowCount * headDimension;
             index += blockDim.x)
        {
            const int row = index / headDimension;
            const int dimension = index % headDimension;
            outputTile[row * FLASH_MAX_HEAD_DIMENSION + dimension] +=
                contextTile[row * FLASH_MAX_HEAD_DIMENSION + dimension];
        }
        __syncthreads();
    }

    for (int index = threadIdx.x;
         index < rowCount * headDimension;
         index += blockDim.x)
    {
        const int row = index / headDimension;
        const int dimension = index % headDimension;
        const int queryToken = batchBaseToken + queryTileStart + row;
        context[queryToken * modelDimension + head * headDimension + dimension] =
            outputTile[row * FLASH_MAX_HEAD_DIMENSION + dimension] /
            runningSumTile[row];
    }
    for (int row = threadIdx.x; row < rowCount; row += blockDim.x)
    {
        const int queryToken = batchBaseToken + queryTileStart + row;
        logSumExp[queryToken * headCount + head] =
            logf(runningSumTile[row]) + runningMaximumTile[row];
    }
}

__global__ void FlashAttentionBackwardQueryWmma64Kernel(
    const float* query,
    const float* key,
    const float* value,
    const float* contextGradient,
    const float* logSumExp,
    float* context,
    float* softmaxDot,
    float* queryGradient,
    int sequenceLength,
    int batchCount,
    int modelDimension,
    int headCount,
    int headDimension)
{
    extern __shared__ unsigned char sharedBytesRaw[];
    unsigned char* sharedBytes = sharedBytesRaw;
    __half* queryTile = AdvanceSharedPointer<__half>(
        sharedBytes,
        WMMA64_BACKWARD_QUERY_TILE * FLASH_MAX_HEAD_DIMENSION);
    __half* keyTile = AdvanceSharedPointer<__half>(
        sharedBytes,
        WMMA64_BACKWARD_KEY_TILE * FLASH_MAX_HEAD_DIMENSION);
    __half* valueTile = AdvanceSharedPointer<__half>(
        sharedBytes,
        WMMA64_BACKWARD_KEY_TILE * FLASH_MAX_HEAD_DIMENSION);
    __half* contextGradientTile = AdvanceSharedPointer<__half>(
        sharedBytes,
        WMMA64_BACKWARD_QUERY_TILE * FLASH_MAX_HEAD_DIMENSION);
    __half* dSTile = AdvanceSharedPointer<__half>(
        sharedBytes,
        WMMA64_BACKWARD_QUERY_TILE * WMMA64_BACKWARD_KEY_TILE);
    float* scoreTile = AdvanceSharedPointer<float>(
        sharedBytes,
        WMMA64_BACKWARD_QUERY_TILE * WMMA64_BACKWARD_KEY_TILE);
    float* scratchTile = AdvanceSharedPointer<float>(
        sharedBytes,
        WMMA64_BACKWARD_QUERY_TILE * WMMA64_BACKWARD_KEY_TILE);
    float* queryGradientTile = AdvanceSharedPointer<float>(
        sharedBytes,
        WMMA64_BACKWARD_QUERY_TILE * FLASH_MAX_HEAD_DIMENSION);
    float* rowSoftmaxDotTile = AdvanceSharedPointer<float>(
        sharedBytes,
        WMMA64_BACKWARD_QUERY_TILE);

    (void)context;

    const int batchIndex = blockIdx.y / headCount;
    const int head = blockIdx.y % headCount;
    const int batchBaseToken = batchIndex * sequenceLength;
    const int queryTileStart = blockIdx.x * WMMA64_BACKWARD_QUERY_TILE;
    const int rowCount = queryTileStart + WMMA64_BACKWARD_QUERY_TILE <= sequenceLength
        ? WMMA64_BACKWARD_QUERY_TILE
        : sequenceLength - queryTileStart;
    const float scale = rsqrtf(static_cast<float>(headDimension));

    LoadHalfTileFromGlobal(
        query,
        queryTile,
        WMMA64_BACKWARD_QUERY_TILE,
        headDimension,
        batchBaseToken,
        queryTileStart,
        sequenceLength,
        modelDimension,
        head);
    LoadHalfTileFromGlobal(
        contextGradient,
        contextGradientTile,
        WMMA64_BACKWARD_QUERY_TILE,
        headDimension,
        batchBaseToken,
        queryTileStart,
        sequenceLength,
        modelDimension,
        head);
    for (int index = threadIdx.x;
         index < WMMA64_BACKWARD_QUERY_TILE * FLASH_MAX_HEAD_DIMENSION;
         index += blockDim.x)
    {
        queryGradientTile[index] = 0.0f;
    }
    for (int row = threadIdx.x; row < WMMA64_BACKWARD_QUERY_TILE; row += blockDim.x)
    {
        rowSoftmaxDotTile[row] = 0.0f;
    }
    __syncthreads();

    for (int keyTileStart = 0;
         keyTileStart < sequenceLength;
         keyTileStart += WMMA64_BACKWARD_KEY_TILE)
    {
        const int columnCount =
            keyTileStart + WMMA64_BACKWARD_KEY_TILE <= sequenceLength
            ? WMMA64_BACKWARD_KEY_TILE
            : sequenceLength - keyTileStart;
        LoadHalfTileFromGlobal(
            key,
            keyTile,
            WMMA64_BACKWARD_KEY_TILE,
            headDimension,
            batchBaseToken,
            keyTileStart,
            sequenceLength,
            modelDimension,
            head);
        LoadHalfTileFromGlobal(
            value,
            valueTile,
            WMMA64_BACKWARD_KEY_TILE,
            headDimension,
            batchBaseToken,
            keyTileStart,
            sequenceLength,
            modelDimension,
            head);
        __syncthreads();

        ComputeWmmaScoreTile<WMMA64_BACKWARD_QUERY_TILE, WMMA64_BACKWARD_KEY_TILE>(
            queryTile,
            keyTile,
            scoreTile,
            headDimension);
        __syncthreads();
        ComputeWmmaScoreTile<WMMA64_BACKWARD_QUERY_TILE, WMMA64_BACKWARD_KEY_TILE>(
            contextGradientTile,
            valueTile,
            scratchTile,
            headDimension);
        __syncthreads();

        for (int row = threadIdx.x; row < rowCount; row += blockDim.x)
        {
            const int queryToken = queryTileStart + row;
            const float rowLogSumExp =
                logSumExp[(batchBaseToken + queryToken) * headCount + head];
            float rowSoftmaxDot = 0.0f;
            for (int column = 0; column < columnCount; ++column)
            {
                const int keyToken = keyTileStart + column;
                if (keyToken <= queryToken && keyToken < sequenceLength)
                {
                    const float score =
                        scoreTile[row * WMMA64_BACKWARD_KEY_TILE + column] * scale;
                    const float probability = expf(score - rowLogSumExp);
                    rowSoftmaxDot = fmaf(
                        scratchTile[row * WMMA64_BACKWARD_KEY_TILE + column],
                        probability,
                        rowSoftmaxDot);
                }
            }
            rowSoftmaxDotTile[row] += rowSoftmaxDot;
        }
        __syncthreads();
    }

    for (int row = threadIdx.x; row < rowCount; row += blockDim.x)
    {
        const int queryToken = queryTileStart + row;
        softmaxDot[(batchBaseToken + queryToken) * headCount + head] =
            rowSoftmaxDotTile[row];
    }
    __syncthreads();

    for (int keyTileStart = 0;
         keyTileStart < sequenceLength;
         keyTileStart += WMMA64_BACKWARD_KEY_TILE)
    {
        const int columnCount =
            keyTileStart + WMMA64_BACKWARD_KEY_TILE <= sequenceLength
            ? WMMA64_BACKWARD_KEY_TILE
            : sequenceLength - keyTileStart;
        LoadHalfTileFromGlobal(
            key,
            keyTile,
            WMMA64_BACKWARD_KEY_TILE,
            headDimension,
            batchBaseToken,
            keyTileStart,
            sequenceLength,
            modelDimension,
            head);
        LoadHalfTileFromGlobal(
            value,
            valueTile,
            WMMA64_BACKWARD_KEY_TILE,
            headDimension,
            batchBaseToken,
            keyTileStart,
            sequenceLength,
            modelDimension,
            head);
        __syncthreads();

        ComputeWmmaScoreTile<WMMA64_BACKWARD_QUERY_TILE, WMMA64_BACKWARD_KEY_TILE>(
            queryTile,
            keyTile,
            scoreTile,
            headDimension);
        __syncthreads();
        ComputeWmmaScoreTile<WMMA64_BACKWARD_QUERY_TILE, WMMA64_BACKWARD_KEY_TILE>(
            contextGradientTile,
            valueTile,
            scratchTile,
            headDimension);
        __syncthreads();

        for (int index = threadIdx.x;
             index < rowCount * columnCount;
             index += blockDim.x)
        {
            const int row = index / columnCount;
            const int column = index % columnCount;
            const int queryToken = queryTileStart + row;
            const int keyToken = keyTileStart + column;
            float scoreGradient = 0.0f;
            if (keyToken <= queryToken && keyToken < sequenceLength)
            {
                const float score =
                    scoreTile[row * WMMA64_BACKWARD_KEY_TILE + column] * scale;
                const float probability = expf(
                    score -
                    logSumExp[(batchBaseToken + queryToken) * headCount + head]);
                scoreGradient = probability *
                    (scratchTile[row * WMMA64_BACKWARD_KEY_TILE + column] -
                        rowSoftmaxDotTile[row]) *
                    scale;
            }
            dSTile[row * WMMA64_BACKWARD_KEY_TILE + column] =
                __float2half_rn(scoreGradient);
        }
        __syncthreads();

        ComputeWmmaProductTile<
            WMMA64_BACKWARD_QUERY_TILE,
            WMMA64_BACKWARD_KEY_TILE,
            FLASH_MAX_HEAD_DIMENSION>(
                dSTile,
                keyTile,
                scratchTile);
        __syncthreads();

        for (int index = threadIdx.x;
             index < rowCount * headDimension;
             index += blockDim.x)
        {
            const int row = index / headDimension;
            const int dimension = index % headDimension;
            queryGradientTile[row * FLASH_MAX_HEAD_DIMENSION + dimension] +=
                scratchTile[row * FLASH_MAX_HEAD_DIMENSION + dimension];
        }
        __syncthreads();
    }

    for (int index = threadIdx.x;
         index < rowCount * headDimension;
         index += blockDim.x)
    {
        const int row = index / headDimension;
        const int dimension = index % headDimension;
        const int queryToken = batchBaseToken + queryTileStart + row;
        queryGradient[
            queryToken * modelDimension + head * headDimension + dimension] =
            queryGradientTile[row * FLASH_MAX_HEAD_DIMENSION + dimension];
    }
}

__global__ void FlashAttentionBackwardKeyWmma64Kernel(
    const float* query,
    const float* key,
    const float* value,
    const float* contextGradient,
    const float* logSumExp,
    const float* softmaxDot,
    float* keyGradient,
    float* valueGradient,
    int sequenceLength,
    int batchCount,
    int modelDimension,
    int headCount,
    int headDimension)
{
    extern __shared__ unsigned char sharedBytesRaw[];
    unsigned char* sharedBytes = sharedBytesRaw;
    __half* keyTile = AdvanceSharedPointer<__half>(
        sharedBytes,
        WMMA64_BACKWARD_KEY_TILE * FLASH_MAX_HEAD_DIMENSION);
    __half* valueTile = AdvanceSharedPointer<__half>(
        sharedBytes,
        WMMA64_BACKWARD_KEY_TILE * FLASH_MAX_HEAD_DIMENSION);
    __half* queryTile = AdvanceSharedPointer<__half>(
        sharedBytes,
        WMMA64_BACKWARD_QUERY_TILE * FLASH_MAX_HEAD_DIMENSION);
    __half* contextGradientTile = AdvanceSharedPointer<__half>(
        sharedBytes,
        WMMA64_BACKWARD_QUERY_TILE * FLASH_MAX_HEAD_DIMENSION);
    __half* tileHalf = AdvanceSharedPointer<__half>(
        sharedBytes,
        WMMA64_BACKWARD_QUERY_TILE * WMMA64_BACKWARD_KEY_TILE);
    __half* transposeTile = AdvanceSharedPointer<__half>(
        sharedBytes,
        WMMA64_BACKWARD_QUERY_TILE * WMMA64_BACKWARD_KEY_TILE);
    float* workTile = AdvanceSharedPointer<float>(
        sharedBytes,
        WMMA64_BACKWARD_QUERY_TILE * WMMA64_BACKWARD_KEY_TILE);
    float* keyGradientTile = AdvanceSharedPointer<float>(
        sharedBytes,
        WMMA64_BACKWARD_KEY_TILE * FLASH_MAX_HEAD_DIMENSION);
    float* valueGradientTile = AdvanceSharedPointer<float>(
        sharedBytes,
        WMMA64_BACKWARD_KEY_TILE * FLASH_MAX_HEAD_DIMENSION);

    const int batchIndex = blockIdx.y / headCount;
    const int head = blockIdx.y % headCount;
    const int batchBaseToken = batchIndex * sequenceLength;
    const int keyTileStart = blockIdx.x * WMMA64_BACKWARD_KEY_TILE;
    const int keyCount = keyTileStart + WMMA64_BACKWARD_KEY_TILE <= sequenceLength
        ? WMMA64_BACKWARD_KEY_TILE
        : sequenceLength - keyTileStart;
    const float scale = rsqrtf(static_cast<float>(headDimension));

    LoadHalfTileFromGlobal(
        key,
        keyTile,
        WMMA64_BACKWARD_KEY_TILE,
        headDimension,
        batchBaseToken,
        keyTileStart,
        sequenceLength,
        modelDimension,
        head);
    LoadHalfTileFromGlobal(
        value,
        valueTile,
        WMMA64_BACKWARD_KEY_TILE,
        headDimension,
        batchBaseToken,
        keyTileStart,
        sequenceLength,
        modelDimension,
        head);
    for (int index = threadIdx.x;
         index < WMMA64_BACKWARD_KEY_TILE * FLASH_MAX_HEAD_DIMENSION;
         index += blockDim.x)
    {
        keyGradientTile[index] = 0.0f;
        valueGradientTile[index] = 0.0f;
    }
    __syncthreads();

    for (int queryTileStart = keyTileStart;
         queryTileStart < sequenceLength;
         queryTileStart += WMMA64_BACKWARD_QUERY_TILE)
    {
        const int rowCount =
            queryTileStart + WMMA64_BACKWARD_QUERY_TILE <= sequenceLength
            ? WMMA64_BACKWARD_QUERY_TILE
            : sequenceLength - queryTileStart;
        LoadHalfTileFromGlobal(
            query,
            queryTile,
            WMMA64_BACKWARD_QUERY_TILE,
            headDimension,
            batchBaseToken,
            queryTileStart,
            sequenceLength,
            modelDimension,
            head);
        LoadHalfTileFromGlobal(
            contextGradient,
            contextGradientTile,
            WMMA64_BACKWARD_QUERY_TILE,
            headDimension,
            batchBaseToken,
            queryTileStart,
            sequenceLength,
            modelDimension,
            head);
        __syncthreads();

        ComputeWmmaScoreTile<WMMA64_BACKWARD_QUERY_TILE, WMMA64_BACKWARD_KEY_TILE>(
            queryTile,
            keyTile,
            workTile,
            headDimension);
        __syncthreads();

        for (int index = threadIdx.x;
             index < rowCount * keyCount;
             index += blockDim.x)
        {
            const int row = index / keyCount;
            const int column = index % keyCount;
            const int queryToken = queryTileStart + row;
            const int keyToken = keyTileStart + column;
            float probability = 0.0f;
            if (queryToken >= keyToken && queryToken < sequenceLength)
            {
                const float score =
                    workTile[row * WMMA64_BACKWARD_KEY_TILE + column] * scale;
                probability = expf(
                    score -
                    logSumExp[(batchBaseToken + queryToken) * headCount + head]);
            }
            tileHalf[row * WMMA64_BACKWARD_KEY_TILE + column] =
                __float2half_rn(probability);
        }
        __syncthreads();

        TransposeHalfTile<WMMA64_BACKWARD_QUERY_TILE, WMMA64_BACKWARD_KEY_TILE>(
            tileHalf,
            transposeTile);
        __syncthreads();
        ComputeWmmaProductTile<
            WMMA64_BACKWARD_KEY_TILE,
            WMMA64_BACKWARD_QUERY_TILE,
            FLASH_MAX_HEAD_DIMENSION>(
                transposeTile,
                contextGradientTile,
                workTile);
        __syncthreads();
        for (int index = threadIdx.x;
             index < keyCount * headDimension;
             index += blockDim.x)
        {
            const int row = index / headDimension;
            const int dimension = index % headDimension;
            valueGradientTile[row * FLASH_MAX_HEAD_DIMENSION + dimension] +=
                workTile[row * FLASH_MAX_HEAD_DIMENSION + dimension];
        }
        __syncthreads();

        ComputeWmmaScoreTile<WMMA64_BACKWARD_QUERY_TILE, WMMA64_BACKWARD_KEY_TILE>(
            contextGradientTile,
            valueTile,
            workTile,
            headDimension);
        __syncthreads();
        for (int index = threadIdx.x;
             index < rowCount * keyCount;
             index += blockDim.x)
        {
            const int row = index / keyCount;
            const int column = index % keyCount;
            const int queryToken = queryTileStart + row;
            const int keyToken = keyTileStart + column;
            const float probability = __half2float(
                tileHalf[row * WMMA64_BACKWARD_KEY_TILE + column]);
            float scoreGradient = 0.0f;
            if (queryToken >= keyToken && queryToken < sequenceLength)
            {
                scoreGradient = probability *
                    (workTile[row * WMMA64_BACKWARD_KEY_TILE + column] -
                        softmaxDot[(batchBaseToken + queryToken) * headCount + head]) *
                    scale;
            }
            tileHalf[row * WMMA64_BACKWARD_KEY_TILE + column] =
                __float2half_rn(scoreGradient);
        }
        __syncthreads();

        TransposeHalfTile<WMMA64_BACKWARD_QUERY_TILE, WMMA64_BACKWARD_KEY_TILE>(
            tileHalf,
            transposeTile);
        __syncthreads();
        ComputeWmmaProductTile<
            WMMA64_BACKWARD_KEY_TILE,
            WMMA64_BACKWARD_QUERY_TILE,
            FLASH_MAX_HEAD_DIMENSION>(
                transposeTile,
                queryTile,
                workTile);
        __syncthreads();
        for (int index = threadIdx.x;
             index < keyCount * headDimension;
             index += blockDim.x)
        {
            const int row = index / headDimension;
            const int dimension = index % headDimension;
            keyGradientTile[row * FLASH_MAX_HEAD_DIMENSION + dimension] +=
                workTile[row * FLASH_MAX_HEAD_DIMENSION + dimension];
        }
        __syncthreads();
    }

    for (int index = threadIdx.x;
         index < keyCount * headDimension;
         index += blockDim.x)
    {
        const int row = index / headDimension;
        const int dimension = index % headDimension;
        const int keyToken = batchBaseToken + keyTileStart + row;
        keyGradient[
            keyToken * modelDimension + head * headDimension + dimension] =
            keyGradientTile[row * FLASH_MAX_HEAD_DIMENSION + dimension];
        valueGradient[
            keyToken * modelDimension + head * headDimension + dimension] =
            valueGradientTile[row * FLASH_MAX_HEAD_DIMENSION + dimension];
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
    int width,
    float beta)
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
    sums[column] = beta * sums[column] + sum;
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
    int sequenceLength,
    int batchCount,
    int vocabSize)
{
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int totalTokenCount = sequenceLength * batchCount;
    if (row >= totalTokenCount)
    {
        return;
    }
    const int localToken = row % sequenceLength;
    if (localToken + 1 >= sequenceLength)
    {
        tokenLosses[row] = 0.0f;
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
    int sequenceLength,
    int batchCount,
    int vocabSize,
    float batchLossScale)
{
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int totalTokenCount = sequenceLength * batchCount;
    if (row >= totalTokenCount)
    {
        return;
    }
    const float* rowLogits = logits + row * vocabSize;
    float* rowGradient = logitsGradient + row * vocabSize;
    const int localToken = row % sequenceLength;
    if (localToken + 1 >= sequenceLength)
    {
        for (int token = 0; token < vocabSize; ++token)
        {
            rowGradient[token] = 0.0f;
        }
        return;
    }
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
    const int totalActiveTokenCount = (sequenceLength - 1) * batchCount;
    const float lossScale =
        batchLossScale / static_cast<float>(totalActiveTokenCount);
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
    int sequenceLength,
    int batchCount,
    int modelDimension)
{
    if (blockIdx.x != 0 || threadIdx.x != 0)
    {
        return;
    }
    const int totalTokenCount = sequenceLength * batchCount;
    for (int tokenIndex = 0; tokenIndex < totalTokenCount; ++tokenIndex)
    {
        for (int dimension = 0; dimension < modelDimension; ++dimension)
        {
            embeddingGradient[tokens[tokenIndex] * modelDimension + dimension] +=
                stateGradient[tokenIndex * modelDimension + dimension];
        }
    }
}

__global__ void MeanLossKernel(
    const float* tokenLosses,
    float* meanLoss,
    int count,
    int denominatorCount)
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
    meanLoss[0] = total / static_cast<float>(denominatorCount);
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

class DeviceHalfTensorBuffer
{
public:
    DeviceHalfTensorBuffer() = default;

    ~DeviceHalfTensorBuffer()
    {
        Reset();
    }

    DeviceHalfTensorBuffer(const DeviceHalfTensorBuffer&) = delete;
    DeviceHalfTensorBuffer& operator=(const DeviceHalfTensorBuffer&) = delete;

public:
    bool EnsureCapacity(size_t elementCount, std::string& error)
    {
        count = elementCount;
        if (capacity >= elementCount)
        {
            return true;
        }
        Reset();
        const cudaError_t status = cudaMalloc(&data, elementCount * sizeof(__half));
        if (status != cudaSuccess)
        {
            error = "cudaMalloc half buffer failed: " +
                std::string(cudaGetErrorString(status));
            return false;
        }
        capacity = elementCount;
        count = elementCount;
        return true;
    }

    void Reset()
    {
        if (data != nullptr)
        {
            cudaFree(data);
            data = nullptr;
        }
        count = 0;
        capacity = 0;
    }

public:
    __half* data = nullptr;
    size_t count = 0;
    size_t capacity = 0;
};

class ReusableTiledAttentionBuffers
{
public:
    ReusableTiledAttentionBuffers(const ReusableTiledAttentionBuffers&) = delete;
    ReusableTiledAttentionBuffers& operator=(
        const ReusableTiledAttentionBuffers&) = delete;

public:
    static ReusableTiledAttentionBuffers& Instance()
    {
        static thread_local ReusableTiledAttentionBuffers instance;
        return instance;
    }

    bool EnsureForwardCapacity(
        int sequenceLength,
        int modelDimension,
        int headCount,
        std::string& error)
    {
        if (!PrepareDevice(error))
        {
            return false;
        }
        const size_t activationCount =
            static_cast<size_t>(sequenceLength) * modelDimension;
        return queryHalf.EnsureCapacity(activationCount, error) &&
            keyHalf.EnsureCapacity(activationCount, error) &&
            valueHalf.EnsureCapacity(activationCount, error) &&
            packedContext.EnsureCapacity(activationCount, error) &&
            scoreFloat.EnsureCapacity(
                static_cast<size_t>(headCount) * FLASH_QUERY_TILE * FLASH_KEY_TILE,
                error) &&
            probabilityHalf.EnsureCapacity(
                static_cast<size_t>(headCount) * FLASH_QUERY_TILE * FLASH_KEY_TILE,
                error) &&
            rowMaximum.EnsureCapacity(
                static_cast<size_t>(headCount) * FLASH_QUERY_TILE,
                error) &&
            rowSum.EnsureCapacity(
                static_cast<size_t>(headCount) * FLASH_QUERY_TILE,
                error) &&
            rowScale.EnsureCapacity(
                static_cast<size_t>(headCount) * FLASH_QUERY_TILE,
                error);
    }

    bool EnsureBackwardCapacity(
        int sequenceLength,
        int modelDimension,
        int headCount,
        std::string& error)
    {
        if (!EnsureForwardCapacity(
                sequenceLength,
                modelDimension,
                headCount,
                error))
        {
            return false;
        }
        const size_t activationCount =
            static_cast<size_t>(sequenceLength) * modelDimension;
        return contextGradientHalf.EnsureCapacity(activationCount, error) &&
            packedQueryGradient.EnsureCapacity(activationCount, error) &&
            packedKeyGradient.EnsureCapacity(activationCount, error) &&
            packedValueGradient.EnsureCapacity(activationCount, error) &&
            softmaxGradientHalf.EnsureCapacity(
                static_cast<size_t>(headCount) * FLASH_QUERY_TILE * FLASH_KEY_TILE,
                error) &&
            probabilityGradientFloat.EnsureCapacity(
                static_cast<size_t>(headCount) * FLASH_QUERY_TILE * FLASH_KEY_TILE,
                error);
    }

public:
    DeviceHalfTensorBuffer queryHalf;
    DeviceHalfTensorBuffer keyHalf;
    DeviceHalfTensorBuffer valueHalf;
    DeviceHalfTensorBuffer contextGradientHalf;
    DeviceHalfTensorBuffer probabilityHalf;
    DeviceHalfTensorBuffer softmaxGradientHalf;
    DeviceFloatBuffer packedContext;
    DeviceFloatBuffer packedQueryGradient;
    DeviceFloatBuffer packedKeyGradient;
    DeviceFloatBuffer packedValueGradient;
    DeviceFloatBuffer scoreFloat;
    DeviceFloatBuffer probabilityGradientFloat;
    DeviceFloatBuffer rowMaximum;
    DeviceFloatBuffer rowSum;
    DeviceFloatBuffer rowScale;

private:
    ReusableTiledAttentionBuffers() = default;

    bool PrepareDevice(std::string& error)
    {
        int selectedDevice = -1;
        const cudaError_t status = cudaGetDevice(&selectedDevice);
        if (status != cudaSuccess)
        {
            error = "cudaGetDevice for tiled attention buffers failed: " +
                std::string(cudaGetErrorString(status));
            return false;
        }
        if (selectedDevice != deviceIndex)
        {
            Reset();
            deviceIndex = selectedDevice;
        }
        return true;
    }

    void Reset()
    {
        queryHalf.Reset();
        keyHalf.Reset();
        valueHalf.Reset();
        contextGradientHalf.Reset();
        probabilityHalf.Reset();
        softmaxGradientHalf.Reset();
        packedContext.Reset();
        packedQueryGradient.Reset();
        packedKeyGradient.Reset();
        packedValueGradient.Reset();
        scoreFloat.Reset();
        probabilityGradientFloat.Reset();
        rowMaximum.Reset();
        rowSum.Reset();
        rowScale.Reset();
    }

private:
    int deviceIndex = -1;
};

__global__ void PackRowMajorHeadsToHalfKernel(
    const float* input,
    __half* output,
    int sequenceLength,
    int modelDimension,
    int headCount,
    int headDimension)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int elementCount = sequenceLength * modelDimension;
    if (index >= elementCount)
    {
        return;
    }
    const int token = index / modelDimension;
    const int dimension = index % modelDimension;
    const int head = dimension / headDimension;
    const int dimensionInHead = dimension % headDimension;
    const int packedIndex =
        (head * sequenceLength + token) * headDimension + dimensionInHead;
    output[packedIndex] = __float2half_rn(input[index]);
}

__global__ void UnpackHeadMajorFloatToRowMajorKernel(
    const float* input,
    float* output,
    int sequenceLength,
    int modelDimension,
    int headCount,
    int headDimension)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int elementCount = sequenceLength * modelDimension;
    if (index >= elementCount)
    {
        return;
    }
    const int token = index / modelDimension;
    const int dimension = index % modelDimension;
    const int head = dimension / headDimension;
    const int dimensionInHead = dimension % headDimension;
    const int packedIndex =
        (head * sequenceLength + token) * headDimension + dimensionInHead;
    output[index] = input[packedIndex];
}

__global__ void InitializeAttentionRowsKernel(
    float* rowMaximum,
    float* rowSum,
    float* rowScale,
    int rowCount,
    int headCount)
{
    const int rowHead = blockIdx.x * blockDim.x + threadIdx.x;
    if (rowHead >= rowCount * headCount)
    {
        return;
    }
    rowMaximum[rowHead] = -FLT_MAX;
    rowSum[rowHead] = 0.0f;
    rowScale[rowHead] = 0.0f;
}

__global__ void UpdateAttentionSoftmaxTileKernel(
    const float* scores,
    __half* probabilities,
    float* rowMaximum,
    float* rowSum,
    float* rowScale,
    int queryTileStart,
    int keyTileStart,
    int rowCount,
    int columnCount,
    int headCount,
    int sequenceLength)
{
    const int rowHead = static_cast<int>(blockIdx.x);
    if (rowHead >= rowCount * headCount)
    {
        return;
    }
    const int head = rowHead / rowCount;
    const int row = rowHead % rowCount;
    const int queryToken = queryTileStart + row;
    if (queryToken >= sequenceLength)
    {
        return;
    }

    const int tileOffset = head * rowCount * columnCount;
    const float previousMaximum = rowMaximum[rowHead];
    const float previousSum = rowSum[rowHead];
    float tileMaximum = -FLT_MAX;
    for (int column = 0; column < columnCount; ++column)
    {
        const int keyToken = keyTileStart + column;
        if (keyToken <= queryToken && keyToken < sequenceLength)
        {
            tileMaximum = fmaxf(
                tileMaximum,
                scores[tileOffset + row * columnCount + column]);
        }
    }
    const float nextMaximum = fmaxf(previousMaximum, tileMaximum);
    const float oldScale = previousMaximum == -FLT_MAX
        ? 0.0f
        : expf(previousMaximum - nextMaximum);
    float tileSum = 0.0f;
    for (int column = 0; column < columnCount; ++column)
    {
        const int keyToken = keyTileStart + column;
        float probability = 0.0f;
        if (keyToken <= queryToken && keyToken < sequenceLength)
        {
            probability = expf(
                scores[tileOffset + row * columnCount + column] - nextMaximum);
            tileSum += probability;
        }
        probabilities[tileOffset + row * columnCount + column] =
            __float2half_rn(probability);
    }
    rowMaximum[rowHead] = nextMaximum;
    rowSum[rowHead] = previousSum * oldScale + tileSum;
    rowScale[rowHead] = oldScale;
}

__global__ void RescaleAttentionContextKernel(
    float* context,
    const float* rowScale,
    int rowCount,
    int headDimension,
    int headCount,
    int headStride)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int elementCount = rowCount * headDimension * headCount;
    if (index >= elementCount)
    {
        return;
    }
    const int rowHead = index / headDimension;
    const int dimension = index % headDimension;
    const int head = rowHead / rowCount;
    const int row = rowHead % rowCount;
    context[head * headStride + row * headDimension + dimension] *= rowScale[rowHead];
}

__global__ void FinalizeAttentionContextKernel(
    float* context,
    const float* rowMaximum,
    const float* rowSum,
    float* logSumExp,
    int queryTileStart,
    int rowCount,
    int headDimension,
    int headCount,
    int headStride,
    int sequenceLength)
{
    const int rowHead = blockIdx.x * blockDim.x + threadIdx.x;
    if (rowHead >= rowCount * headCount)
    {
        return;
    }
    const int head = rowHead / rowCount;
    const int row = rowHead % rowCount;
    const int queryToken = queryTileStart + row;
    if (queryToken >= sequenceLength)
    {
        return;
    }
    const float denominator = rowSum[rowHead];
    for (int dimension = 0; dimension < headDimension; ++dimension)
    {
        context[head * headStride + row * headDimension + dimension] /= denominator;
    }
    logSumExp[queryToken * headCount + head] =
        rowMaximum[rowHead] + logf(denominator);
}

__global__ void ReconstructAttentionProbabilitiesKernel(
    const float* scores,
    const float* logSumExp,
    __half* probabilities,
    int queryTileStart,
    int keyTileStart,
    int rowCount,
    int columnCount,
    int headCount,
    int sequenceLength)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int elementCount = headCount * rowCount * columnCount;
    if (index >= elementCount)
    {
        return;
    }
    const int head = index / (rowCount * columnCount);
    const int rowColumn = index % (rowCount * columnCount);
    const int row = rowColumn / columnCount;
    const int column = rowColumn % columnCount;
    const int queryToken = queryTileStart + row;
    const int keyToken = keyTileStart + column;
    float probability = 0.0f;
    if (queryToken < sequenceLength &&
        keyToken <= queryToken &&
        keyToken < sequenceLength)
    {
        const float rowLogSumExp = logSumExp[queryToken * headCount + head];
        probability = expf(scores[index] - rowLogSumExp);
    }
    probabilities[index] = __float2half_rn(probability);
}

__global__ void ComputeSoftmaxBackwardTileKernel(
    const float* probabilityGradient,
    const __half* probabilities,
    __half* softmaxGradient,
    int queryTileStart,
    int keyTileStart,
    int rowCount,
    int columnCount,
    int headCount,
    int sequenceLength)
{
    const int rowHead = static_cast<int>(blockIdx.x);
    if (rowHead >= rowCount * headCount)
    {
        return;
    }
    const int head = rowHead / rowCount;
    const int row = rowHead % rowCount;
    const int tileOffset = head * rowCount * columnCount;
    const int queryToken = queryTileStart + row;
    if (queryToken >= sequenceLength)
    {
        return;
    }
    float rowDot = 0.0f;
    for (int column = 0; column < columnCount; ++column)
    {
        const int keyToken = keyTileStart + column;
        if (keyToken <= queryToken && keyToken < sequenceLength)
        {
            const float probability =
                __half2float(probabilities[tileOffset + row * columnCount + column]);
            rowDot = fmaf(
                probabilityGradient[tileOffset + row * columnCount + column],
                probability,
                rowDot);
        }
    }
    for (int column = 0; column < columnCount; ++column)
    {
        const int keyToken = keyTileStart + column;
        float scoreGradient = 0.0f;
        if (keyToken <= queryToken && keyToken < sequenceLength)
        {
            const float probability =
                __half2float(probabilities[tileOffset + row * columnCount + column]);
            scoreGradient = probability *
                (probabilityGradient[tileOffset + row * columnCount + column] - rowDot);
        }
        softmaxGradient[tileOffset + row * columnCount + column] =
            __float2half_rn(scoreGradient);
    }
}

bool RunRowMajorHalfGemmToFloat(
    cublasHandle_t handle,
    const __half* left,
    const __half* right,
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
    const cublasStatus_t status = cublasGemmEx(
        handle,
        rightOperation,
        leftOperation,
        columns,
        rows,
        reduction,
        &alpha,
        right,
        CUDA_R_16F,
        rightLeadingDimension,
        left,
        CUDA_R_16F,
        leftLeadingDimension,
        &beta,
        output,
        CUDA_R_32F,
        columns,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (status != CUBLAS_STATUS_SUCCESS)
    {
        error = "row-major half GEMM failed: " +
            std::string(CublasStatusName(status));
        return false;
    }
    return true;
}

bool RunStridedBatchedHalfGemmToFloat(
    cublasHandle_t handle,
    const __half* left,
    long long leftStride,
    const __half* right,
    long long rightStride,
    float* output,
    long long outputStride,
    int rows,
    int columns,
    int reduction,
    bool transposeLeft,
    bool transposeRight,
    float alpha,
    float beta,
    int batchCount,
    std::string& error)
{
    const cublasOperation_t rightOperation =
        transposeRight ? CUBLAS_OP_T : CUBLAS_OP_N;
    const cublasOperation_t leftOperation =
        transposeLeft ? CUBLAS_OP_T : CUBLAS_OP_N;
    const int rightLeadingDimension = transposeRight ? reduction : columns;
    const int leftLeadingDimension = transposeLeft ? rows : reduction;
    const cublasStatus_t status = cublasGemmStridedBatchedEx(
        handle,
        rightOperation,
        leftOperation,
        columns,
        rows,
        reduction,
        &alpha,
        right,
        CUDA_R_16F,
        rightLeadingDimension,
        rightStride,
        left,
        CUDA_R_16F,
        leftLeadingDimension,
        leftStride,
        &beta,
        output,
        CUDA_R_32F,
        columns,
        outputStride,
        batchCount,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (status != CUBLAS_STATUS_SUCCESS)
    {
        error = "strided batched half GEMM failed: " +
            std::string(CublasStatusName(status));
        return false;
    }
    return true;
}

bool RunAttentionForwardCublasTiled(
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
    int batchCount,
    int modelDimension,
    int headCount,
    std::string& error)
{
    if (batchCount != 1)
    {
        error =
            "tiled cuBLAS attention backend does not yet support batchCount > 1";
        return false;
    }
    const int headDimension = modelDimension / headCount;
    const long long headStride = static_cast<long long>(sequenceLength) * headDimension;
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
        query.data, sequenceLength, 1, headCount, headDimension);
    RopeSequenceInPlaceKernel<<<pairBlocks, THREAD_COUNT>>>(
        key.data, sequenceLength, 1, headCount, headDimension);
    if (cudaGetLastError() != cudaSuccess)
    {
        error = "tiled attention RoPE launch failed";
        return false;
    }

    ReusableTiledAttentionBuffers& buffers =
        ReusableTiledAttentionBuffers::Instance();
    if (!buffers.EnsureForwardCapacity(
            sequenceLength,
            modelDimension,
            headCount,
            error))
    {
        return false;
    }

    const int activationCount = sequenceLength * modelDimension;
    const int activationBlocks = (activationCount + THREAD_COUNT - 1) / THREAD_COUNT;
    PackRowMajorHeadsToHalfKernel<<<activationBlocks, THREAD_COUNT>>>(
        query.data,
        buffers.queryHalf.data,
        sequenceLength,
        modelDimension,
        headCount,
        headDimension);
    PackRowMajorHeadsToHalfKernel<<<activationBlocks, THREAD_COUNT>>>(
        key.data,
        buffers.keyHalf.data,
        sequenceLength,
        modelDimension,
        headCount,
        headDimension);
    PackRowMajorHeadsToHalfKernel<<<activationBlocks, THREAD_COUNT>>>(
        value.data,
        buffers.valueHalf.data,
        sequenceLength,
        modelDimension,
        headCount,
        headDimension);
    if (!buffers.packedContext.Zero(error))
    {
        return false;
    }

    for (int queryTileStart = 0;
         queryTileStart < sequenceLength;
         queryTileStart += FLASH_QUERY_TILE)
    {
        const int rowCount = queryTileStart + FLASH_QUERY_TILE <= sequenceLength
            ? FLASH_QUERY_TILE
            : sequenceLength - queryTileStart;
        const int rowHeadCount = rowCount * headCount;
        const int rowHeadBlocks = (rowHeadCount + THREAD_COUNT - 1) / THREAD_COUNT;
        InitializeAttentionRowsKernel<<<rowHeadBlocks, THREAD_COUNT>>>(
            buffers.rowMaximum.data,
            buffers.rowSum.data,
            buffers.rowScale.data,
            rowCount,
            headCount);
        for (int keyTileStart = 0;
             keyTileStart <= queryTileStart;
             keyTileStart += FLASH_KEY_TILE)
        {
            const int columnCount =
                keyTileStart + FLASH_KEY_TILE <= sequenceLength
                ? FLASH_KEY_TILE
                : sequenceLength - keyTileStart;
            if (!RunStridedBatchedHalfGemmToFloat(
                    handle,
                    buffers.queryHalf.data +
                        static_cast<size_t>(queryTileStart) * headDimension,
                    headStride,
                    buffers.keyHalf.data +
                        static_cast<size_t>(keyTileStart) * headDimension,
                    headStride,
                    buffers.scoreFloat.data,
                    static_cast<long long>(rowCount) * columnCount,
                    rowCount,
                    columnCount,
                    headDimension,
                    false,
                    true,
                    rsqrtf(static_cast<float>(headDimension)),
                    0.0f,
                    headCount,
                    error))
            {
                return false;
            }
            UpdateAttentionSoftmaxTileKernel<<<rowHeadCount, 1>>>(
                buffers.scoreFloat.data,
                buffers.probabilityHalf.data,
                buffers.rowMaximum.data,
                buffers.rowSum.data,
                buffers.rowScale.data,
                queryTileStart,
                keyTileStart,
                rowCount,
                columnCount,
                headCount,
                sequenceLength);
            const int contextTileCount = rowCount * headDimension * headCount;
            const int contextBlocks =
                (contextTileCount + THREAD_COUNT - 1) / THREAD_COUNT;
            RescaleAttentionContextKernel<<<contextBlocks, THREAD_COUNT>>>(
                buffers.packedContext.data +
                    static_cast<size_t>(queryTileStart) * headDimension,
                buffers.rowScale.data,
                rowCount,
                headDimension,
                headCount,
                static_cast<int>(headStride));
            if (!RunStridedBatchedHalfGemmToFloat(
                    handle,
                    buffers.probabilityHalf.data,
                    static_cast<long long>(rowCount) * columnCount,
                    buffers.valueHalf.data +
                        static_cast<size_t>(keyTileStart) * headDimension,
                    headStride,
                    buffers.packedContext.data +
                        static_cast<size_t>(queryTileStart) * headDimension,
                    headStride,
                    rowCount,
                    headDimension,
                    columnCount,
                    false,
                    false,
                    1.0f,
                    1.0f,
                    headCount,
                    error))
            {
                return false;
            }
        }
        FinalizeAttentionContextKernel<<<rowHeadBlocks, THREAD_COUNT>>>(
            buffers.packedContext.data +
                static_cast<size_t>(queryTileStart) * headDimension,
            buffers.rowMaximum.data,
            buffers.rowSum.data,
            logSumExp.data,
            queryTileStart,
            rowCount,
            headDimension,
            headCount,
            static_cast<int>(headStride),
            sequenceLength);
    }

    UnpackHeadMajorFloatToRowMajorKernel<<<activationBlocks, THREAD_COUNT>>>(
        buffers.packedContext.data,
        context.data,
        sequenceLength,
        modelDimension,
        headCount,
        headDimension);
    if (cudaGetLastError() != cudaSuccess)
    {
        error = "tiled attention unpack launch failed";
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

bool RunAttentionBackwardCublasTiled(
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
    int batchCount,
    int modelDimension,
    int headCount,
    std::string& error)
{
    if (batchCount != 1)
    {
        error =
            "tiled cuBLAS attention backward backend does not yet support batchCount > 1";
        return false;
    }
    const int headDimension = modelDimension / headCount;
    const long long headStride = static_cast<long long>(sequenceLength) * headDimension;
    cublasHandle_t handle = nullptr;
    if (!ReusableCublasHandle::Instance().Get(handle, error) ||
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
            error))
    {
        return false;
    }

    ReusableTiledAttentionBuffers& buffers =
        ReusableTiledAttentionBuffers::Instance();
    if (!buffers.EnsureBackwardCapacity(
            sequenceLength,
            modelDimension,
            headCount,
            error))
    {
        return false;
    }

    const int activationCount = sequenceLength * modelDimension;
    const int activationBlocks = (activationCount + THREAD_COUNT - 1) / THREAD_COUNT;
    PackRowMajorHeadsToHalfKernel<<<activationBlocks, THREAD_COUNT>>>(
        query.data,
        buffers.queryHalf.data,
        sequenceLength,
        modelDimension,
        headCount,
        headDimension);
    PackRowMajorHeadsToHalfKernel<<<activationBlocks, THREAD_COUNT>>>(
        key.data,
        buffers.keyHalf.data,
        sequenceLength,
        modelDimension,
        headCount,
        headDimension);
    PackRowMajorHeadsToHalfKernel<<<activationBlocks, THREAD_COUNT>>>(
        value.data,
        buffers.valueHalf.data,
        sequenceLength,
        modelDimension,
        headCount,
        headDimension);
    PackRowMajorHeadsToHalfKernel<<<activationBlocks, THREAD_COUNT>>>(
        contextGradient.data,
        buffers.contextGradientHalf.data,
        sequenceLength,
        modelDimension,
        headCount,
        headDimension);
    if (!buffers.packedQueryGradient.Zero(error) ||
        !buffers.packedKeyGradient.Zero(error) ||
        !buffers.packedValueGradient.Zero(error))
    {
        return false;
    }

    for (int queryTileStart = 0;
         queryTileStart < sequenceLength;
         queryTileStart += FLASH_QUERY_TILE)
    {
        const int rowCount = queryTileStart + FLASH_QUERY_TILE <= sequenceLength
            ? FLASH_QUERY_TILE
            : sequenceLength - queryTileStart;
        for (int keyTileStart = 0;
             keyTileStart <= queryTileStart;
             keyTileStart += FLASH_KEY_TILE)
        {
            const int columnCount =
                keyTileStart + FLASH_KEY_TILE <= sequenceLength
                ? FLASH_KEY_TILE
                : sequenceLength - keyTileStart;
            if (!RunStridedBatchedHalfGemmToFloat(
                    handle,
                    buffers.queryHalf.data +
                        static_cast<size_t>(queryTileStart) * headDimension,
                    headStride,
                    buffers.keyHalf.data +
                        static_cast<size_t>(keyTileStart) * headDimension,
                    headStride,
                    buffers.scoreFloat.data,
                    static_cast<long long>(rowCount) * columnCount,
                    rowCount,
                    columnCount,
                    headDimension,
                    false,
                    true,
                    rsqrtf(static_cast<float>(headDimension)),
                    0.0f,
                    headCount,
                    error))
            {
                return false;
            }
            const int probabilityCount = rowCount * columnCount * headCount;
            const int probabilityBlocks =
                (probabilityCount + THREAD_COUNT - 1) / THREAD_COUNT;
            ReconstructAttentionProbabilitiesKernel<<<
                probabilityBlocks,
                THREAD_COUNT>>>(
                buffers.scoreFloat.data,
                logSumExp.data,
                buffers.probabilityHalf.data,
                queryTileStart,
                keyTileStart,
                rowCount,
                columnCount,
                headCount,
                sequenceLength);
            if (!RunStridedBatchedHalfGemmToFloat(
                    handle,
                    buffers.contextGradientHalf.data +
                        static_cast<size_t>(queryTileStart) * headDimension,
                    headStride,
                    buffers.valueHalf.data +
                        static_cast<size_t>(keyTileStart) * headDimension,
                    headStride,
                    buffers.probabilityGradientFloat.data,
                    static_cast<long long>(rowCount) * columnCount,
                    rowCount,
                    columnCount,
                    headDimension,
                    false,
                    true,
                    1.0f,
                    0.0f,
                    headCount,
                    error))
            {
                return false;
            }
            ComputeSoftmaxBackwardTileKernel<<<rowCount * headCount, 1>>>(
                buffers.probabilityGradientFloat.data,
                buffers.probabilityHalf.data,
                buffers.softmaxGradientHalf.data,
                queryTileStart,
                keyTileStart,
                rowCount,
                columnCount,
                headCount,
                sequenceLength);
            if (!RunStridedBatchedHalfGemmToFloat(
                    handle,
                    buffers.softmaxGradientHalf.data,
                    static_cast<long long>(rowCount) * columnCount,
                    buffers.keyHalf.data +
                        static_cast<size_t>(keyTileStart) * headDimension,
                    headStride,
                    buffers.packedQueryGradient.data +
                        static_cast<size_t>(queryTileStart) * headDimension,
                    headStride,
                    rowCount,
                    headDimension,
                    columnCount,
                    false,
                    false,
                    rsqrtf(static_cast<float>(headDimension)),
                    1.0f,
                    headCount,
                    error) ||
                !RunStridedBatchedHalfGemmToFloat(
                    handle,
                    buffers.probabilityHalf.data,
                    static_cast<long long>(rowCount) * columnCount,
                    buffers.contextGradientHalf.data +
                        static_cast<size_t>(queryTileStart) * headDimension,
                    headStride,
                    buffers.packedValueGradient.data +
                        static_cast<size_t>(keyTileStart) * headDimension,
                    headStride,
                    columnCount,
                    headDimension,
                    rowCount,
                    true,
                    false,
                    1.0f,
                    1.0f,
                    headCount,
                    error) ||
                !RunStridedBatchedHalfGemmToFloat(
                    handle,
                    buffers.softmaxGradientHalf.data,
                    static_cast<long long>(rowCount) * columnCount,
                    buffers.queryHalf.data +
                        static_cast<size_t>(queryTileStart) * headDimension,
                    headStride,
                    buffers.packedKeyGradient.data +
                        static_cast<size_t>(keyTileStart) * headDimension,
                    headStride,
                    columnCount,
                    headDimension,
                    rowCount,
                    true,
                    false,
                    rsqrtf(static_cast<float>(headDimension)),
                    1.0f,
                    headCount,
                    error))
            {
                return false;
            }
        }
    }

    UnpackHeadMajorFloatToRowMajorKernel<<<activationBlocks, THREAD_COUNT>>>(
        buffers.packedQueryGradient.data,
        queryGradient.data,
        sequenceLength,
        modelDimension,
        headCount,
        headDimension);
    UnpackHeadMajorFloatToRowMajorKernel<<<activationBlocks, THREAD_COUNT>>>(
        buffers.packedKeyGradient.data,
        keyGradient.data,
        sequenceLength,
        modelDimension,
        headCount,
        headDimension);
    UnpackHeadMajorFloatToRowMajorKernel<<<activationBlocks, THREAD_COUNT>>>(
        buffers.packedValueGradient.data,
        valueGradient.data,
        sequenceLength,
        modelDimension,
        headCount,
        headDimension);

    const int pairCount = sequenceLength * headCount * (headDimension / 2);
    const int pairBlocks = (pairCount + THREAD_COUNT - 1) / THREAD_COUNT;
    RopeSequenceBackwardInPlaceKernel<<<pairBlocks, THREAD_COUNT>>>(
        queryGradient.data, sequenceLength, 1, headCount, headDimension);
    RopeSequenceBackwardInPlaceKernel<<<pairBlocks, THREAD_COUNT>>>(
        keyGradient.data, sequenceLength, 1, headCount, headDimension);

    if (!RunRowMajorGemm(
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
            sequenceLength, modelDimension, modelDimension, false, true, 1.0f, 1.0f, error))
    {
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
        query.data, sequenceLength, 1, headCount, headDimension);
    RopeSequenceInPlaceKernel<<<pairBlocks, THREAD_COUNT>>>(
        key.data, sequenceLength, 1, headCount, headDimension);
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
    const DeviceHalfBuffer* wqHalf,
    const DeviceHalfBuffer* wkHalf,
    const DeviceHalfBuffer* wvHalf,
    const DeviceHalfBuffer* woHalf,
    DeviceFloatBuffer& query,
    DeviceFloatBuffer& key,
    DeviceFloatBuffer& value,
    DeviceFloatBuffer& context,
    DeviceFloatBuffer& logSumExp,
    DeviceFloatBuffer& output,
    int sequenceLength,
    int batchCount,
    int modelDimension,
    int headCount,
    std::string& error)
{
    auto RunAttentionProjectQkvRope = [&]() -> bool
    {
        cublasHandle_t handle = nullptr;
        if (!ReusableCublasHandle::Instance().Get(handle, error) ||
            !RunRowMajorGemm(handle, input.data, wq.data, query.data,
                sequenceLength * batchCount, modelDimension, modelDimension, false, false, 1.0f, 0.0f, error,
                wqHalf != nullptr ? wqHalf->data : nullptr) ||
            !RunRowMajorGemm(handle, input.data, wk.data, key.data,
                sequenceLength * batchCount, modelDimension, modelDimension, false, false, 1.0f, 0.0f, error,
                wkHalf != nullptr ? wkHalf->data : nullptr) ||
            !RunRowMajorGemm(handle, input.data, wv.data, value.data,
                sequenceLength * batchCount, modelDimension, modelDimension, false, false, 1.0f, 0.0f, error,
                wvHalf != nullptr ? wvHalf->data : nullptr))
        {
            return false;
        }

        const int headDimension = modelDimension / headCount;
        const int pairCount =
            sequenceLength * batchCount * headCount * (headDimension / 2);
        const int pairBlocks = (pairCount + THREAD_COUNT - 1) / THREAD_COUNT;
        RopeSequenceInPlaceKernel<<<pairBlocks, THREAD_COUNT>>>(
            query.data, sequenceLength, batchCount, headCount, headDimension);
        RopeSequenceInPlaceKernel<<<pairBlocks, THREAD_COUNT>>>(
            key.data, sequenceLength, batchCount, headCount, headDimension);
        return true;
    };

    const int headDimension = modelDimension / headCount;
    if (headDimension <= 0 || headDimension > FLASH_MAX_HEAD_DIMENSION)
    {
        error = "FlashAttention forward supports head dimensions from 1 through " +
            std::to_string(FLASH_MAX_HEAD_DIMENSION);
        return false;
    }
    const CudaResidentAttentionImplementation attentionImplementation =
        GetCudaResidentAttentionImplementation();
    if ((attentionImplementation ==
            CudaResidentAttentionImplementation::TensorCoreWmma ||
         attentionImplementation ==
            CudaResidentAttentionImplementation::TensorCoreWmma64) &&
        headDimension != FLASH_MAX_HEAD_DIMENSION)
    {
        error =
            "resident tensorcore_wmma attention backends currently require "
            "head dimension 64";
        return false;
    }

    switch (GetCudaResidentAttentionImplementation())
    {
        case CudaResidentAttentionImplementation::LegacyFlash:
            break;

        case CudaResidentAttentionImplementation::TensorCoreCublasTiled:
            return RunAttentionForwardCublasTiled(
                input,
                wq,
                wk,
                wv,
                wo,
                query,
                key,
                value,
                context,
                logSumExp,
                output,
                sequenceLength,
                batchCount,
                modelDimension,
                headCount,
                error);

        case CudaResidentAttentionImplementation::TensorCoreWmma:
        case CudaResidentAttentionImplementation::TensorCoreWmma64:
            break;
    }

    if (!RunAttentionProjectQkvRope())
    {
        return false;
    }

    const bool useWmma32 =
        GetCudaResidentAttentionImplementation() ==
        CudaResidentAttentionImplementation::TensorCoreWmma;
    const bool useWmma64 =
        GetCudaResidentAttentionImplementation() ==
        CudaResidentAttentionImplementation::TensorCoreWmma64;
    const int queryTileSize = useWmma64 ? WMMA64_QUERY_TILE : FLASH_QUERY_TILE;
    const dim3 grid(
        static_cast<unsigned int>(
            (sequenceLength + queryTileSize - 1) / queryTileSize),
        static_cast<unsigned int>(batchCount * headCount),
        1);
    if (useWmma32)
    {
        FlashAttentionForwardWmmaKernel<<<grid, THREAD_COUNT>>>(
            query.data,
            key.data,
            value.data,
            context.data,
            logSumExp.data,
            sequenceLength,
            batchCount,
            modelDimension,
            headCount,
            headDimension);
    }
    else if (useWmma64)
    {
        if (!ConfigureWmma64KernelSharedMemory(
                FlashAttentionForwardWmma64Kernel,
                ForwardWmma64SharedBytes(),
                "FlashAttentionForwardWmma64Kernel",
                error))
        {
            return false;
        }
        FlashAttentionForwardWmma64Kernel<<<
            grid,
            WMMA64_THREAD_COUNT,
            ForwardWmma64SharedBytes()>>>(
                query.data,
                key.data,
                value.data,
                context.data,
                logSumExp.data,
                sequenceLength,
                batchCount,
                modelDimension,
                headCount,
                headDimension);
    }
    else
    {
        FlashAttentionForwardKernel<<<grid, THREAD_COUNT>>>(
            query.data,
            key.data,
            value.data,
            context.data,
            logSumExp.data,
            sequenceLength,
            batchCount,
            modelDimension,
            headCount,
            headDimension);
    }
    const cudaError_t kernelStatus = cudaGetLastError();
    if (kernelStatus != cudaSuccess)
    {
        error = "FlashAttention forward launch failed: " +
            std::string(cudaGetErrorString(kernelStatus));
        return false;
    }

    cublasHandle_t handle = nullptr;
    if (!ReusableCublasHandle::Instance().Get(handle, error))
    {
        return false;
    }
    return RunRowMajorGemm(
        handle,
        context.data,
        wo.data,
        output.data,
        sequenceLength * batchCount,
        modelDimension,
        modelDimension,
        false,
        false,
        1.0f,
        0.0f,
        error,
        woHalf != nullptr ? woHalf->data : nullptr);
}

bool RunAttentionProjectQkvRopeOnly(
    const DeviceFloatBuffer& input,
    const DeviceFloatBuffer& wq,
    const DeviceFloatBuffer& wk,
    const DeviceFloatBuffer& wv,
    const DeviceHalfBuffer* wqHalf,
    const DeviceHalfBuffer* wkHalf,
    const DeviceHalfBuffer* wvHalf,
    DeviceFloatBuffer& query,
    DeviceFloatBuffer& key,
    DeviceFloatBuffer& value,
    int sequenceLength,
    int batchCount,
    int modelDimension,
    int headCount,
    std::string& error)
{
    const int headDimension = modelDimension / headCount;
    if (headDimension <= 0 || headDimension > FLASH_MAX_HEAD_DIMENSION)
    {
        error = "attention projection supports head dimensions from 1 through " +
            std::to_string(FLASH_MAX_HEAD_DIMENSION);
        return false;
    }

    cublasHandle_t handle = nullptr;
    if (!ReusableCublasHandle::Instance().Get(handle, error) ||
        !RunRowMajorGemm(handle, input.data, wq.data, query.data,
            sequenceLength * batchCount, modelDimension, modelDimension, false, false, 1.0f, 0.0f, error,
            wqHalf != nullptr ? wqHalf->data : nullptr) ||
        !RunRowMajorGemm(handle, input.data, wk.data, key.data,
            sequenceLength * batchCount, modelDimension, modelDimension, false, false, 1.0f, 0.0f, error,
            wkHalf != nullptr ? wkHalf->data : nullptr) ||
        !RunRowMajorGemm(handle, input.data, wv.data, value.data,
            sequenceLength * batchCount, modelDimension, modelDimension, false, false, 1.0f, 0.0f, error,
            wvHalf != nullptr ? wvHalf->data : nullptr))
    {
        return false;
    }

    const int pairCount =
        sequenceLength * batchCount * headCount * (headDimension / 2);
    const int pairBlocks = (pairCount + THREAD_COUNT - 1) / THREAD_COUNT;
    RopeSequenceInPlaceKernel<<<pairBlocks, THREAD_COUNT>>>(
        query.data, sequenceLength, batchCount, headCount, headDimension);
    RopeSequenceInPlaceKernel<<<pairBlocks, THREAD_COUNT>>>(
        key.data, sequenceLength, batchCount, headCount, headDimension);
    return true;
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
        queryGradient.data, sequenceLength, 1, headCount, headDimension);
    RopeSequenceBackwardInPlaceKernel<<<pairBlocks, THREAD_COUNT>>>(
        keyGradient.data, sequenceLength, 1, headCount, headDimension);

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
    const DeviceHalfBuffer* wqHalf,
    const DeviceHalfBuffer* wkHalf,
    const DeviceHalfBuffer* wvHalf,
    const DeviceHalfBuffer* woHalf,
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
    int batchCount,
    int modelDimension,
    int headCount,
    float paramGradBeta,
    std::string& error)
{
    switch (GetCudaResidentAttentionImplementation())
    {
        case CudaResidentAttentionImplementation::LegacyFlash:
            break;

        case CudaResidentAttentionImplementation::TensorCoreCublasTiled:
            return RunAttentionBackwardCublasTiled(
                input,
                wq,
                wk,
                wv,
                wo,
                upstream,
                query,
                key,
                value,
                logSumExp,
                context,
                queryGradient,
                keyGradient,
                valueGradient,
                contextGradient,
                inputGradient,
                wqGradient,
                wkGradient,
                wvGradient,
                woGradient,
                sequenceLength,
                batchCount,
                modelDimension,
                headCount,
                error);

        case CudaResidentAttentionImplementation::TensorCoreWmma:
        case CudaResidentAttentionImplementation::TensorCoreWmma64:
            break;
    }

    const int headDimension = modelDimension / headCount;
    if (headDimension <= 0 || headDimension > FLASH_MAX_HEAD_DIMENSION)
    {
        error = "FlashAttention backward supports head dimensions from 1 through " +
            std::to_string(FLASH_MAX_HEAD_DIMENSION);
        return false;
    }
    const CudaResidentAttentionImplementation attentionImplementation =
        GetCudaResidentAttentionImplementation();
    if ((attentionImplementation ==
            CudaResidentAttentionImplementation::TensorCoreWmma ||
         attentionImplementation ==
            CudaResidentAttentionImplementation::TensorCoreWmma64) &&
        headDimension != FLASH_MAX_HEAD_DIMENSION)
    {
        error =
            "resident tensorcore_wmma attention backends currently require "
            "head dimension 64";
        return false;
    }

    DeviceFloatBuffer softmaxDot;
    if (!softmaxDot.Allocate(
            static_cast<size_t>(sequenceLength) * batchCount * headCount,
            error))
    {
        return false;
    }
    cublasHandle_t handle = nullptr;
    if (!ReusableCublasHandle::Instance().Get(handle, error))
    {
        return false;
    }
    if (!RunRowMajorGemm(
            handle,
            upstream.data,
            wo.data,
            contextGradient.data,
            sequenceLength * batchCount,
            modelDimension,
            modelDimension,
            false,
            true,
            1.0f,
            0.0f,
            error,
            woHalf != nullptr ? woHalf->data : nullptr))
    {
        return false;
    }

    const bool useWmma32 =
        GetCudaResidentAttentionImplementation() ==
        CudaResidentAttentionImplementation::TensorCoreWmma;
    const bool useWmma64 =
        GetCudaResidentAttentionImplementation() ==
        CudaResidentAttentionImplementation::TensorCoreWmma64;
    const int backwardQueryTileSize =
        useWmma64 ? WMMA64_BACKWARD_QUERY_TILE : RESIDENT_BACKWARD_QUERY_TILE;
    const int backwardKeyTileSize =
        useWmma64 ? WMMA64_BACKWARD_KEY_TILE : RESIDENT_BACKWARD_KEY_TILE;
    const dim3 queryGrid(
        static_cast<unsigned int>(
            (sequenceLength + backwardQueryTileSize - 1) /
                backwardQueryTileSize),
        static_cast<unsigned int>(batchCount * headCount),
        1);
    const dim3 keyGrid(
        static_cast<unsigned int>(
            (sequenceLength + backwardKeyTileSize - 1) /
                backwardKeyTileSize),
        static_cast<unsigned int>(batchCount * headCount),
        1);
    if (useWmma32)
    {
        FlashAttentionBackwardQueryWmmaKernel<<<queryGrid, THREAD_COUNT>>>(
            query.data,
            key.data,
            value.data,
            contextGradient.data,
            logSumExp.data,
            context.data,
            softmaxDot.data,
            queryGradient.data,
            sequenceLength,
            batchCount,
            modelDimension,
            headCount,
            headDimension);
        FlashAttentionBackwardKeyWmmaKernel<<<keyGrid, THREAD_COUNT>>>(
            query.data,
            key.data,
            value.data,
            contextGradient.data,
            logSumExp.data,
            softmaxDot.data,
            keyGradient.data,
            valueGradient.data,
            sequenceLength,
            batchCount,
            modelDimension,
            headCount,
            headDimension);
    }
    else if (useWmma64)
    {
        if (!ConfigureWmma64KernelSharedMemory(
                FlashAttentionBackwardQueryWmma64Kernel,
                BackwardQueryWmma64SharedBytes(),
                "FlashAttentionBackwardQueryWmma64Kernel",
                error) ||
            !ConfigureWmma64KernelSharedMemory(
                FlashAttentionBackwardKeyWmma64Kernel,
                BackwardKeyWmma64SharedBytes(),
                "FlashAttentionBackwardKeyWmma64Kernel",
                error))
        {
            return false;
        }
        FlashAttentionBackwardQueryWmma64Kernel<<<
            queryGrid,
            WMMA64_THREAD_COUNT,
            BackwardQueryWmma64SharedBytes()>>>(
                query.data,
                key.data,
                value.data,
                contextGradient.data,
                logSumExp.data,
                context.data,
                softmaxDot.data,
                queryGradient.data,
                sequenceLength,
                batchCount,
                modelDimension,
                headCount,
                headDimension);
        FlashAttentionBackwardKeyWmma64Kernel<<<
            keyGrid,
            WMMA64_THREAD_COUNT,
            BackwardKeyWmma64SharedBytes()>>>(
                query.data,
                key.data,
                value.data,
                contextGradient.data,
                logSumExp.data,
                softmaxDot.data,
                keyGradient.data,
                valueGradient.data,
                sequenceLength,
                batchCount,
                modelDimension,
                headCount,
                headDimension);
    }
    else
    {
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
            batchCount,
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
            batchCount,
            modelDimension,
            headCount,
            headDimension);
    }
    const cudaError_t kernelStatus = cudaGetLastError();
    if (kernelStatus != cudaSuccess)
    {
        error = "FlashAttention backward launch failed: " +
            std::string(cudaGetErrorString(kernelStatus));
        return false;
    }

    if (!RunRowMajorGemm(
            handle,
            context.data,
            upstream.data,
            woGradient.data,
            modelDimension,
            modelDimension,
            sequenceLength * batchCount,
            true,
            false,
            1.0f,
            paramGradBeta,
            error))
    {
        return false;
    }

    const int pairCount =
        sequenceLength * batchCount * headCount * (headDimension / 2);
    const int pairBlocks = (pairCount + THREAD_COUNT - 1) / THREAD_COUNT;
    RopeSequenceBackwardInPlaceKernel<<<pairBlocks, THREAD_COUNT>>>(
        queryGradient.data, sequenceLength, batchCount, headCount, headDimension);
    RopeSequenceBackwardInPlaceKernel<<<pairBlocks, THREAD_COUNT>>>(
        keyGradient.data, sequenceLength, batchCount, headCount, headDimension);

    if (!RunRowMajorGemm(handle, input.data, queryGradient.data, wqGradient.data,
            modelDimension, modelDimension, sequenceLength * batchCount, true, false, 1.0f, paramGradBeta, error) ||
        !RunRowMajorGemm(handle, input.data, keyGradient.data, wkGradient.data,
            modelDimension, modelDimension, sequenceLength * batchCount, true, false, 1.0f, paramGradBeta, error) ||
        !RunRowMajorGemm(handle, input.data, valueGradient.data, wvGradient.data,
            modelDimension, modelDimension, sequenceLength * batchCount, true, false, 1.0f, paramGradBeta, error) ||
        !RunRowMajorGemm(handle, queryGradient.data, wq.data, inputGradient.data,
            sequenceLength * batchCount, modelDimension, modelDimension, false, true, 1.0f, 0.0f, error,
            wqHalf != nullptr ? wqHalf->data : nullptr) ||
        !RunRowMajorGemm(handle, keyGradient.data, wk.data, inputGradient.data,
            sequenceLength * batchCount, modelDimension, modelDimension, false, true, 1.0f, 1.0f, error,
            wkHalf != nullptr ? wkHalf->data : nullptr) ||
        !RunRowMajorGemm(handle, valueGradient.data, wv.data, inputGradient.data,
            sequenceLength * batchCount, modelDimension, modelDimension, false, true, 1.0f, 1.0f, error,
            wvHalf != nullptr ? wvHalf->data : nullptr))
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
    const DeviceHalfBuffer* wUpHalf,
    const DeviceHalfBuffer* wDownHalf,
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
            rowCount, ffDimension, modelDimension, false, false, 1.0f, 0.0f, error,
            wUpHalf != nullptr ? wUpHalf->data : nullptr))
    {
        return false;
    }
    const int hiddenCount = rowCount * ffDimension;
    const int hiddenBlocks = (hiddenCount + THREAD_COUNT - 1) / THREAD_COUNT;
    AddBiasGeluInPlaceKernel<<<hiddenBlocks, THREAD_COUNT>>>(
        hidden.data, bUp.data, hiddenCount, ffDimension);
    if (!RunRowMajorGemm(handle, hidden.data, wDown.data, output.data,
            rowCount, modelDimension, ffDimension, false, false, 1.0f, 0.0f, error,
            wDownHalf != nullptr ? wDownHalf->data : nullptr))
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
    const DeviceHalfBuffer* wUpHalf,
    const DeviceHalfBuffer* wDownHalf,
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
    float paramGradBeta,
    std::string& error)
{
    cublasHandle_t handle = nullptr;
    if (!ReusableCublasHandle::Instance().Get(handle, error) ||
        !RunRowMajorGemm(handle, input.data, wUp.data, preActivation.data,
            rowCount, ffDimension, modelDimension, false, false, 1.0f, 0.0f, error,
            wUpHalf != nullptr ? wUpHalf->data : nullptr))
    {
        return false;
    }
    const int hiddenCount = rowCount * ffDimension;
    const int hiddenBlocks = (hiddenCount + THREAD_COUNT - 1) / THREAD_COUNT;
    AddBiasInPlaceKernel<<<hiddenBlocks, THREAD_COUNT>>>(
        preActivation.data, bUp.data, hiddenCount, ffDimension);
    if (!RunRowMajorGemm(handle, input.data, wUp.data, hidden.data,
            rowCount, ffDimension, modelDimension, false, false, 1.0f, 0.0f, error,
            wUpHalf != nullptr ? wUpHalf->data : nullptr))
    {
        return false;
    }
    AddBiasGeluInPlaceKernel<<<hiddenBlocks, THREAD_COUNT>>>(
        hidden.data, bUp.data, hiddenCount, ffDimension);
    if (!RunRowMajorGemm(handle, hidden.data, upstream.data, wDownGradient.data,
            ffDimension, modelDimension, rowCount, true, false, 1.0f, paramGradBeta, error) ||
        !RunRowMajorGemm(handle, upstream.data, wDown.data, hidden.data,
            rowCount, ffDimension, modelDimension, false, true, 1.0f, 0.0f, error,
            wDownHalf != nullptr ? wDownHalf->data : nullptr))
    {
        return false;
    }
    GeluBackwardInPlaceKernel<<<hiddenBlocks, THREAD_COUNT>>>(
        hidden.data, preActivation.data, hiddenCount);
    if (!RunRowMajorGemm(handle, input.data, hidden.data, wUpGradient.data,
            modelDimension, ffDimension, rowCount, true, false, 1.0f, paramGradBeta, error) ||
        !RunRowMajorGemm(handle, hidden.data, wUp.data, inputGradient.data,
            rowCount, modelDimension, ffDimension, false, true, 1.0f, 0.0f, error,
            wUpHalf != nullptr ? wUpHalf->data : nullptr))
    {
        return false;
    }
    const int upBiasBlocks = (ffDimension + THREAD_COUNT - 1) / THREAD_COUNT;
    const int downBiasBlocks = (modelDimension + THREAD_COUNT - 1) / THREAD_COUNT;
    SumRowsKernel<<<upBiasBlocks, THREAD_COUNT>>>(
        hidden.data, bUpGradient.data, rowCount, ffDimension, paramGradBeta);
    SumRowsKernel<<<downBiasBlocks, THREAD_COUNT>>>(
        upstream.data, bDownGradient.data, rowCount, modelDimension, paramGradBeta);
    return true;
}

bool RunTiedOutputForwardCublas(
    cublasHandle_t handle,
    const DeviceFloatBuffer& hidden,
    const DeviceFloatBuffer& embedding,
    const DeviceHalfBuffer* embeddingHalf,
    DeviceFloatBuffer& logits,
    int rowCount,
    int vocabSize,
    int modelDimension,
    std::string& error)
{
    return RunRowMajorGemm(
        handle,
        hidden.data,
        embedding.data,
        logits.data,
        rowCount,
        vocabSize,
        modelDimension,
        false,
        true,
        1.0f,
        0.0f,
        error,
        embeddingHalf != nullptr ? embeddingHalf->data : nullptr);
}

bool RunTiedOutputBackwardCublas(
    cublasHandle_t handle,
    const DeviceFloatBuffer& hidden,
    const DeviceFloatBuffer& embedding,
    const DeviceHalfBuffer* embeddingHalf,
    const DeviceFloatBuffer& logitsGradient,
    DeviceFloatBuffer& hiddenGradient,
    DeviceFloatBuffer& embeddingGradient,
    int rowCount,
    int vocabSize,
    int modelDimension,
    float paramGradBeta,
    std::string& error)
{
    return RunRowMajorGemm(
               handle, logitsGradient.data, embedding.data, hiddenGradient.data,
               rowCount, modelDimension, vocabSize, false, false, 1.0f, 0.0f, error,
               embeddingHalf != nullptr ? embeddingHalf->data : nullptr) &&
        RunRowMajorGemmFp32(handle, logitsGradient.data, hidden.data, embeddingGradient.data,
               vocabSize, modelDimension, rowCount, true, false, 1.0f, paramGradBeta, error);
}

} // namespace

namespace
{

thread_local CudaResidentTransformerProfileSnapshot g_lastResidentProfileSnapshot;
thread_local CudaResidentAttentionImplementation g_residentAttentionImplementation =
    CudaResidentAttentionImplementation::LegacyFlash;

} // namespace

bool GetLastCudaResidentTransformerProfileSnapshot(
    CudaResidentTransformerProfileSnapshot& snapshot)
{
    snapshot = g_lastResidentProfileSnapshot;
    return snapshot.available;
}

void SetCudaResidentAttentionImplementation(
    CudaResidentAttentionImplementation implementation)
{
    g_residentAttentionImplementation = implementation;
}

CudaResidentAttentionImplementation GetCudaResidentAttentionImplementation()
{
    return g_residentAttentionImplementation;
}

__global__ void AdamWUpdateKernel(
    float* parameter,
    const float* gradient,
    float* firstMoment,
    float* secondMoment,
    size_t count,
    float gradScale,
    float learningRate,
    float beta1Correction,
    float beta2Correction,
    float beta1,
    float beta2,
    float epsilon,
    float weightDecay)
{
    const size_t index =
        static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count)
    {
        return;
    }

    const float g = gradient[index] * gradScale;
    const float m = beta1 * firstMoment[index] + (1.0f - beta1) * g;
    const float v = beta2 * secondMoment[index] + (1.0f - beta2) * g * g;
    firstMoment[index] = m;
    secondMoment[index] = v;

    const float correctedM = m / beta1Correction;
    const float correctedV = v / beta2Correction;
    const float update =
        correctedM / (sqrtf(correctedV) + epsilon) + weightDecay * parameter[index];
    parameter[index] -= learningRate * update;
}

constexpr int ADAM_8BIT_BLOCK_SIZE = 2048;
constexpr int ADAM_8BIT_THREADS = 256;
constexpr float kLossScale = 4096.0f;

__global__ void Adam8BitUpdateKernel(
    float* parameter,
    const float* gradient,
    int8_t* firstMomentQuantized,
    int8_t* secondMomentQuantized,
    float* firstMomentScale,
    float* secondMomentScale,
    size_t count,
    float gradScale,
    float learningRate,
    float beta1Correction,
    float beta2Correction,
    float beta1,
    float beta2,
    float epsilon,
    float weightDecay)
{
    __shared__ float sharedFirstMoment[ADAM_8BIT_BLOCK_SIZE];
    __shared__ float sharedSecondMoment[ADAM_8BIT_BLOCK_SIZE];
    __shared__ float reductionFirst[ADAM_8BIT_THREADS];
    __shared__ float reductionSecond[ADAM_8BIT_THREADS];

    const size_t blockStart =
        static_cast<size_t>(blockIdx.x) * ADAM_8BIT_BLOCK_SIZE;
    const int localCount = static_cast<int>(min(
        static_cast<size_t>(ADAM_8BIT_BLOCK_SIZE),
        count - blockStart));
    const float oldFirstScale = firstMomentScale[blockIdx.x];
    const float oldSecondScale = secondMomentScale[blockIdx.x];

    float localFirstMaximum = 0.0f;
    float localSecondMaximum = 0.0f;
    for (int localIndex = threadIdx.x;
         localIndex < localCount;
         localIndex += blockDim.x)
    {
        const size_t index = blockStart + static_cast<size_t>(localIndex);
        const float previousFirst =
            oldFirstScale * static_cast<float>(firstMomentQuantized[index]);
        const float prevSqrt =
            oldSecondScale * static_cast<float>(max(0, static_cast<int>(secondMomentQuantized[index])));
        const float previousSecond = prevSqrt * prevSqrt;
        const float g = gradient[index] * gradScale;
        const float updatedFirst =
            beta1 * previousFirst + (1.0f - beta1) * g;
        const float updatedSecond =
            beta2 * previousSecond + (1.0f - beta2) * g * g;
        const float secondMagnitude = sqrtf(fmaxf(updatedSecond, 0.0f));
        sharedFirstMoment[localIndex] = updatedFirst;
        sharedSecondMoment[localIndex] = secondMagnitude;
        localFirstMaximum = fmaxf(localFirstMaximum, fabsf(updatedFirst));
        localSecondMaximum = fmaxf(localSecondMaximum, secondMagnitude);
    }

    reductionFirst[threadIdx.x] = localFirstMaximum;
    reductionSecond[threadIdx.x] = localSecondMaximum;
    __syncthreads();

    for (int offset = blockDim.x / 2; offset > 0; offset /= 2)
    {
        if (threadIdx.x < offset)
        {
            reductionFirst[threadIdx.x] =
                fmaxf(reductionFirst[threadIdx.x], reductionFirst[threadIdx.x + offset]);
            reductionSecond[threadIdx.x] =
                fmaxf(reductionSecond[threadIdx.x], reductionSecond[threadIdx.x + offset]);
        }
        __syncthreads();
    }

    const float newFirstScale =
        reductionFirst[0] > 0.0f ? reductionFirst[0] / 127.0f : 0.0f;
    const float newSecondScale =
        reductionSecond[0] > 0.0f ? reductionSecond[0] / 127.0f : 0.0f;
    if (threadIdx.x == 0)
    {
        firstMomentScale[blockIdx.x] = newFirstScale;
        secondMomentScale[blockIdx.x] = newSecondScale;
    }
    __syncthreads();

    for (int localIndex = threadIdx.x;
         localIndex < localCount;
         localIndex += blockDim.x)
    {
        const size_t index = blockStart + static_cast<size_t>(localIndex);
        const float updatedFirst = sharedFirstMoment[localIndex];
        const float secondMagnitude = sharedSecondMoment[localIndex];
        const float correctedFirst = updatedFirst / beta1Correction;
        const float correctedSecond = (secondMagnitude * secondMagnitude) / beta2Correction;
        const float update = correctedFirst /
                (sqrtf(correctedSecond) + epsilon) +
            weightDecay * parameter[index];
        parameter[index] -= learningRate * update;

        int firstQuantized = 0;
        int secondQuantized = 0;
        if (newFirstScale > 0.0f)
        {
            firstQuantized = static_cast<int>(nearbyintf(updatedFirst / newFirstScale));
            firstQuantized = max(-127, min(127, firstQuantized));
        }
        if (newSecondScale > 0.0f)
        {
            secondQuantized = static_cast<int>(nearbyintf(secondMagnitude / newSecondScale));
            secondQuantized = max(0, min(127, secondQuantized));
        }
        firstMomentQuantized[index] = static_cast<int8_t>(firstQuantized);
        secondMomentQuantized[index] = static_cast<int8_t>(secondQuantized);
    }
}

class CudaResidentTransformer::Impl
{
private:
    struct ParameterState
    {
        DeviceFloatBuffer values;
        DeviceFloatBuffer gradients;
        DeviceHalfBuffer valuesHalf;
        DeviceFloatBuffer firstMoment;
        DeviceFloatBuffer secondMoment;
        DeviceInt8Buffer firstMomentQuantized;
        DeviceInt8Buffer secondMomentQuantized;
        DeviceFloatBuffer firstMomentScale;
        DeviceFloatBuffer secondMomentScale;
        size_t optimizerBlockCount = 0;
    };

    struct LayerState
    {
        ParameterState attentionNormGain;
        ParameterState wq;
        ParameterState wk;
        ParameterState wv;
        ParameterState wo;
        ParameterState ffnNormGain;
        ParameterState wUp;
        ParameterState bUp;
        ParameterState wDown;
        ParameterState bDown;
    };

public:
    // tokenCount = sequenceLength + 1 (input + label), so max sequence length
    // supported is DEFAULT_MAX_TOKEN_COUNT - 1 = 5120.
    static constexpr int DEFAULT_MAX_TOKEN_COUNT = 5121;

public:
    bool Initialize(
        const CudaDenseTransformerModel& sourceModel,
        int requestedDeviceIndex,
        std::string& error)
    {
        if (!SelectResidentDevice(requestedDeviceIndex, error) ||
            !ValidateModel(sourceModel, error))
        {
            return false;
        }

        model = sourceModel;
        deviceIndex = requestedDeviceIndex;
        maxTokenCount = DEFAULT_MAX_TOKEN_COUNT;
        stepIndex = 0;
        layers.clear();
        layers.reserve(static_cast<size_t>(model.layerCount));

        for (int layerIndex = 0; layerIndex < model.layerCount; ++layerIndex)
        {
            const CudaDenseTransformerLayer& sourceLayer =
                model.layers[static_cast<size_t>(layerIndex)];
            std::unique_ptr<LayerState> layer(new LayerState());
            if (!InitializeParameter(
                    layer->attentionNormGain,
                    sourceLayer.attentionNormGain,
                    error) ||
                !InitializeParameter(layer->wq, sourceLayer.wq, error) ||
                !InitializeParameter(layer->wk, sourceLayer.wk, error) ||
                !InitializeParameter(layer->wv, sourceLayer.wv, error) ||
                !InitializeParameter(layer->wo, sourceLayer.wo, error) ||
                !InitializeParameter(layer->ffnNormGain, sourceLayer.ffnNormGain, error) ||
                !InitializeParameter(layer->wUp, sourceLayer.wUp, error) ||
                !InitializeParameter(layer->bUp, sourceLayer.bUp, error) ||
                !InitializeParameter(layer->wDown, sourceLayer.wDown, error) ||
                !InitializeParameter(layer->bDown, sourceLayer.bDown, error))
            {
                return false;
            }
            layers.push_back(std::move(layer));
        }

        return InitializeParameter(embedding, model.tokenEmbedding, error) &&
            InitializeParameter(finalNormGain, model.finalNormGain, error) &&
            profileRecorder.Initialize(model.layerCount, error) &&
            AllocateWorkspaces(error);
    }

    CudaResidentTransformerStepResult Step(
        const std::vector<int>& tokens,
        int requestedDeviceIndex)
    {
        return Step(tokens, 1, requestedDeviceIndex);
    }

    CudaResidentTransformerStepResult Step(
        const std::vector<int>& tokens,
        int batchSize,
        int requestedDeviceIndex)
    {
        class ScopedAttentionImplementationOverride
        {
        public:
            ScopedAttentionImplementationOverride(
                CudaResidentAttentionImplementation nextImplementation,
                bool enabled) noexcept
                : active(enabled)
            {
                if (active)
                {
                    previousImplementation =
                        GetCudaResidentAttentionImplementation();
                    SetCudaResidentAttentionImplementation(nextImplementation);
                }
            }

            ~ScopedAttentionImplementationOverride()
            {
                if (active)
                {
                    SetCudaResidentAttentionImplementation(previousImplementation);
                }
            }

        private:
            bool active = false;
            CudaResidentAttentionImplementation previousImplementation =
                CudaResidentAttentionImplementation::LegacyFlash;
        };

        CudaResidentTransformerStepResult result;
        const std::chrono::steady_clock::time_point started =
            std::chrono::steady_clock::now();
        if (!initialized)
        {
            result.error = "resident transformer is not initialized";
            return result;
        }
        if (requestedDeviceIndex != deviceIndex)
        {
            result.error = "resident transformer Step device must match Initialize device";
            return result;
        }
        if (!SelectResidentDevice(requestedDeviceIndex, result.error))
        {
            return result;
        }

        result.deviceIndex = deviceIndex;
        result.deviceName = deviceName;
        if (batchSize <= 0)
        {
            result.error = "resident batch size must be positive";
            return result;
        }
        if (!ValidateProbeConfiguration(batchSize, result.error))
        {
            return result;
        }
        if (tokens.empty() ||
            tokens.size() % static_cast<size_t>(batchSize) != 0)
        {
            result.error =
                "resident batched token buffer size must be divisible by batch size";
            return result;
        }
        const int tokenCount =
            static_cast<int>(tokens.size() / static_cast<size_t>(batchSize));
        const int activeTokenCount = tokenCount - 1;
        if (tokenCount < 2 || tokenCount > maxTokenCount)
        {
            result.error = "resident token count is outside initialized capacity";
            return result;
        }
        for (int token : tokens)
        {
            if (token < 0 || token >= model.vocabSize)
            {
                result.error = "resident token is outside vocabulary";
                return result;
            }
        }

        g_lastResidentProfileSnapshot = {};

        ScopedAttentionImplementationOverride attentionOverride(
            CudaResidentAttentionImplementation::TensorCoreWmma64,
            UseWmma64());

        if (!profileRecorder.BeginParameterZero(result.error) ||
            !ZeroGradients(result.error) ||
            !profileRecorder.EndParameterZero(result.error))
        {
            return result;
        }

        const bool useFlattenedBatch =
            UseTrueBatch2() &&
            batchSize <= ResidentBatchCapacity();
        const int effectiveBatchCount = useFlattenedBatch ? batchSize : 1;
        float accumulatedLoss = 0.0f;
        if (useFlattenedBatch)
        {
            if (!UploadTokens(tokens, result.error) ||
                !RunForward(
                    tokenCount,
                    activeTokenCount,
                    effectiveBatchCount,
                    result.error) ||
                !RunBackward(
                    tokenCount,
                    activeTokenCount,
                    effectiveBatchCount,
                    1.0f,
                    0.0f,
                    result.error))
            {
                return result;
            }

            std::vector<float> microbatchLoss;
            if (!meanLoss.Download(microbatchLoss, result.error))
            {
                return result;
            }
            accumulatedLoss = microbatchLoss[0];
        }
        else
        {
            for (int batchIndex = 0; batchIndex < batchSize; ++batchIndex)
            {
                const int* batchTokens =
                    tokens.data() + static_cast<size_t>(batchIndex) * tokenCount;
                if (!UploadTokens(batchTokens, tokenCount, result.error) ||
                    !RunForward(tokenCount, activeTokenCount, 1, result.error) ||
                    !RunBackward(
                        tokenCount,
                        activeTokenCount,
                        1,
                        1.0f / static_cast<float>(batchSize),
                        batchIndex > 0 ? 1.0f : 0.0f,
                        result.error))
                {
                    return result;
                }

                std::vector<float> microbatchLoss;
                if (!meanLoss.Download(microbatchLoss, result.error))
                {
                    return result;
                }
                accumulatedLoss += microbatchLoss[0];
            }
        }

        ++stepIndex;
        if (!RunOptimizer(result.error) ||
            !profileRecorder.BeginLossDownload(result.error))
        {
            return result;
        }
        std::vector<float> ignoredLossDownload;
        if (!meanLoss.Download(ignoredLossDownload, result.error))
        {
            return result;
        }
        if (!profileRecorder.EndLossDownload(result.error) ||
            !profileRecorder.Finalize(g_lastResidentProfileSnapshot, result.error))
        {
            return result;
        }
        const std::chrono::steady_clock::time_point ended =
            std::chrono::steady_clock::now();
        const std::chrono::duration<float, std::milli> elapsed = ended - started;
        result.elapsedMilliseconds = elapsed.count();
        result.loss = useFlattenedBatch
            ? accumulatedLoss
            : accumulatedLoss / static_cast<float>(batchSize);
        result.success = true;
        return result;
    }

    CudaDenseTransformerModel GetParameters(std::string& error) const
    {
        CudaDenseTransformerModel output = model;
        if (!SelectResidentDevice(deviceIndex, error) ||
            !embedding.values.Download(output.tokenEmbedding, error) ||
            !finalNormGain.values.Download(output.finalNormGain, error))
        {
            return {};
        }
        for (int layerIndex = 0; layerIndex < model.layerCount; ++layerIndex)
        {
            CudaDenseTransformerLayer& outputLayer =
                output.layers[static_cast<size_t>(layerIndex)];
            const LayerState& layer = *layers[static_cast<size_t>(layerIndex)];
            if (!layer.attentionNormGain.values.Download(
                    outputLayer.attentionNormGain,
                    error) ||
                !layer.wq.values.Download(outputLayer.wq, error) ||
                !layer.wk.values.Download(outputLayer.wk, error) ||
                !layer.wv.values.Download(outputLayer.wv, error) ||
                !layer.wo.values.Download(outputLayer.wo, error) ||
                !layer.ffnNormGain.values.Download(outputLayer.ffnNormGain, error) ||
                !layer.wUp.values.Download(outputLayer.wUp, error) ||
                !layer.bUp.values.Download(outputLayer.bUp, error) ||
                !layer.wDown.values.Download(outputLayer.wDown, error) ||
                !layer.bDown.values.Download(outputLayer.bDown, error))
            {
                return {};
            }
        }
        return output;
    }

    bool SetParameters(
        const CudaDenseTransformerModel& sourceModel,
        std::string& error)
    {
        if (!initialized)
        {
            error = "resident transformer is not initialized";
            return false;
        }
        if (!ValidateSameShape(sourceModel, error) ||
            !SelectResidentDevice(deviceIndex, error) ||
            !embedding.values.Upload(sourceModel.tokenEmbedding, error) ||
            !finalNormGain.values.Upload(sourceModel.finalNormGain, error))
        {
            return false;
        }
        model = sourceModel;
        for (int layerIndex = 0; layerIndex < model.layerCount; ++layerIndex)
        {
            const CudaDenseTransformerLayer& sourceLayer =
                sourceModel.layers[static_cast<size_t>(layerIndex)];
            LayerState& layer = *layers[static_cast<size_t>(layerIndex)];
            if (!layer.attentionNormGain.values.Upload(
                    sourceLayer.attentionNormGain,
                    error) ||
                !layer.wq.values.Upload(sourceLayer.wq, error) ||
                !layer.wk.values.Upload(sourceLayer.wk, error) ||
                !layer.wv.values.Upload(sourceLayer.wv, error) ||
                !layer.wo.values.Upload(sourceLayer.wo, error) ||
                !layer.ffnNormGain.values.Upload(sourceLayer.ffnNormGain, error) ||
                !layer.wUp.values.Upload(sourceLayer.wUp, error) ||
                !layer.bUp.values.Upload(sourceLayer.bUp, error) ||
                !layer.wDown.values.Upload(sourceLayer.wDown, error) ||
                !layer.bDown.values.Upload(sourceLayer.bDown, error))
            {
                return false;
            }
        }
        if (UsePersistentFp16Shadows() &&
            !RefreshAllHalfShadows(error))
        {
            return false;
        }
        return true;
    }

    CudaTransformerBackwardResult GetGradients(std::string& error) const
    {
        CudaTransformerBackwardResult result;
        if (!initialized)
        {
            result.error = "resident transformer is not initialized";
            error = result.error;
            return result;
        }
        if (!SelectResidentDevice(deviceIndex, result.error))
        {
            error = result.error;
            return result;
        }
        result.deviceIndex = deviceIndex;
        result.deviceName = deviceName;
        if (!DownloadResidentGradient(embedding.gradients, "grad.embedding", result) ||
            !DownloadResidentGradient(
                finalNormGain.gradients,
                "grad.final_norm_gain",
                result))
        {
            error = result.error;
            return result;
        }
        for (int layerIndex = 0; layerIndex < model.layerCount; ++layerIndex)
        {
            const std::string prefix = "grad.layer" + std::to_string(layerIndex) + ".";
            const LayerState& layer = *layers[static_cast<size_t>(layerIndex)];
            if (!DownloadResidentGradient(
                    layer.attentionNormGain.gradients,
                    prefix + "attention_norm_gain",
                    result) ||
                !DownloadResidentGradient(layer.wq.gradients, prefix + "wq", result) ||
                !DownloadResidentGradient(layer.wk.gradients, prefix + "wk", result) ||
                !DownloadResidentGradient(layer.wv.gradients, prefix + "wv", result) ||
                !DownloadResidentGradient(layer.wo.gradients, prefix + "wo", result) ||
                !DownloadResidentGradient(
                    layer.ffnNormGain.gradients,
                    prefix + "ffn_norm_gain",
                    result) ||
                !DownloadResidentGradient(layer.wUp.gradients, prefix + "w_up", result) ||
                !DownloadResidentGradient(layer.bUp.gradients, prefix + "b_up", result) ||
                !DownloadResidentGradient(layer.wDown.gradients, prefix + "w_down", result) ||
                !DownloadResidentGradient(layer.bDown.gradients, prefix + "b_down", result))
            {
                error = result.error;
                return result;
            }
        }
        result.success = true;
        return result;
    }

    void SetOptimizerConfig(
        const CudaResidentTransformerOptimizerConfig& newConfig) noexcept
    {
        optimizerConfig = newConfig;
    }

    void SetProbeConfig(
        const CudaResidentTransformerProbeConfig& newConfig) noexcept
    {
        probeConfig = newConfig;
    }

    // ── B1: AccumulateGradients ───────────────────────────────────────────────
    // Zeros gradients on the first call in an accumulation cycle (accumulationCount == 0),
    // then runs forward+backward for one microbatch without applying the optimizer.
    CudaResidentTransformerAccumulateResult AccumulateGradientsInternal(
        const std::vector<int>& tokens,
        int batchSize,
        int requestedDeviceIndex)
    {
        class ScopedAttentionImplementationOverride
        {
        public:
            ScopedAttentionImplementationOverride(
                CudaResidentAttentionImplementation nextImplementation,
                bool enabled) noexcept
                : active(enabled)
            {
                if (active)
                {
                    previousImplementation =
                        GetCudaResidentAttentionImplementation();
                    SetCudaResidentAttentionImplementation(nextImplementation);
                }
            }

            ~ScopedAttentionImplementationOverride()
            {
                if (active)
                {
                    SetCudaResidentAttentionImplementation(previousImplementation);
                }
            }

        private:
            bool active = false;
            CudaResidentAttentionImplementation previousImplementation =
                CudaResidentAttentionImplementation::LegacyFlash;
        };

        ScopedAttentionImplementationOverride attentionOverride(
            CudaResidentAttentionImplementation::TensorCoreWmma64, UseWmma64());

        CudaResidentTransformerAccumulateResult result;
        const std::chrono::steady_clock::time_point started =
            std::chrono::steady_clock::now();
        if (!initialized)
        {
            result.error = "resident transformer is not initialized";
            return result;
        }
        if (requestedDeviceIndex != deviceIndex)
        {
            result.error = "AccumulateGradients device must match Initialize device";
            return result;
        }
        if (!SelectResidentDevice(requestedDeviceIndex, result.error))
        {
            return result;
        }
        if (batchSize <= 0)
        {
            result.error = "batch size must be positive";
            return result;
        }
        if (tokens.empty() ||
            tokens.size() % static_cast<size_t>(batchSize) != 0)
        {
            result.error = "token buffer size must be divisible by batch size";
            return result;
        }
        const int tokenCount =
            static_cast<int>(tokens.size() / static_cast<size_t>(batchSize));
        const int activeTokenCount = tokenCount - 1;
        if (tokenCount < 2 || tokenCount > maxTokenCount)
        {
            result.error = "token count is outside initialized capacity";
            return result;
        }
        for (int token : tokens)
        {
            if (token < 0 || token >= model.vocabSize)
            {
                result.error = "token is outside vocabulary";
                return result;
            }
        }

        if (accumulationCount == 0)
        {
            if (!ZeroGradients(result.error))
            {
                return result;
            }
        }

        const float gradScale = 1.0f / static_cast<float>(batchSize);
        float accumulatedLoss = 0.0f;

        // Use the flattened TrueBatch2 path when the probe is active and batch fits.
        const bool useFlattenedBatch =
            UseTrueBatch2() && batchSize <= ResidentBatchCapacity();

        const float paramGradBeta = accumulationCount > 0 ? 1.0f : 0.0f;

        if (useFlattenedBatch)
        {
            if (!UploadTokens(tokens, result.error) ||
                !RunForward(tokenCount, activeTokenCount, batchSize, result.error) ||
                !RunBackward(
                    tokenCount, activeTokenCount, batchSize, kLossScale, paramGradBeta, result.error))
            {
                return result;
            }
            std::vector<float> microbatchLoss;
            if (!meanLoss.Download(microbatchLoss, result.error))
            {
                return result;
            }
            accumulatedLoss = microbatchLoss[0];
        }
        else
        {
            for (int batchIndex = 0; batchIndex < batchSize; ++batchIndex)
            {
                const int* batchTokens =
                    tokens.data() + static_cast<size_t>(batchIndex) * tokenCount;
                if (!UploadTokens(batchTokens, tokenCount, result.error) ||
                    !RunForward(tokenCount, activeTokenCount, 1, result.error) ||
                    !RunBackward(
                        tokenCount, activeTokenCount, 1, gradScale * kLossScale,
                        (accumulationCount > 0 || batchIndex > 0) ? 1.0f : 0.0f,
                        result.error))
                {
                    return result;
                }
                std::vector<float> microbatchLoss;
                if (!meanLoss.Download(microbatchLoss, result.error))
                {
                    return result;
                }
                accumulatedLoss += microbatchLoss[0];
            }
        }

        ++accumulationCount;
        result.success = true;
        result.loss = useFlattenedBatch
            ? accumulatedLoss
            : accumulatedLoss / static_cast<float>(batchSize);
        result.elapsedMilliseconds = std::chrono::duration<float, std::milli>(
            std::chrono::steady_clock::now() - started).count();
        return result;
    }

    // ── B1: FinalizeStep ─────────────────────────────────────────────────────
    // Applies optimizer to accumulated gradients, increments stepIndex, resets
    // accumulation cycle. Must be called after one or more AccumulateGradients.
    CudaResidentTransformerStepResult FinalizeStepInternal(int requestedDeviceIndex)
    {
        CudaResidentTransformerStepResult result;
        const std::chrono::steady_clock::time_point started =
            std::chrono::steady_clock::now();
        if (!initialized)
        {
            result.error = "resident transformer is not initialized";
            return result;
        }
        if (requestedDeviceIndex != deviceIndex)
        {
            result.error = "FinalizeStep device must match Initialize device";
            return result;
        }
        if (!SelectResidentDevice(requestedDeviceIndex, result.error))
        {
            return result;
        }
        if (accumulationCount == 0)
        {
            result.error =
                "FinalizeStep called without prior AccumulateGradients";
            return result;
        }

        const float inverseAccumulation = accumulationCount > 0
            ? 1.0f / static_cast<float>(accumulationCount)
            : 1.0f;

        // Compute pre-clip average gradient L2 norm across accumulated microbatches.
        {
            double sumSq = 0.0;
            bool normOk = true;
            std::string normError;
            auto accumNorm = [&](const ParameterState& ps) {
                if (!normOk || ps.gradients.count == 0) return;
                std::vector<float> host;
                if (!ps.gradients.Download(host, normError))
                {
                    normOk = false;
                    return;
                }
                for (float g : host)
                    sumSq += static_cast<double>(g) * g;
            };
            accumNorm(embedding);
            accumNorm(finalNormGain);
            for (const std::unique_ptr<LayerState>& layer : layers)
            {
                accumNorm(layer->attentionNormGain);
                accumNorm(layer->wq);
                accumNorm(layer->wk);
                accumNorm(layer->wv);
                accumNorm(layer->wo);
                accumNorm(layer->ffnNormGain);
                accumNorm(layer->wUp);
                accumNorm(layer->bUp);
                accumNorm(layer->wDown);
                accumNorm(layer->bDown);
            }
            if (normOk)
            {
                const float preClipGradNorm = static_cast<float>(
                    std::sqrt(sumSq) * static_cast<double>(inverseAccumulation / kLossScale));
                result.gradientNorm = preClipGradNorm;
            }
        }

        // Gradient clipping: calculate scale based on preClipGradNorm.
        // clipScale = min(1.0, clipNorm / preClipGradNorm)
        float clipScale = 1.0f;
        if (optimizerConfig.gradientClipNorm > 0.0f &&
            result.gradientNorm > optimizerConfig.gradientClipNorm)
        {
            clipScale = optimizerConfig.gradientClipNorm / result.gradientNorm;
        }
        result.clipScale = clipScale;
        result.postClipGradientNorm = result.gradientNorm * clipScale;

        const float gradScale = inverseAccumulation * clipScale / kLossScale;

        ++stepIndex;
        if (!RunOptimizer(gradScale, result.error))
        {
            return result;
        }

        std::vector<float> lossDownload;
        if (!meanLoss.Download(lossDownload, result.error))
        {
            return result;
        }

        accumulationCount = 0;
        result.success = true;
        result.deviceIndex = deviceIndex;
        result.deviceName = deviceName;
        result.loss = lossDownload[0];
        result.elapsedMilliseconds = std::chrono::duration<float, std::milli>(
            std::chrono::steady_clock::now() - started).count();
        return result;
    }

    // ── B3: ForwardOnlyInternal ───────────────────────────────────────────────
    // Forward pass only; no backward, no optimizer. For eval/inference.
    CudaResidentTransformerStepResult ForwardOnlyInternal(
        const std::vector<int>& tokens,
        int batchSize,
        int requestedDeviceIndex)
    {
        CudaResidentTransformerStepResult result;
        const std::chrono::steady_clock::time_point started =
            std::chrono::steady_clock::now();
        if (!initialized)
        {
            result.error = "resident transformer is not initialized";
            return result;
        }
        if (requestedDeviceIndex != deviceIndex)
        {
            result.error = "StepForwardOnly device must match Initialize device";
            return result;
        }
        if (!SelectResidentDevice(requestedDeviceIndex, result.error))
        {
            return result;
        }
        if (batchSize <= 0)
        {
            result.error = "batch size must be positive";
            return result;
        }
        if (tokens.empty() ||
            tokens.size() % static_cast<size_t>(batchSize) != 0)
        {
            result.error = "token buffer size must be divisible by batch size";
            return result;
        }
        const int tokenCount =
            static_cast<int>(tokens.size() / static_cast<size_t>(batchSize));
        const int activeTokenCount = tokenCount - 1;
        if (tokenCount < 2 || tokenCount > maxTokenCount)
        {
            result.error = "token count is outside initialized capacity";
            return result;
        }

        float accumulatedLoss = 0.0f;
        for (int batchIndex = 0; batchIndex < batchSize; ++batchIndex)
        {
            const int* batchTokens =
                tokens.data() + static_cast<size_t>(batchIndex) * tokenCount;
            if (!UploadTokens(batchTokens, tokenCount, result.error) ||
                !RunForward(tokenCount, activeTokenCount, 1, result.error))
            {
                return result;
            }
            std::vector<float> microbatchLoss;
            if (!meanLoss.Download(microbatchLoss, result.error))
            {
                return result;
            }
            accumulatedLoss += microbatchLoss[0];
        }

        result.success = true;
        result.deviceIndex = deviceIndex;
        result.deviceName = deviceName;
        result.loss = accumulatedLoss / static_cast<float>(batchSize);
        result.elapsedMilliseconds = std::chrono::duration<float, std::milli>(
            std::chrono::steady_clock::now() - started).count();
        return result;
    }

    // ── B2: GetStepCount ─────────────────────────────────────────────────────
    uint64_t GetStepCountInternal() const noexcept
    {
        return static_cast<uint64_t>(stepIndex);
    }

    // ── B2: SaveCheckpoint ───────────────────────────────────────────────────
    // Format v2: 4B magic + 4B version(2) + 24B config + 4B optimizerType +
    //            4B blockSize + param float[] + moments + 8B stepCount + 8B cursor.
    //
    // Moments layout:
    //   AdamW (type=0):        firstMoment float[] + secondMoment float[]
    //   Adam8Bit (type=1):     firstMomentQuantized int8[] + secondMomentQuantized int8[]
    //                        + firstMomentScale float[] + secondMomentScale float[]
    //
    // Version 1 (legacy) wrote only FP32 moments with no optimizer type field.
    bool SaveCheckpointInternal(
        const std::string& path,
        std::string& error) const
    {
        if (!initialized)
        {
            error = "resident transformer is not initialized";
            return false;
        }
        if (!SelectResidentDevice(deviceIndex, error))
        {
            return false;
        }

        const bool isAdam8Bit = optimizerConfig.implementation ==
            CudaResidentOptimizerImplementation::Adam8BitBlockwise;

        std::vector<const ParameterState*> params;
        params.reserve(2 + static_cast<size_t>(model.layerCount) * 10);
        params.push_back(&embedding);
        params.push_back(&finalNormGain);
        for (const std::unique_ptr<LayerState>& layer : layers)
        {
            params.push_back(&layer->attentionNormGain);
            params.push_back(&layer->wq);
            params.push_back(&layer->wk);
            params.push_back(&layer->wv);
            params.push_back(&layer->wo);
            params.push_back(&layer->ffnNormGain);
            params.push_back(&layer->wUp);
            params.push_back(&layer->bUp);
            params.push_back(&layer->wDown);
            params.push_back(&layer->bDown);
        }

        FILE* fp = nullptr;
#if defined(_WIN32)
        if (fopen_s(&fp, path.c_str(), "wb") != 0 || fp == nullptr)
#else
        fp = std::fopen(path.c_str(), "wb");
        if (fp == nullptr)
#endif
        {
            error = "SaveCheckpoint: cannot open " + path + " for writing";
            return false;
        }

        const auto writeU32 = [&](uint32_t v) -> bool
        {
            return std::fwrite(&v, sizeof(v), 1, fp) == 1;
        };
        const auto writeI32 = [&](int32_t v) -> bool
        {
            return std::fwrite(&v, sizeof(v), 1, fp) == 1;
        };
        const auto writeF32 = [&](float v) -> bool
        {
            return std::fwrite(&v, sizeof(v), 1, fp) == 1;
        };
        const auto writeU64 = [&](uint64_t v) -> bool
        {
            return std::fwrite(&v, sizeof(v), 1, fp) == 1;
        };
        const auto writeI64 = [&](int64_t v) -> bool
        {
            return std::fwrite(&v, sizeof(v), 1, fp) == 1;
        };

        constexpr uint32_t MAGIC = 0x4D4E5452u;
        constexpr uint32_t VERSION = 2u;
        const uint32_t optimizerType = isAdam8Bit ? 1u : 0u;
        const uint32_t blockSize = isAdam8Bit
            ? static_cast<uint32_t>(ADAM_8BIT_BLOCK_SIZE) : 0u;
        if (!writeU32(MAGIC) || !writeU32(VERSION))
        {
            std::fclose(fp);
            error = "SaveCheckpoint: write failed (header)";
            return false;
        }
        if (!writeI32(model.vocabSize) ||
            !writeI32(model.modelDimension) ||
            !writeI32(model.layerCount) ||
            !writeI32(model.ffDimension) ||
            !writeI32(model.headCount) ||
            !writeF32(model.rmsNormEpsilon) ||
            !writeU32(optimizerType) ||
            !writeU32(blockSize))
        {
            std::fclose(fp);
            error = "SaveCheckpoint: write failed (config)";
            return false;
        }

        // Parameter values — same for both optimizer types.
        for (const ParameterState* ps : params)
        {
            std::vector<float> host;
            if (!ps->values.Download(host, error))
            {
                std::fclose(fp);
                return false;
            }
            if (!host.empty() &&
                std::fwrite(host.data(), sizeof(float), host.size(), fp) !=
                    host.size())
            {
                std::fclose(fp);
                error = "SaveCheckpoint: write failed (values)";
                return false;
            }
        }

        if (isAdam8Bit)
        {
            // int8 quantized first moments.
            for (const ParameterState* ps : params)
            {
                const size_t n = ps->firstMomentQuantized.count;
                std::vector<int8_t> host(n);
                if (n > 0)
                {
                    const cudaError_t st = cudaMemcpy(
                        host.data(),
                        ps->firstMomentQuantized.data,
                        n * sizeof(int8_t),
                        cudaMemcpyDeviceToHost);
                    if (st != cudaSuccess)
                    {
                        std::fclose(fp);
                        error = "SaveCheckpoint: cudaMemcpy firstMomentQuantized: " +
                            std::string(cudaGetErrorString(st));
                        return false;
                    }
                    if (std::fwrite(host.data(), sizeof(int8_t), n, fp) != n)
                    {
                        std::fclose(fp);
                        error = "SaveCheckpoint: write failed (firstMomentQuantized)";
                        return false;
                    }
                }
            }
            // int8 quantized second moments.
            for (const ParameterState* ps : params)
            {
                const size_t n = ps->secondMomentQuantized.count;
                std::vector<int8_t> host(n);
                if (n > 0)
                {
                    const cudaError_t st = cudaMemcpy(
                        host.data(),
                        ps->secondMomentQuantized.data,
                        n * sizeof(int8_t),
                        cudaMemcpyDeviceToHost);
                    if (st != cudaSuccess)
                    {
                        std::fclose(fp);
                        error = "SaveCheckpoint: cudaMemcpy secondMomentQuantized: " +
                            std::string(cudaGetErrorString(st));
                        return false;
                    }
                    if (std::fwrite(host.data(), sizeof(int8_t), n, fp) != n)
                    {
                        std::fclose(fp);
                        error = "SaveCheckpoint: write failed (secondMomentQuantized)";
                        return false;
                    }
                }
            }
            // FP32 first moment scales.
            for (const ParameterState* ps : params)
            {
                std::vector<float> host;
                if (!ps->firstMomentScale.Download(host, error))
                {
                    std::fclose(fp);
                    return false;
                }
                if (!host.empty() &&
                    std::fwrite(host.data(), sizeof(float), host.size(), fp) !=
                        host.size())
                {
                    std::fclose(fp);
                    error = "SaveCheckpoint: write failed (firstMomentScale)";
                    return false;
                }
            }
            // FP32 second moment scales.
            for (const ParameterState* ps : params)
            {
                std::vector<float> host;
                if (!ps->secondMomentScale.Download(host, error))
                {
                    std::fclose(fp);
                    return false;
                }
                if (!host.empty() &&
                    std::fwrite(host.data(), sizeof(float), host.size(), fp) !=
                        host.size())
                {
                    std::fclose(fp);
                    error = "SaveCheckpoint: write failed (secondMomentScale)";
                    return false;
                }
            }
        }
        else
        {
            // FP32 Adam: first moments then second moments.
            for (int pass = 0; pass < 2; ++pass)
            {
                for (const ParameterState* ps : params)
                {
                    const DeviceFloatBuffer& buf =
                        (pass == 0) ? ps->firstMoment : ps->secondMoment;
                    std::vector<float> host;
                    if (!buf.Download(host, error))
                    {
                        std::fclose(fp);
                        return false;
                    }
                    if (!host.empty() &&
                        std::fwrite(host.data(), sizeof(float), host.size(), fp) !=
                            host.size())
                    {
                        std::fclose(fp);
                        error = "SaveCheckpoint: write failed (moments)";
                        return false;
                    }
                }
            }
        }

        if (!writeU64(static_cast<uint64_t>(stepIndex)) || !writeI64(0))
        {
            std::fclose(fp);
            error = "SaveCheckpoint: write failed (footer)";
            return false;
        }
        std::fclose(fp);
        return true;
    }

    // ── B2: LoadCheckpoint ───────────────────────────────────────────────────
    // Accepts version 1 (FP32-only legacy) and version 2 (with optimizer type).
    // Fails closed on magic/version/config/optimizer-type mismatch.
    bool LoadCheckpointInternal(
        const std::string& path,
        std::string& error)
    {
        if (!initialized)
        {
            error = "resident transformer is not initialized";
            return false;
        }
        if (!SelectResidentDevice(deviceIndex, error))
        {
            return false;
        }

        FILE* fp = nullptr;
#if defined(_WIN32)
        if (fopen_s(&fp, path.c_str(), "rb") != 0 || fp == nullptr)
#else
        fp = std::fopen(path.c_str(), "rb");
        if (fp == nullptr)
#endif
        {
            error = "LoadCheckpoint: cannot open " + path;
            return false;
        }

        const auto readU32 = [&](uint32_t& v) -> bool
        {
            return std::fread(&v, sizeof(v), 1, fp) == 1;
        };
        const auto readI32 = [&](int32_t& v) -> bool
        {
            return std::fread(&v, sizeof(v), 1, fp) == 1;
        };
        const auto readF32 = [&](float& v) -> bool
        {
            return std::fread(&v, sizeof(v), 1, fp) == 1;
        };
        const auto readU64 = [&](uint64_t& v) -> bool
        {
            return std::fread(&v, sizeof(v), 1, fp) == 1;
        };
        const auto readI64 = [&](int64_t& v) -> bool
        {
            return std::fread(&v, sizeof(v), 1, fp) == 1;
        };

        uint32_t magic = 0, version = 0;
        if (!readU32(magic) || !readU32(version))
        {
            std::fclose(fp);
            error = "LoadCheckpoint: read failed (header)";
            return false;
        }
        if (magic != 0x4D4E5452u)
        {
            std::fclose(fp);
            error = "LoadCheckpoint: bad magic number";
            return false;
        }
        if (version != 1u && version != 2u)
        {
            std::fclose(fp);
            error = "LoadCheckpoint: unsupported version " + std::to_string(version);
            return false;
        }

        int32_t vocabSize = 0, modelDimension = 0, layerCount = 0,
                ffDimension = 0, headCount = 0;
        float rmsNormEpsilon = 0.0f;
        if (!readI32(vocabSize) || !readI32(modelDimension) ||
            !readI32(layerCount) || !readI32(ffDimension) ||
            !readI32(headCount) || !readF32(rmsNormEpsilon))
        {
            std::fclose(fp);
            error = "LoadCheckpoint: read failed (config)";
            return false;
        }
        if (vocabSize != model.vocabSize ||
            modelDimension != model.modelDimension ||
            layerCount != model.layerCount ||
            ffDimension != model.ffDimension ||
            headCount != model.headCount)
        {
            std::fclose(fp);
            error = "LoadCheckpoint: config mismatch";
            return false;
        }

        // Version 2 carries optimizer type; version 1 implies AdamW.
        bool fileIsAdam8Bit = false;
        if (version >= 2u)
        {
            uint32_t fileOptimizerType = 0, fileBlockSize = 0;
            if (!readU32(fileOptimizerType) || !readU32(fileBlockSize))
            {
                std::fclose(fp);
                error = "LoadCheckpoint: read failed (optimizer type)";
                return false;
            }
            fileIsAdam8Bit = (fileOptimizerType == 1u);

            const bool currentIsAdam8Bit = optimizerConfig.implementation ==
                CudaResidentOptimizerImplementation::Adam8BitBlockwise;
            if (fileIsAdam8Bit != currentIsAdam8Bit)
            {
                std::fclose(fp);
                error = "LoadCheckpoint: optimizer type mismatch (file=" +
                    std::string(fileIsAdam8Bit ? "Adam8Bit" : "AdamW") +
                    ", current=" +
                    std::string(currentIsAdam8Bit ? "Adam8Bit" : "AdamW") + ")";
                return false;
            }
        }

        std::vector<ParameterState*> params;
        params.reserve(2 + static_cast<size_t>(model.layerCount) * 10);
        params.push_back(&embedding);
        params.push_back(&finalNormGain);
        for (std::unique_ptr<LayerState>& layer : layers)
        {
            params.push_back(&layer->attentionNormGain);
            params.push_back(&layer->wq);
            params.push_back(&layer->wk);
            params.push_back(&layer->wv);
            params.push_back(&layer->wo);
            params.push_back(&layer->ffnNormGain);
            params.push_back(&layer->wUp);
            params.push_back(&layer->bUp);
            params.push_back(&layer->wDown);
            params.push_back(&layer->bDown);
        }

        // Parameter values — same for both optimizer types.
        for (ParameterState* ps : params)
        {
            std::vector<float> host(ps->values.count);
            if (!host.empty() &&
                std::fread(host.data(), sizeof(float), host.size(), fp) !=
                    host.size())
            {
                std::fclose(fp);
                error = "LoadCheckpoint: read failed (values)";
                return false;
            }
            if (!ps->values.Upload(host, error))
            {
                std::fclose(fp);
                return false;
            }
        }

        if (fileIsAdam8Bit)
        {
            // int8 quantized first moments.
            for (ParameterState* ps : params)
            {
                const size_t n = ps->firstMomentQuantized.count;
                std::vector<int8_t> host(n);
                if (n > 0)
                {
                    if (std::fread(host.data(), sizeof(int8_t), n, fp) != n)
                    {
                        std::fclose(fp);
                        error = "LoadCheckpoint: read failed (firstMomentQuantized)";
                        return false;
                    }
                    const cudaError_t st = cudaMemcpy(
                        ps->firstMomentQuantized.data,
                        host.data(),
                        n * sizeof(int8_t),
                        cudaMemcpyHostToDevice);
                    if (st != cudaSuccess)
                    {
                        std::fclose(fp);
                        error = "LoadCheckpoint: cudaMemcpy firstMomentQuantized: " +
                            std::string(cudaGetErrorString(st));
                        return false;
                    }
                }
            }
            // int8 quantized second moments.
            for (ParameterState* ps : params)
            {
                const size_t n = ps->secondMomentQuantized.count;
                std::vector<int8_t> host(n);
                if (n > 0)
                {
                    if (std::fread(host.data(), sizeof(int8_t), n, fp) != n)
                    {
                        std::fclose(fp);
                        error = "LoadCheckpoint: read failed (secondMomentQuantized)";
                        return false;
                    }
                    const cudaError_t st = cudaMemcpy(
                        ps->secondMomentQuantized.data,
                        host.data(),
                        n * sizeof(int8_t),
                        cudaMemcpyHostToDevice);
                    if (st != cudaSuccess)
                    {
                        std::fclose(fp);
                        error = "LoadCheckpoint: cudaMemcpy secondMomentQuantized: " +
                            std::string(cudaGetErrorString(st));
                        return false;
                    }
                }
            }
            // FP32 first moment scales.
            for (ParameterState* ps : params)
            {
                std::vector<float> host(ps->firstMomentScale.count);
                if (!host.empty() &&
                    std::fread(host.data(), sizeof(float), host.size(), fp) !=
                        host.size())
                {
                    std::fclose(fp);
                    error = "LoadCheckpoint: read failed (firstMomentScale)";
                    return false;
                }
                if (!ps->firstMomentScale.Upload(host, error))
                {
                    std::fclose(fp);
                    return false;
                }
            }
            // FP32 second moment scales.
            for (ParameterState* ps : params)
            {
                std::vector<float> host(ps->secondMomentScale.count);
                if (!host.empty() &&
                    std::fread(host.data(), sizeof(float), host.size(), fp) !=
                        host.size())
                {
                    std::fclose(fp);
                    error = "LoadCheckpoint: read failed (secondMomentScale)";
                    return false;
                }
                if (!ps->secondMomentScale.Upload(host, error))
                {
                    std::fclose(fp);
                    return false;
                }
            }
        }
        else
        {
            // FP32 Adam or legacy version 1.
            for (int pass = 0; pass < 2; ++pass)
            {
                for (ParameterState* ps : params)
                {
                    DeviceFloatBuffer& buf =
                        (pass == 0) ? ps->firstMoment : ps->secondMoment;
                    std::vector<float> host(buf.count);
                    if (!host.empty() &&
                        std::fread(host.data(), sizeof(float), host.size(), fp) !=
                            host.size())
                    {
                        std::fclose(fp);
                        error = "LoadCheckpoint: read failed (moments)";
                        return false;
                    }
                    if (!buf.Upload(host, error))
                    {
                        std::fclose(fp);
                        return false;
                    }
                }
            }
        }

        uint64_t savedStep = 0;
        int64_t cursorReserved = 0;
        if (!readU64(savedStep) || !readI64(cursorReserved))
        {
            std::fclose(fp);
            error = "LoadCheckpoint: read failed (footer)";
            return false;
        }
        std::fclose(fp);

        stepIndex = static_cast<int>(savedStep);
        accumulationCount = 0;
        if (UsePersistentFp16Shadows() && !RefreshAllHalfShadows(error))
        {
            return false;
        }
        return true;
    }

    bool UsePersistentFp16Shadows() const noexcept
    {
        return (probeConfig.flags &
                static_cast<unsigned int>(
                    CudaResidentProbeMode::PersistentFp16Shadows)) != 0;
    }

    bool UseTrueBatch2() const noexcept
    {
        return (probeConfig.flags &
                static_cast<unsigned int>(
                    CudaResidentProbeMode::TrueBatch2)) != 0;
    }

    bool UseWmma64() const noexcept
    {
        return (probeConfig.flags &
                static_cast<unsigned int>(
                    CudaResidentProbeMode::Wmma64)) != 0;
    }

    bool UseFp16QkvCache() const noexcept
    {
        return (probeConfig.flags &
                static_cast<unsigned int>(
                    CudaResidentProbeMode::Fp16QkvCache)) != 0;
    }

    bool ValidateProbeConfiguration(
        int batchSize,
        std::string& error) const noexcept
    {
        if (UseTrueBatch2() && batchSize != 2)
        {
            error =
                "true_batch2 probe requires batch size exactly 2; other batch sizes "
                "fall back to the serial microbatch path";
            return false;
        }

        return true;
    }

    int ResidentBatchCapacity() const noexcept
    {
        return UseTrueBatch2() ? 2 : 1;
    }

private:
    bool RefreshHalfShadow(ParameterState& parameter, std::string& error)
    {
        if (!UsePersistentFp16Shadows())
        {
            return true;
        }
        return ConvertFloatBufferToHalf(
            parameter.values,
            parameter.valuesHalf,
            parameter.values.count,
            error);
    }

    bool RefreshAllHalfShadows(std::string& error)
    {
        if (!RefreshHalfShadow(embedding, error) ||
            !RefreshHalfShadow(finalNormGain, error))
        {
            return false;
        }
        for (std::unique_ptr<LayerState>& layer : layers)
        {
            if (!RefreshHalfShadow(layer->attentionNormGain, error) ||
                !RefreshHalfShadow(layer->wq, error) ||
                !RefreshHalfShadow(layer->wk, error) ||
                !RefreshHalfShadow(layer->wv, error) ||
                !RefreshHalfShadow(layer->wo, error) ||
                !RefreshHalfShadow(layer->ffnNormGain, error) ||
                !RefreshHalfShadow(layer->wUp, error) ||
                !RefreshHalfShadow(layer->bUp, error) ||
                !RefreshHalfShadow(layer->wDown, error) ||
                !RefreshHalfShadow(layer->bDown, error))
            {
                return false;
            }
        }
        return true;
    }

    static bool DownloadResidentGradient(
        const DeviceFloatBuffer& buffer,
        const std::string& name,
        CudaTransformerBackwardResult& result)
    {
        if (!buffer.Download(result.gradients[name], result.error))
        {
            result.error = "resident gradient " + name + ": " + result.error;
            return false;
        }
        return true;
    }

    bool SelectResidentDevice(int requestedDeviceIndex, std::string& error) const
    {
        int count = 0;
        cudaError_t status = cudaGetDeviceCount(&count);
        if (status != cudaSuccess)
        {
            error = "cudaGetDeviceCount failed: " +
                std::string(cudaGetErrorString(status));
            return false;
        }
        if (requestedDeviceIndex < 0 || requestedDeviceIndex >= count)
        {
            error = "requested CUDA device index is unavailable";
            return false;
        }
        cudaDeviceProp properties{};
        status = cudaGetDeviceProperties(&properties, requestedDeviceIndex);
        if (status != cudaSuccess)
        {
            error = "cudaGetDeviceProperties failed: " +
                std::string(cudaGetErrorString(status));
            return false;
        }
        status = cudaSetDevice(requestedDeviceIndex);
        if (status != cudaSuccess)
        {
            error = "cudaSetDevice failed: " +
                std::string(cudaGetErrorString(status));
            return false;
        }
        if (deviceIndex == requestedDeviceIndex || deviceIndex < 0)
        {
            deviceName = properties.name;
        }
        g_activeResidentMixedPrecisionConfig =
            MakeResidentMixedPrecisionConfig(properties);
        return true;
    }

    bool ValidateModel(
        const CudaDenseTransformerModel& sourceModel,
        std::string& error) const
    {
        if (sourceModel.vocabSize <= 0 ||
            sourceModel.modelDimension <= 0 ||
            sourceModel.layerCount <= 0 ||
            sourceModel.ffDimension <= 0 ||
            sourceModel.headCount <= 0 ||
            sourceModel.modelDimension % sourceModel.headCount != 0 ||
            (sourceModel.modelDimension / sourceModel.headCount) % 2 != 0 ||
            sourceModel.layers.size() != static_cast<size_t>(sourceModel.layerCount) ||
            sourceModel.tokenEmbedding.size() !=
                static_cast<size_t>(sourceModel.vocabSize) *
                    sourceModel.modelDimension ||
            sourceModel.finalNormGain.size() !=
                static_cast<size_t>(sourceModel.modelDimension))
        {
            error = "invalid resident transformer model configuration";
            return false;
        }
        const size_t matrixCount =
            static_cast<size_t>(sourceModel.modelDimension) *
            sourceModel.modelDimension;
        for (int layerIndex = 0; layerIndex < sourceModel.layerCount; ++layerIndex)
        {
            const CudaDenseTransformerLayer& layer =
                sourceModel.layers[static_cast<size_t>(layerIndex)];
            if (layer.attentionNormGain.size() !=
                    static_cast<size_t>(sourceModel.modelDimension) ||
                layer.wq.size() != matrixCount ||
                layer.wk.size() != matrixCount ||
                layer.wv.size() != matrixCount ||
                layer.wo.size() != matrixCount ||
                layer.ffnNormGain.size() !=
                    static_cast<size_t>(sourceModel.modelDimension) ||
                layer.wUp.size() !=
                    static_cast<size_t>(sourceModel.modelDimension) *
                        sourceModel.ffDimension ||
                layer.bUp.size() != static_cast<size_t>(sourceModel.ffDimension) ||
                layer.wDown.size() !=
                    static_cast<size_t>(sourceModel.ffDimension) *
                        sourceModel.modelDimension ||
                layer.bDown.size() !=
                    static_cast<size_t>(sourceModel.modelDimension))
            {
                error = "invalid resident transformer layer shape at layer " +
                    std::to_string(layerIndex);
                return false;
            }
        }
        return true;
    }

    bool ValidateSameShape(
        const CudaDenseTransformerModel& sourceModel,
        std::string& error) const
    {
        if (!ValidateModel(sourceModel, error))
        {
            return false;
        }
        if (sourceModel.vocabSize != model.vocabSize ||
            sourceModel.modelDimension != model.modelDimension ||
            sourceModel.layerCount != model.layerCount ||
            sourceModel.ffDimension != model.ffDimension ||
            sourceModel.headCount != model.headCount)
        {
            error = "resident SetParameters cannot change model shape";
            return false;
        }
        return true;
    }

    bool InitializeParameter(
        ParameterState& parameter,
        const std::vector<float>& values,
        std::string& error)
    {
        parameter.optimizerBlockCount =
            (values.size() + ADAM_8BIT_BLOCK_SIZE - 1) / ADAM_8BIT_BLOCK_SIZE;
        if (!parameter.values.Allocate(values.size(), error) ||
            !parameter.gradients.Allocate(values.size(), error) ||
            !parameter.values.Upload(values, error) ||
            !parameter.gradients.Zero(error))
        {
            return false;
        }

        if (UsePersistentFp16Shadows())
        {
            if (!parameter.valuesHalf.Allocate(values.size(), error) ||
                !ConvertFloatBufferToHalf(
                    parameter.values,
                    parameter.valuesHalf,
                    values.size(),
                    error))
            {
                return false;
            }
        }

        if (optimizerConfig.implementation ==
            CudaResidentOptimizerImplementation::Adam8BitBlockwise)
        {
            return parameter.firstMomentQuantized.Allocate(values.size(), error) &&
                parameter.secondMomentQuantized.Allocate(values.size(), error) &&
                parameter.firstMomentScale.Allocate(
                    parameter.optimizerBlockCount,
                    error) &&
                parameter.secondMomentScale.Allocate(
                    parameter.optimizerBlockCount,
                    error) &&
                parameter.firstMomentQuantized.Zero(error) &&
                parameter.secondMomentQuantized.Zero(error) &&
                parameter.firstMomentScale.Zero(error) &&
                parameter.secondMomentScale.Zero(error);
        }

        return parameter.firstMoment.Allocate(values.size(), error) &&
            parameter.secondMoment.Allocate(values.size(), error) &&
            parameter.firstMoment.Zero(error) &&
            parameter.secondMoment.Zero(error);
    }

    bool AllocateBufferList(
        std::vector<std::unique_ptr<DeviceFloatBuffer>>& buffers,
        int count,
        size_t elementCount,
        std::string& error)
    {
        buffers.clear();
        buffers.reserve(static_cast<size_t>(count));
        for (int index = 0; index < count; ++index)
        {
            std::unique_ptr<DeviceFloatBuffer> buffer(new DeviceFloatBuffer());
            if (!buffer->Allocate(elementCount, error))
            {
                return false;
            }
            buffers.push_back(std::move(buffer));
        }
        return true;
    }

    bool AllocateHalfBufferList(
        std::vector<std::unique_ptr<DeviceHalfBuffer>>& buffers,
        int count,
        size_t elementCount,
        std::string& error)
    {
        buffers.clear();
        buffers.reserve(static_cast<size_t>(count));
        for (int index = 0; index < count; ++index)
        {
            std::unique_ptr<DeviceHalfBuffer> buffer(new DeviceHalfBuffer());
            if (!buffer->Allocate(elementCount, error))
            {
                return false;
            }
            buffers.push_back(std::move(buffer));
        }
        return true;
    }

    bool AllocateWorkspaces(std::string& error)
    {
        const int batchCapacity = ResidentBatchCapacity();
        const size_t totalTokenCapacity =
            static_cast<size_t>(maxTokenCount) * batchCapacity;
        const size_t totalActiveTokenCapacity =
            static_cast<size_t>(maxTokenCount - 1) * batchCapacity;
        const size_t activationCount =
            totalTokenCapacity * model.modelDimension;
        const size_t hiddenCount =
            totalTokenCapacity * model.ffDimension;
        const size_t activeActivationCount =
            totalTokenCapacity * model.modelDimension;
        const size_t logitsCount =
            totalTokenCapacity * model.vocabSize;
        return tokensDevice.Allocate(totalTokenCapacity, error) &&
            norm.Allocate(activationCount, error) &&
            query.Allocate(activationCount, error) &&
            key.Allocate(activationCount, error) &&
            value.Allocate(activationCount, error) &&
            context.Allocate(activationCount, error) &&
            attentionDelta.Allocate(activationCount, error) &&
            logSumExp.Allocate(
                totalTokenCapacity * model.headCount,
                error) &&
            ffnPreActivation.Allocate(hiddenCount, error) &&
            ffnHidden.Allocate(hiddenCount, error) &&
            ffnDelta.Allocate(activationCount, error) &&
            finalNorm.Allocate(activeActivationCount, error) &&
            logits.Allocate(logitsCount, error) &&
            tokenLosses.Allocate(totalTokenCapacity, error) &&
            meanLoss.Allocate(1, error) &&
            logitsGradient.Allocate(logitsCount, error) &&
            finalNormGradient.Allocate(activeActivationCount, error) &&
            residualGradient.Allocate(activationCount, error) &&
            normGradient.Allocate(activationCount, error) &&
            rmsInputGradient.Allocate(activationCount, error) &&
            queryGradient.Allocate(activationCount, error) &&
            keyGradient.Allocate(activationCount, error) &&
            valueGradient.Allocate(activationCount, error) &&
            contextGradient.Allocate(activationCount, error) &&
            AllocateBufferList(
                attentionLogSumExpCache,
                model.layerCount,
                totalTokenCapacity * model.headCount,
                error) &&
            (!UseFp16QkvCache() ||
                (AllocateHalfBufferList(
                    attentionQueryCacheHalf,
                    model.layerCount,
                    activationCount,
                    error) &&
                 AllocateHalfBufferList(
                    attentionKeyCacheHalf,
                    model.layerCount,
                    activationCount,
                    error) &&
                 AllocateHalfBufferList(
                    attentionValueCacheHalf,
                    model.layerCount,
                    activationCount,
                    error))) &&
            AllocateBufferList(
                preAttentionStates,
                model.layerCount + 1,
                activationCount,
                error) &&
            AllocateBufferList(
                postAttentionStates,
                model.layerCount,
                activationCount,
                error) &&
            MarkInitialized();
    }

    bool MarkInitialized() noexcept
    {
        initialized = true;
        return true;
    }

    bool ZeroParameterGradient(ParameterState& parameter, std::string& error)
    {
        return parameter.gradients.Zero(error);
    }

    bool ZeroGradients(std::string& error)
    {
        if (!ZeroParameterGradient(embedding, error) ||
            !ZeroParameterGradient(finalNormGain, error))
        {
            return false;
        }
        for (std::unique_ptr<LayerState>& layer : layers)
        {
            if (!ZeroParameterGradient(layer->attentionNormGain, error) ||
                !ZeroParameterGradient(layer->wq, error) ||
                !ZeroParameterGradient(layer->wk, error) ||
                !ZeroParameterGradient(layer->wv, error) ||
                !ZeroParameterGradient(layer->wo, error) ||
                !ZeroParameterGradient(layer->ffnNormGain, error) ||
                !ZeroParameterGradient(layer->wUp, error) ||
                !ZeroParameterGradient(layer->bUp, error) ||
                !ZeroParameterGradient(layer->wDown, error) ||
                !ZeroParameterGradient(layer->bDown, error))
            {
                return false;
            }
        }
        return true;
    }

    bool RunForward(
        int tokenCount,
        int activeTokenCount,
        int batchCount,
        std::string& error)
    {
        if (!profileRecorder.BeginForward(error))
        {
            return false;
        }
        const int modelDimension = model.modelDimension;
        const int ffDimension = model.ffDimension;
        const int headCount = model.headCount;
        const size_t activationCount =
            static_cast<size_t>(tokenCount) * batchCount * modelDimension;
        const int totalTokenCount = tokenCount * batchCount;
        const int totalActiveTokenCount = activeTokenCount * batchCount;
        const int activationBlocks =
            (static_cast<int>(activationCount) + THREAD_COUNT - 1) / THREAD_COUNT;
        DeviceFloatBuffer& initialState =
            *preAttentionStates[0];
        EmbeddingLookupKernel<<<activationBlocks, THREAD_COUNT>>>(
            embedding.values.data,
            tokensDevice.data,
            initialState.data,
            tokenCount,
            batchCount,
            modelDimension);

        for (int layerIndex = 0; layerIndex < model.layerCount; ++layerIndex)
        {
            LayerState& layer = *layers[static_cast<size_t>(layerIndex)];
            DeviceFloatBuffer& preAttentionState =
                *preAttentionStates[static_cast<size_t>(layerIndex)];
            DeviceFloatBuffer& postAttentionState =
                *postAttentionStates[static_cast<size_t>(layerIndex)];
            DeviceFloatBuffer& nextPreAttentionState =
                *preAttentionStates[static_cast<size_t>(layerIndex + 1)];
            RmsNormForwardKernel<<<activationBlocks, THREAD_COUNT>>>(
                preAttentionState.data,
                layer.attentionNormGain.values.data,
                norm.data,
                totalTokenCount,
                modelDimension,
                model.rmsNormEpsilon);
            if (!RunAttentionForwardFlash(
                    norm,
                    layer.wq.values,
                    layer.wk.values,
                    layer.wv.values,
                    layer.wo.values,
                    UsePersistentFp16Shadows() ? &layer.wq.valuesHalf : nullptr,
                    UsePersistentFp16Shadows() ? &layer.wk.valuesHalf : nullptr,
                    UsePersistentFp16Shadows() ? &layer.wv.valuesHalf : nullptr,
                    UsePersistentFp16Shadows() ? &layer.wo.valuesHalf : nullptr,
                    query,
                    key,
                    value,
                    context,
                logSumExp,
                attentionDelta,
                tokenCount,
                batchCount,
                modelDimension,
                    headCount,
                    error))
            {
                return false;
            }
            if (UseFp16QkvCache())
            {
                const size_t qkvElementCount =
                    static_cast<size_t>(totalTokenCount) * modelDimension;
                if (!ConvertFloatBufferToHalf(
                        query,
                        *attentionQueryCacheHalf[static_cast<size_t>(layerIndex)],
                        qkvElementCount,
                        error) ||
                    !ConvertFloatBufferToHalf(
                        key,
                        *attentionKeyCacheHalf[static_cast<size_t>(layerIndex)],
                        qkvElementCount,
                        error) ||
                    !ConvertFloatBufferToHalf(
                        value,
                        *attentionValueCacheHalf[static_cast<size_t>(layerIndex)],
                        qkvElementCount,
                        error))
                {
                    return false;
                }
            }
            if (!CopyDeviceBuffer(
                    logSumExp,
                    *attentionLogSumExpCache[static_cast<size_t>(layerIndex)],
                    static_cast<size_t>(totalTokenCount) * headCount,
                    error))
            {
                return false;
            }
            if (!profileRecorder.BeginForwardResidual(error))
            {
                return false;
            }
            AddKernel<<<activationBlocks, THREAD_COUNT>>>(
                preAttentionState.data,
                attentionDelta.data,
                postAttentionState.data,
                static_cast<int>(activationCount));
            if (!profileRecorder.EndForwardResidual(error))
            {
                return false;
            }

            RmsNormForwardKernel<<<activationBlocks, THREAD_COUNT>>>(
                postAttentionState.data,
                layer.ffnNormGain.values.data,
                norm.data,
                totalTokenCount,
                modelDimension,
                model.rmsNormEpsilon);
            if (!RunFfnForwardCublas(
                    norm,
                    layer.wUp.values,
                    layer.bUp.values,
                    layer.wDown.values,
                    layer.bDown.values,
                    UsePersistentFp16Shadows() ? &layer.wUp.valuesHalf : nullptr,
                    UsePersistentFp16Shadows() ? &layer.wDown.valuesHalf : nullptr,
                    ffnHidden,
                    ffnDelta,
                    totalTokenCount,
                    modelDimension,
                    ffDimension,
                    error))
            {
                return false;
            }
            if (!profileRecorder.BeginForwardResidual(error))
            {
                return false;
            }
            AddKernel<<<activationBlocks, THREAD_COUNT>>>(
                postAttentionState.data,
                ffnDelta.data,
                nextPreAttentionState.data,
                static_cast<int>(activationCount));
            if (!profileRecorder.EndForwardResidual(error))
            {
                return false;
            }
        }

        const int finalNormBlocks =
            (totalTokenCount * modelDimension + THREAD_COUNT - 1) / THREAD_COUNT;
        RmsNormForwardKernel<<<finalNormBlocks, THREAD_COUNT>>>(
            preAttentionStates[static_cast<size_t>(model.layerCount)]->data,
            finalNormGain.values.data,
            finalNorm.data,
            totalTokenCount,
            modelDimension,
            model.rmsNormEpsilon);

        cublasHandle_t handle = nullptr;
        const int lossBlocks =
            (totalTokenCount + THREAD_COUNT - 1) / THREAD_COUNT;
        if (!ReusableCublasHandle::Instance().Get(handle, error) ||
            !profileRecorder.BeginTiedOutputForward(error) ||
            !RunTiedOutputForwardCublas(
                handle,
                finalNorm,
                embedding.values,
                UsePersistentFp16Shadows() ? &embedding.valuesHalf : nullptr,
                logits,
                totalTokenCount,
                model.vocabSize,
                modelDimension,
                error))
        {
            return false;
        }
        if (!profileRecorder.EndTiedOutputForward(error) ||
            !profileRecorder.BeginCrossEntropyForward(error))
        {
            return false;
        }
        CrossEntropyBatchKernel<<<lossBlocks, THREAD_COUNT>>>(
            logits.data,
            tokensDevice.data,
            tokenLosses.data,
            tokenCount,
            batchCount,
            model.vocabSize);
        MeanLossKernel<<<1, 1>>>(
            tokenLosses.data,
            meanLoss.data,
            totalTokenCount,
            totalActiveTokenCount);
        if (!profileRecorder.EndCrossEntropyForward(error))
        {
            return false;
        }
        return profileRecorder.EndForward(error);
    }

    bool UploadTokens(
        const int* tokens,
        int tokenCount,
        std::string& error)
    {
        if (!profileRecorder.BeginTokenUpload(error))
        {
            return false;
        }
        if (tokenCount < 0 || static_cast<size_t>(tokenCount) > tokensDevice.count)
        {
            error = "resident token upload exceeds device capacity";
            return false;
        }
        const cudaError_t status = cudaMemcpy(
            tokensDevice.data,
            tokens,
            static_cast<size_t>(tokenCount) * sizeof(int),
            cudaMemcpyHostToDevice);
        if (status != cudaSuccess)
        {
            error = "resident token upload failed: " +
                std::string(cudaGetErrorString(status));
            return false;
        }
        return profileRecorder.EndTokenUpload(error);
    }

    bool UploadTokens(
        const std::vector<int>& tokens,
        std::string& error)
    {
        return UploadTokens(
            tokens.data(),
            static_cast<int>(tokens.size()),
            error);
    }

    bool RunBackward(
        int tokenCount,
        int activeTokenCount,
        int batchCount,
        float batchLossScale,
        float paramGradBeta,
        std::string& error)
    {
        if (!profileRecorder.BeginBackward(error))
        {
            return false;
        }
        const int modelDimension = model.modelDimension;
        const int ffDimension = model.ffDimension;
        const int headCount = model.headCount;
        const size_t activationCount =
            static_cast<size_t>(tokenCount) * batchCount * modelDimension;
        const int totalTokenCount = tokenCount * batchCount;
        const int totalActiveTokenCount = activeTokenCount * batchCount;
        const int activationBlocks =
            (static_cast<int>(activationCount) + THREAD_COUNT - 1) / THREAD_COUNT;
        const int lossBlocks =
            (totalTokenCount + THREAD_COUNT - 1) / THREAD_COUNT;

        if (!profileRecorder.BeginCrossEntropyBackward(error))
        {
            return false;
        }
        CrossEntropyBatchBackwardKernel<<<lossBlocks, THREAD_COUNT>>>(
            logits.data,
            tokensDevice.data,
            logitsGradient.data,
            tokenCount,
            batchCount,
            model.vocabSize,
            batchLossScale);
        if (!profileRecorder.EndCrossEntropyBackward(error))
        {
            return false;
        }
        cublasHandle_t handle = nullptr;
        if (!ReusableCublasHandle::Instance().Get(handle, error) ||
            !profileRecorder.BeginTiedOutputBackward(error) ||
            !RunTiedOutputBackwardCublas(
                handle,
                finalNorm,
                embedding.values,
                UsePersistentFp16Shadows() ? &embedding.valuesHalf : nullptr,
                logitsGradient,
                finalNormGradient,
                embedding.gradients,
                totalTokenCount,
                model.vocabSize,
                modelDimension,
                paramGradBeta,
                error))
        {
            return false;
        }
        if (!profileRecorder.EndTiedOutputBackward(error) ||
            !profileRecorder.BeginWorkspaceInit(error))
        {
            return false;
        }

        RmsNormBackwardKernel<<<totalTokenCount, THREAD_COUNT>>>(
            preAttentionStates[static_cast<size_t>(model.layerCount)]->data,
            finalNormGain.values.data,
            finalNormGradient.data,
            residualGradient.data,
            finalNormGain.gradients.data,
            totalTokenCount,
            modelDimension,
            model.rmsNormEpsilon,
            paramGradBeta);
        if (!profileRecorder.EndWorkspaceInit(error))
        {
            return false;
        }

        for (int layerIndex = model.layerCount - 1; layerIndex >= 0; --layerIndex)
        {
            LayerState& layer = *layers[static_cast<size_t>(layerIndex)];
            DeviceFloatBuffer& preAttentionState =
                *preAttentionStates[static_cast<size_t>(layerIndex)];
            DeviceFloatBuffer& postAttentionState =
                *postAttentionStates[static_cast<size_t>(layerIndex)];
            DeviceFloatBuffer& cachedLogSumExp =
                *attentionLogSumExpCache[static_cast<size_t>(layerIndex)];
            RmsNormForwardKernel<<<activationBlocks, THREAD_COUNT>>>(
                postAttentionState.data,
                layer.ffnNormGain.values.data,
                norm.data,
                totalTokenCount,
                modelDimension,
                model.rmsNormEpsilon);
            if (!profileRecorder.BeginLayerFfn(layerIndex, error) ||
                !RunFfnBackwardCublas(
                    norm,
                    layer.wUp.values,
                    layer.bUp.values,
                    layer.wDown.values,
                    UsePersistentFp16Shadows() ? &layer.wUp.valuesHalf : nullptr,
                    UsePersistentFp16Shadows() ? &layer.wDown.valuesHalf : nullptr,
                    residualGradient,
                    ffnPreActivation,
                    ffnHidden,
                    normGradient,
                    layer.wUp.gradients,
                    layer.bUp.gradients,
                    layer.wDown.gradients,
                    layer.bDown.gradients,
                    totalTokenCount,
                    modelDimension,
                    ffDimension,
                    paramGradBeta,
                    error) ||
                !profileRecorder.EndLayerFfn(layerIndex, error))
            {
                return false;
            }

            if (!profileRecorder.BeginLayerRmsNorm(layerIndex, error))
            {
                return false;
            }
            RmsNormBackwardKernel<<<totalTokenCount, THREAD_COUNT>>>(
                postAttentionState.data,
                layer.ffnNormGain.values.data,
                normGradient.data,
                rmsInputGradient.data,
                layer.ffnNormGain.gradients.data,
                totalTokenCount,
                modelDimension,
                model.rmsNormEpsilon,
                paramGradBeta);
            if (!profileRecorder.BeginBackwardResidual(error))
            {
                return false;
            }
            AddInPlaceKernel<<<activationBlocks, THREAD_COUNT>>>(
                residualGradient.data,
                rmsInputGradient.data,
                static_cast<int>(activationCount));
            if (!profileRecorder.EndBackwardResidual(error))
            {
                return false;
            }
            if (!profileRecorder.EndLayerRmsNorm(layerIndex, error))
            {
                return false;
            }

            RmsNormForwardKernel<<<activationBlocks, THREAD_COUNT>>>(
                preAttentionState.data,
                layer.attentionNormGain.values.data,
                norm.data,
                totalTokenCount,
                modelDimension,
                model.rmsNormEpsilon);
            if (UseFp16QkvCache())
            {
                const size_t qkvElementCount =
                    static_cast<size_t>(tokenCount) * batchCount * modelDimension;
                if (!ConvertHalfBufferToFloat(
                        *attentionQueryCacheHalf[static_cast<size_t>(layerIndex)],
                        query,
                        qkvElementCount,
                        error) ||
                    !ConvertHalfBufferToFloat(
                        *attentionKeyCacheHalf[static_cast<size_t>(layerIndex)],
                        key,
                        qkvElementCount,
                        error) ||
                    !ConvertHalfBufferToFloat(
                        *attentionValueCacheHalf[static_cast<size_t>(layerIndex)],
                        value,
                        qkvElementCount,
                        error))
                {
                    return false;
                }
            }
            else
            {
                if (!profileRecorder.BeginBackwardAttentionRecompute(error) ||
                    !RunAttentionProjectQkvRopeOnly(
                        norm,
                        layer.wq.values,
                        layer.wk.values,
                        layer.wv.values,
                        UsePersistentFp16Shadows() ? &layer.wq.valuesHalf : nullptr,
                        UsePersistentFp16Shadows() ? &layer.wk.valuesHalf : nullptr,
                        UsePersistentFp16Shadows() ? &layer.wv.valuesHalf : nullptr,
                        query,
                        key,
                        value,
                        tokenCount,
                        batchCount,
                        modelDimension,
                        headCount,
                        error))
                {
                    return false;
                }
                if (!profileRecorder.EndBackwardAttentionRecompute(error))
                {
                    return false;
                }
            }
            if (!profileRecorder.BeginLayerAttention(layerIndex, error) ||
                !RunAttentionBackwardFlash(
                    norm,
                    layer.wq.values,
                    layer.wk.values,
                    layer.wv.values,
                    layer.wo.values,
                    UsePersistentFp16Shadows() ? &layer.wq.valuesHalf : nullptr,
                    UsePersistentFp16Shadows() ? &layer.wk.valuesHalf : nullptr,
                    UsePersistentFp16Shadows() ? &layer.wv.valuesHalf : nullptr,
                    UsePersistentFp16Shadows() ? &layer.wo.valuesHalf : nullptr,
                    residualGradient,
                    query,
                    key,
                    value,
                    cachedLogSumExp,
                    context,
                    queryGradient,
                    keyGradient,
                    valueGradient,
                    contextGradient,
                    normGradient,
                    layer.wq.gradients,
                    layer.wk.gradients,
                    layer.wv.gradients,
                    layer.wo.gradients,
                    tokenCount,
                    batchCount,
                    modelDimension,
                    headCount,
                    paramGradBeta,
                    error) ||
                !profileRecorder.EndLayerAttention(layerIndex, error))
            {
                return false;
            }

            if (!profileRecorder.BeginLayerRmsNormFinalize(layerIndex, error))
            {
                return false;
            }
            RmsNormBackwardKernel<<<totalTokenCount, THREAD_COUNT>>>(
                preAttentionState.data,
                layer.attentionNormGain.values.data,
                normGradient.data,
                rmsInputGradient.data,
                layer.attentionNormGain.gradients.data,
                totalTokenCount,
                modelDimension,
                model.rmsNormEpsilon,
                paramGradBeta);
            if (!profileRecorder.BeginBackwardResidual(error))
            {
                return false;
            }
            AddInPlaceKernel<<<activationBlocks, THREAD_COUNT>>>(
                residualGradient.data,
                rmsInputGradient.data,
                static_cast<int>(activationCount));
            if (!profileRecorder.EndBackwardResidual(error))
            {
                return false;
            }
            if (!profileRecorder.EndLayerRmsNormFinalize(layerIndex, error))
            {
                return false;
            }
        }

        if (!profileRecorder.BeginEmbeddingBackward(error))
        {
            return false;
        }
        EmbeddingLookupBackwardKernel<<<1, 1>>>(
            tokensDevice.data,
            residualGradient.data,
            embedding.gradients.data,
            tokenCount,
            batchCount,
            modelDimension);
        if (!profileRecorder.EndEmbeddingBackward(error))
        {
            return false;
        }
        return profileRecorder.EndBackward(error);
    }

    bool RunOptimizer(float gradScale, std::string& error)
    {
        if (!profileRecorder.BeginOptimizer(error) ||
            !RunParameterOptimizer(embedding, gradScale, error) ||
            !RunParameterOptimizer(finalNormGain, gradScale, error))
        {
            return false;
        }
        for (std::unique_ptr<LayerState>& layer : layers)
        {
            if (!RunParameterOptimizer(layer->attentionNormGain, gradScale, error) ||
                !RunParameterOptimizer(layer->wq, gradScale, error) ||
                !RunParameterOptimizer(layer->wk, gradScale, error) ||
                !RunParameterOptimizer(layer->wv, gradScale, error) ||
                !RunParameterOptimizer(layer->wo, gradScale, error) ||
                !RunParameterOptimizer(layer->ffnNormGain, gradScale, error) ||
                !RunParameterOptimizer(layer->wUp, gradScale, error) ||
                !RunParameterOptimizer(layer->bUp, gradScale, error) ||
                !RunParameterOptimizer(layer->wDown, gradScale, error) ||
                !RunParameterOptimizer(layer->bDown, gradScale, error))
            {
                return false;
            }
        }
        const cudaError_t status = cudaGetLastError();
        if (status != cudaSuccess)
        {
            error = "AdamW launch failed: " + std::string(cudaGetErrorString(status));
            return false;
        }
        if (UsePersistentFp16Shadows() &&
            !RefreshAllHalfShadows(error))
        {
            return false;
        }
        return profileRecorder.EndOptimizer(error);
    }

    bool RunOptimizer(std::string& error)
    {
        return RunOptimizer(1.0f, error);
    }

    bool RunParameterOptimizer(
        ParameterState& parameter,
        float gradScale,
        std::string&)
    {
        if (parameter.values.count == 0)
        {
            return true;
        }
        const float beta1Correction =
            1.0f - powf(optimizerConfig.beta1, static_cast<float>(stepIndex));
        const float beta2Correction =
            1.0f - powf(optimizerConfig.beta2, static_cast<float>(stepIndex));
        if (optimizerConfig.implementation ==
            CudaResidentOptimizerImplementation::Adam8BitBlockwise)
        {
            const int blocks = static_cast<int>(parameter.optimizerBlockCount);
            Adam8BitUpdateKernel<<<blocks, ADAM_8BIT_THREADS>>>(
                parameter.values.data,
                parameter.gradients.data,
                parameter.firstMomentQuantized.data,
                parameter.secondMomentQuantized.data,
                parameter.firstMomentScale.data,
                parameter.secondMomentScale.data,
                parameter.values.count,
                gradScale,
                optimizerConfig.learningRate,
                beta1Correction,
                beta2Correction,
                optimizerConfig.beta1,
                optimizerConfig.beta2,
                optimizerConfig.epsilon,
                optimizerConfig.weightDecay);
            return true;
        }

        const int blocks = static_cast<int>(
            (parameter.values.count + THREAD_COUNT - 1) / THREAD_COUNT);
        AdamWUpdateKernel<<<blocks, THREAD_COUNT>>>(
            parameter.values.data,
            parameter.gradients.data,
            parameter.firstMoment.data,
            parameter.secondMoment.data,
            parameter.values.count,
            gradScale,
            optimizerConfig.learningRate,
            beta1Correction,
            beta2Correction,
            optimizerConfig.beta1,
            optimizerConfig.beta2,
            optimizerConfig.epsilon,
            optimizerConfig.weightDecay);
        return true;
    }

private:
    bool initialized = false;
    int deviceIndex = -1;
    mutable std::string deviceName;
    int maxTokenCount = 0;
    int stepIndex = 0;
    int accumulationCount = 0;
    CudaDenseTransformerModel model;
    CudaResidentTransformerOptimizerConfig optimizerConfig;
    CudaResidentTransformerProbeConfig probeConfig;

    ParameterState embedding;
    ParameterState finalNormGain;
    std::vector<std::unique_ptr<LayerState>> layers;

    DeviceIntBuffer tokensDevice;
    DeviceFloatBuffer norm;
    DeviceFloatBuffer query;
    DeviceFloatBuffer key;
    DeviceFloatBuffer value;
    DeviceFloatBuffer context;
    DeviceFloatBuffer attentionDelta;
    DeviceFloatBuffer logSumExp;
    DeviceFloatBuffer ffnPreActivation;
    DeviceFloatBuffer ffnHidden;
    DeviceFloatBuffer ffnDelta;
    DeviceFloatBuffer finalNorm;
    DeviceFloatBuffer logits;
    DeviceFloatBuffer tokenLosses;
    DeviceFloatBuffer meanLoss;
    DeviceFloatBuffer logitsGradient;
    DeviceFloatBuffer finalNormGradient;
    DeviceFloatBuffer residualGradient;
    DeviceFloatBuffer normGradient;
    DeviceFloatBuffer rmsInputGradient;
    DeviceFloatBuffer queryGradient;
    DeviceFloatBuffer keyGradient;
    DeviceFloatBuffer valueGradient;
    DeviceFloatBuffer contextGradient;
    std::vector<std::unique_ptr<DeviceFloatBuffer>> attentionLogSumExpCache;
    std::vector<std::unique_ptr<DeviceHalfBuffer>> attentionQueryCacheHalf;
    std::vector<std::unique_ptr<DeviceHalfBuffer>> attentionKeyCacheHalf;
    std::vector<std::unique_ptr<DeviceHalfBuffer>> attentionValueCacheHalf;
    std::vector<std::unique_ptr<DeviceFloatBuffer>> preAttentionStates;
    std::vector<std::unique_ptr<DeviceFloatBuffer>> postAttentionStates;
    ResidentProfileRecorder profileRecorder;
};

CudaResidentTransformer::CudaResidentTransformer()
    : impl(new Impl())
{
}

CudaResidentTransformer::~CudaResidentTransformer() = default;

CudaResidentTransformer::CudaResidentTransformer(
    CudaResidentTransformer&&) noexcept = default;

CudaResidentTransformer& CudaResidentTransformer::operator=(
    CudaResidentTransformer&&) noexcept = default;

bool CudaResidentTransformer::Initialize(
    const CudaDenseTransformerModel& model,
    int deviceIndex,
    std::string& error)
{
    return impl->Initialize(model, deviceIndex, error);
}

CudaResidentTransformerStepResult CudaResidentTransformer::Step(
    const std::vector<int>& tokens,
    int deviceIndex)
{
    return impl->Step(tokens, deviceIndex);
}

CudaResidentTransformerStepResult CudaResidentTransformer::Step(
    const std::vector<int>& tokens,
    int batchSize,
    int deviceIndex)
{
    return impl->Step(tokens, batchSize, deviceIndex);
}

CudaDenseTransformerModel CudaResidentTransformer::GetParameters(
    std::string& error) const
{
    return impl->GetParameters(error);
}

bool CudaResidentTransformer::SetParameters(
    const CudaDenseTransformerModel& model,
    std::string& error)
{
    return impl->SetParameters(model, error);
}

CudaTransformerBackwardResult CudaResidentTransformer::GetGradients(
    std::string& error) const
{
    return impl->GetGradients(error);
}

void CudaResidentTransformer::SetOptimizerConfig(
    const CudaResidentTransformerOptimizerConfig& config) noexcept
{
    impl->SetOptimizerConfig(config);
}

void CudaResidentTransformer::SetProbeConfig(
    const CudaResidentTransformerProbeConfig& config) noexcept
{
    impl->SetProbeConfig(config);
}

CudaResidentTransformerAccumulateResult CudaResidentTransformer::AccumulateGradients(
    const std::vector<int>& tokens,
    int batchSize,
    int deviceIndex)
{
    return impl->AccumulateGradientsInternal(tokens, batchSize, deviceIndex);
}

CudaResidentTransformerStepResult CudaResidentTransformer::FinalizeStep(int deviceIndex)
{
    return impl->FinalizeStepInternal(deviceIndex);
}

CudaResidentTransformerStepResult CudaResidentTransformer::StepForwardOnly(
    const std::vector<int>& tokens,
    int batchSize,
    int deviceIndex)
{
    return impl->ForwardOnlyInternal(tokens, batchSize, deviceIndex);
}

bool CudaResidentTransformer::SaveCheckpoint(
    const std::string& path,
    std::string& error) const
{
    return impl->SaveCheckpointInternal(path, error);
}

bool CudaResidentTransformer::LoadCheckpoint(
    const std::string& path,
    std::string& error)
{
    return impl->LoadCheckpointInternal(path, error);
}

uint64_t CudaResidentTransformer::GetStepCount() const noexcept
{
    return impl->GetStepCountInternal();
}

} // namespace Mina::Slm::Transformer
