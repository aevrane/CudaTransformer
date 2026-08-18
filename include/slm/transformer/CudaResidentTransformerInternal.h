#pragma once

#include <vector>

namespace Mina::Slm::Transformer
{

enum class CudaResidentAttentionImplementation
{
    LegacyFlash = 0,
    TensorCoreCublasTiled,
    TensorCoreWmma,
    TensorCoreWmma64
};

struct CudaResidentTransformerLayerProfile
{
    float attentionBackwardMilliseconds = 0.0f;
    float ffnBackwardMilliseconds = 0.0f;
    float rmsNormBackwardMilliseconds = 0.0f;
};

struct CudaResidentTransformerProfileSnapshot
{
    bool available = false;
    float tokenUploadMilliseconds = 0.0f;
    float parameterZeroMilliseconds = 0.0f;
    float forwardMilliseconds = 0.0f;
    float forwardResidualMilliseconds = 0.0f;
    float tiedOutputForwardMilliseconds = 0.0f;
    float crossEntropyForwardMilliseconds = 0.0f;
    float backwardMilliseconds = 0.0f;
    float backwardAttentionRecomputeMilliseconds = 0.0f;
    float backwardResidualMilliseconds = 0.0f;
    float tiedOutputBackwardMilliseconds = 0.0f;
    float crossEntropyBackwardMilliseconds = 0.0f;
    float embeddingBackwardMilliseconds = 0.0f;
    float workspaceInitMilliseconds = 0.0f;
    float optimizerMilliseconds = 0.0f;
    float lossDownloadMilliseconds = 0.0f;
    std::vector<CudaResidentTransformerLayerProfile> layers;
};

bool GetLastCudaResidentTransformerProfileSnapshot(
    CudaResidentTransformerProfileSnapshot& snapshot);

void SetCudaResidentAttentionImplementation(
    CudaResidentAttentionImplementation implementation);

CudaResidentAttentionImplementation GetCudaResidentAttentionImplementation();

} // namespace Mina::Slm::Transformer
