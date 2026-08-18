#pragma once

#include <map>
#include <string>
#include <vector>

namespace Mina::Slm::Transformer
{

struct CudaTransformerTensorResult
{
    bool success = false;
    std::string error;
    int deviceIndex = -1;
    std::string deviceName;
    float elapsedMilliseconds = 0.0f;
    std::vector<float> output;
    std::vector<float> attentionLogSumExp;
};

struct CudaTransformerBackwardResult
{
    bool success = false;
    std::string error;
    int deviceIndex = -1;
    std::string deviceName;
    float elapsedMilliseconds = 0.0f;
    std::map<std::string, std::vector<float>> gradients;
    std::map<std::string, float> timingMilliseconds;
    bool usedPreparedForward = false;
};

struct CudaDenseTransformerLayer
{
    std::vector<float> attentionNormGain;
    std::vector<float> wq;
    std::vector<float> wk;
    std::vector<float> wv;
    std::vector<float> wo;
    std::vector<float> ffnNormGain;
    std::vector<float> wUp;
    std::vector<float> bUp;
    std::vector<float> wDown;
    std::vector<float> bDown;
};

struct CudaDenseTransformerModel
{
    int vocabSize = 0;
    int modelDimension = 0;
    int layerCount = 0;
    int ffDimension = 0;
    int headCount = 0;
    float rmsNormEpsilon = 1.0e-5f;
    std::vector<float> tokenEmbedding;
    std::vector<float> finalNormGain;
    std::vector<CudaDenseTransformerLayer> layers;
};

struct CudaWholeModelForwardResult
{
    bool success = false;
    std::string error;
    int deviceIndex = -1;
    std::string deviceName;
    float elapsedMilliseconds = 0.0f;
    float loss = 0.0f;
    std::map<std::string, std::vector<float>> traces;
};

class CudaDenseTransformerReference
{
public:
    [[nodiscard]]
    static CudaTransformerTensorResult RunRmsNormForward(
        const std::vector<float>& input,
        const std::vector<float>& gain,
        int rowCount,
        int width,
        float epsilon,
        int deviceIndex);

    [[nodiscard]]
    static CudaTransformerBackwardResult RunRmsNormBackward(
        const std::vector<float>& input,
        const std::vector<float>& gain,
        const std::vector<float>& upstream,
        int rowCount,
        int width,
        float epsilon,
        int deviceIndex);

    [[nodiscard]]
    static CudaTransformerTensorResult RunRopeForward(
        const std::vector<float>& input,
        int headCount,
        int position,
        int deviceIndex);

    [[nodiscard]]
    static CudaTransformerTensorResult RunRopeBackward(
        const std::vector<float>& upstream,
        int headCount,
        int position,
        int deviceIndex);

    [[nodiscard]]
    static CudaTransformerTensorResult RunAttentionForward(
        const std::vector<float>& input,
        const std::vector<float>& wq,
        const std::vector<float>& wk,
        const std::vector<float>& wv,
        const std::vector<float>& wo,
        int sequenceLength,
        int modelDimension,
        int headCount,
        int deviceIndex,
        bool useFlashAttention = false);

    [[nodiscard]]
    static CudaTransformerBackwardResult RunAttentionBackward(
        const std::vector<float>& input,
        const std::vector<float>& wq,
        const std::vector<float>& wk,
        const std::vector<float>& wv,
        const std::vector<float>& wo,
        const std::vector<float>& upstream,
        int sequenceLength,
        int modelDimension,
        int headCount,
        int deviceIndex);

    [[nodiscard]]
    static CudaTransformerTensorResult RunFfnForward(
        const std::vector<float>& input,
        const std::vector<float>& wUp,
        const std::vector<float>& bUp,
        const std::vector<float>& wDown,
        const std::vector<float>& bDown,
        int modelDimension,
        int ffDimension,
        int deviceIndex);

    [[nodiscard]]
    static CudaTransformerBackwardResult RunFfnBackward(
        const std::vector<float>& input,
        const std::vector<float>& wUp,
        const std::vector<float>& bUp,
        const std::vector<float>& wDown,
        const std::vector<float>& bDown,
        const std::vector<float>& upstream,
        int modelDimension,
        int ffDimension,
        int deviceIndex);

    [[nodiscard]]
    static CudaTransformerTensorResult RunTiedEmbeddingOutputForward(
        const std::vector<float>& embedding,
        int vocabSize,
        int modelDimension,
        int inputToken,
        int deviceIndex);

    [[nodiscard]]
    static CudaTransformerBackwardResult RunTiedEmbeddingOutputBackward(
        const std::vector<float>& embedding,
        int vocabSize,
        int modelDimension,
        int inputToken,
        int targetToken,
        int deviceIndex);

    [[nodiscard]]
    static CudaTransformerTensorResult RunCrossEntropyForward(
        const std::vector<float>& logits,
        int targetToken,
        int deviceIndex);

    [[nodiscard]]
    static CudaTransformerTensorResult RunCrossEntropyBackward(
        const std::vector<float>& logits,
        int targetToken,
        int deviceIndex);

    [[nodiscard]]
    static CudaWholeModelForwardResult RunWholeModelForward(
        const CudaDenseTransformerModel& model,
        const std::vector<int>& tokens,
        int deviceIndex,
        bool useFlashAttention = false);

    [[nodiscard]]
    static CudaTransformerBackwardResult RunWholeModelBackward(
        const CudaDenseTransformerModel& model,
        const std::vector<int>& tokens,
        int deviceIndex,
        bool useFlashAttention = false,
        const CudaWholeModelForwardResult* preparedForward = nullptr);
};

} // namespace Mina::Slm::Transformer
