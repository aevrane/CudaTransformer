#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace Mina::Slm::Transformer
{

struct DenseTransformerConfig
{
    int vocabSize = 32000;
    int contextLength = 2048;
    int modelDim = 1024;
    int layerCount = 32;
    int ffDim = 4096;
    int headCount = 16;
    double rmsNormEpsilon = 1.0e-5;
};

struct DenseTransformerParameterCount
{
    int64_t embedding = 0;
    int64_t attentionMatrices = 0;
    int64_t ffnMatrices = 0;
    int64_t ffnBiases = 0;
    int64_t layerNormGains = 0;
    int64_t finalNormGain = 0;
    int64_t sparsifiable = 0;
    int64_t nonSparsifiable = 0;
    int64_t denseTotal = 0;
    int64_t projectedNonzeroAtTwoOfFour = 0;
};

struct DenseTransformerLayerValues
{
    std::vector<double> attentionNormGain;
    std::vector<double> wq;
    std::vector<double> wk;
    std::vector<double> wv;
    std::vector<double> wo;
    std::vector<double> ffnNormGain;
    std::vector<double> wUp;
    std::vector<double> bUp;
    std::vector<double> wDown;
    std::vector<double> bDown;
};

struct DenseTransformerModel
{
    DenseTransformerConfig config;
    std::vector<double> tokenEmbedding;
    std::vector<double> finalNormGain;
    std::vector<DenseTransformerLayerValues> layers;
};

struct DenseTransformerGradients
{
    std::vector<double> tokenEmbedding;
    std::vector<double> finalNormGain;
    std::vector<DenseTransformerLayerValues> layers;
};

struct DenseTransformerResult
{
    double loss = 0.0;
    int activeTokens = 0;
    DenseTransformerGradients gradients;
};

struct DenseTransformerGradcheckRow
{
    std::string component;
    std::string tensor;
    double maxAbsError = 0.0;
    double maxRelError = 0.0;
    double maxFinite = 0.0;
    double maxAnalytic = 0.0;
    std::string passCriterion;
    std::string note;
    bool pass = false;
};

struct DenseTransformerOverfitPoint
{
    int step = 0;
    double loss = 0.0;
};

struct DenseTransformerRmsNormResult
{
    std::vector<double> output;
    std::vector<double> inputGradient;
    std::vector<double> gainGradient;
};

struct DenseTransformerRopeResult
{
    std::vector<double> output;
    std::vector<double> inputGradient;
};

struct DenseTransformerAttentionResult
{
    std::vector<double> output;
    std::vector<double> inputGradient;
    std::vector<double> wqGradient;
    std::vector<double> wkGradient;
    std::vector<double> wvGradient;
    std::vector<double> woGradient;
};

struct DenseTransformerFfnResult
{
    std::vector<double> output;
    std::vector<double> inputGradient;
    std::vector<double> wUpGradient;
    std::vector<double> bUpGradient;
    std::vector<double> wDownGradient;
    std::vector<double> bDownGradient;
};

struct DenseTransformerCrossEntropyResult
{
    double loss = 0.0;
    std::vector<double> logitsGradient;
};

struct DenseTransformerEmbeddingTiedOutputResult
{
    std::vector<double> logits;
    double loss = 0.0;
    std::vector<double> hiddenGradient;
    std::vector<double> outputEmbeddingGradient;
    std::vector<double> embeddingGradient;
};

class DenseTransformerReference
{
public:
    static DenseTransformerConfig MakeTargetConfig();
    static DenseTransformerConfig MakeTinyGradcheckConfig();
    static DenseTransformerConfig MakeTinyTwoLayerGradcheckConfig();
    static DenseTransformerModel MakeDeterministicModel(
        const DenseTransformerConfig& config,
        uint32_t seed);
    static DenseTransformerGradients MakeZeroGradients(
        const DenseTransformerConfig& config);

    static DenseTransformerParameterCount CountParameterGroups(
        const DenseTransformerConfig& config);
    static int64_t CountParameters(const DenseTransformerConfig& config);

    static DenseTransformerResult ForwardBackward(
        const DenseTransformerModel& model,
        const std::vector<int>& tokens);
    static double ForwardLoss(
        const DenseTransformerModel& model,
        const std::vector<int>& tokens);

    static std::vector<DenseTransformerGradcheckRow> RunGradcheck(
        const DenseTransformerModel& model,
        const std::vector<int>& tokens,
        double epsilon,
        double tolerance);
    static std::vector<DenseTransformerGradcheckRow> RunComponentGradchecks(
        double epsilon,
        double tolerance);
    static std::vector<DenseTransformerOverfitPoint> RunTinyOverfit(
        DenseTransformerModel model,
        const std::vector<int>& tokens,
        int steps,
        double learningRate);

    static DenseTransformerRmsNormResult RunRmsNormOracle(
        const std::vector<double>& input,
        const std::vector<double>& gain,
        const std::vector<double>& outputGradient,
        double epsilon);
    static DenseTransformerRopeResult RunRopeOracle(
        const std::vector<double>& input,
        int headCount,
        int position,
        const std::vector<double>& outputGradient);
    static DenseTransformerAttentionResult RunAttentionOracle(
        const std::vector<double>& input,
        const std::vector<double>& wq,
        const std::vector<double>& wk,
        const std::vector<double>& wv,
        const std::vector<double>& wo,
        int sequenceLength,
        int modelDim,
        int headCount,
        const std::vector<double>& outputGradient);
    static DenseTransformerFfnResult RunFfnOracle(
        const std::vector<double>& input,
        const std::vector<double>& wUp,
        const std::vector<double>& bUp,
        const std::vector<double>& wDown,
        const std::vector<double>& bDown,
        int modelDim,
        int ffDim,
        const std::vector<double>& outputGradient);
    static DenseTransformerCrossEntropyResult RunCrossEntropyOracle(
        const std::vector<double>& logits,
        int targetToken);
    static DenseTransformerEmbeddingTiedOutputResult RunEmbeddingTiedOutputOracle(
        const std::vector<double>& embedding,
        int vocabSize,
        int modelDim,
        int inputToken,
        int targetToken);
};

} // namespace Mina::Slm::Transformer
