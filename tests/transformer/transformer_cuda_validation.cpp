#include "slm/transformer/CudaDenseTransformerReference.h"
#include "slm/transformer/DenseTransformerReference.h"
#include "slm/transformer/TransformerGoldenFixture.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <streambuf>
#include <string>
#include <vector>

#include <cuda_runtime_api.h>

namespace
{

using Mina::Slm::Transformer::CudaDenseTransformerReference;
using Mina::Slm::Transformer::CudaDenseTransformerLayer;
using Mina::Slm::Transformer::CudaDenseTransformerModel;
using Mina::Slm::Transformer::CudaTransformerTensorResult;
using Mina::Slm::Transformer::CudaTransformerBackwardResult;
using Mina::Slm::Transformer::CudaWholeModelForwardResult;
using Mina::Slm::Transformer::DenseTransformerConfig;
using Mina::Slm::Transformer::DenseTransformerGradients;
using Mina::Slm::Transformer::DenseTransformerLayerValues;
using Mina::Slm::Transformer::DenseTransformerModel;
using Mina::Slm::Transformer::DenseTransformerReference;
using Mina::Slm::Transformer::DenseTransformerResult;
using Mina::Slm::Transformer::TransformerGoldenFixture;
using Mina::Slm::Transformer::TransformerGoldenFixtureReader;
using Mina::Slm::Transformer::TransformerGoldenSection;

constexpr double RELATIVE_SIGNAL_FLOOR = 1.0e-6;
constexpr int REQUIRED_DEVICE_INDEX = 0;
constexpr char REQUIRED_DEVICE_NAME[] = "NVIDIA GeForce RTX 3080 Ti";

class TeeStreamBuffer : public std::streambuf
{
public:
    TeeStreamBuffer(std::streambuf* consoleBuffer, std::streambuf* logBuffer)
        : consoleBuffer(consoleBuffer), logBuffer(logBuffer)
    {
    }

protected:
    int_type overflow(int_type character) override
    {
        if (traits_type::eq_int_type(character, traits_type::eof()))
        {
            return traits_type::not_eof(character);
        }
        const char value = traits_type::to_char_type(character);
        if (traits_type::eq_int_type(consoleBuffer->sputc(value), traits_type::eof()) ||
            traits_type::eq_int_type(logBuffer->sputc(value), traits_type::eof()))
        {
            return traits_type::eof();
        }
        return character;
    }

    int sync() override
    {
        const int consoleStatus = consoleBuffer->pubsync();
        const int logStatus = logBuffer->pubsync();
        return consoleStatus == 0 && logStatus == 0 ? 0 : -1;
    }

private:
    std::streambuf* consoleBuffer;
    std::streambuf* logBuffer;
};

class ValidationLog
{
public:
    explicit ValidationLog(const std::filesystem::path& logPath)
    {
        if (logPath.has_parent_path())
        {
            std::filesystem::create_directories(logPath.parent_path());
        }
        logFile.open(logPath, std::ios::out | std::ios::app);
        if (!logFile)
        {
            throw std::runtime_error("failed to open validation log: " + logPath.string());
        }
        stdoutBuffer = std::make_unique<TeeStreamBuffer>(std::cout.rdbuf(), logFile.rdbuf());
        stderrBuffer = std::make_unique<TeeStreamBuffer>(std::cerr.rdbuf(), logFile.rdbuf());
        originalStdout = std::cout.rdbuf(stdoutBuffer.get());
        originalStderr = std::cerr.rdbuf(stderrBuffer.get());
    }

    ~ValidationLog()
    {
        std::cout.flush();
        std::cerr.flush();
        std::cout.rdbuf(originalStdout);
        std::cerr.rdbuf(originalStderr);
    }

    ValidationLog(const ValidationLog&) = delete;
    ValidationLog& operator=(const ValidationLog&) = delete;

private:
    std::ofstream logFile;
    std::unique_ptr<TeeStreamBuffer> stdoutBuffer;
    std::unique_ptr<TeeStreamBuffer> stderrBuffer;
    std::streambuf* originalStdout = nullptr;
    std::streambuf* originalStderr = nullptr;
};

struct Tolerance
{
    double absolute = 0.0;
    double relative = 0.0;
};

struct ComparisonResult
{
    bool pass = false;
    double maxAbsoluteError = 0.0;
    double maxRelativeError = 0.0;
    double maxReferenceMagnitude = 0.0;
    size_t worstAbsoluteIndex = 0;
};

struct Options
{
    int deviceIndex = -1;
    std::string component;
    std::filesystem::path fixtureRoot = "tests/transformer/golden";
    std::filesystem::path logFile;
    bool useFlashAttention = false;
};

void ConfirmDeviceIdentity(int deviceIndex)
{
    if (deviceIndex != REQUIRED_DEVICE_INDEX)
    {
        throw std::runtime_error("Stage B single-GPU validation permits only --device 0");
    }
    cudaDeviceProp properties{};
    const cudaError_t status = cudaGetDeviceProperties(&properties, deviceIndex);
    if (status != cudaSuccess)
    {
        throw std::runtime_error(
            "cudaGetDeviceProperties failed: " + std::string(cudaGetErrorString(status)));
    }
    if (std::string(properties.name) != REQUIRED_DEVICE_NAME)
    {
        throw std::runtime_error(
            "device 0 identity mismatch: expected \"" + std::string(REQUIRED_DEVICE_NAME) +
            "\", found \"" + std::string(properties.name) + "\"");
    }
    std::cout << "device_identity_check device=" << deviceIndex
              << " expected_name=\"" << REQUIRED_DEVICE_NAME << "\""
              << " actual_name=\"" << properties.name << "\""
              << " verdict=PASS\n";
}

std::vector<float> ToFloat(const std::vector<double>& values)
{
    std::vector<float> converted(values.size(), 0.0f);
    for (size_t index = 0; index < values.size(); ++index)
    {
        converted[index] = static_cast<float>(values[index]);
    }
    return converted;
}

ComparisonResult Compare(
    const std::vector<float>& actual,
    const std::vector<double>& reference,
    const Tolerance& tolerance)
{
    if (actual.size() != reference.size())
    {
        throw std::runtime_error("comparison size mismatch");
    }

    ComparisonResult result;
    result.pass = true;
    for (size_t index = 0; index < actual.size(); ++index)
    {
        const double referenceValue = reference[index];
        const double absoluteError = std::abs(static_cast<double>(actual[index]) - referenceValue);
        if (absoluteError > result.maxAbsoluteError)
        {
            result.maxAbsoluteError = absoluteError;
            result.worstAbsoluteIndex = index;
        }
        result.maxReferenceMagnitude = std::max(
            result.maxReferenceMagnitude,
            std::abs(referenceValue));
        if (std::abs(referenceValue) >= RELATIVE_SIGNAL_FLOOR)
        {
            result.maxRelativeError = std::max(
                result.maxRelativeError,
                absoluteError / std::abs(referenceValue));
        }

        const double allowedError = tolerance.absolute +
            tolerance.relative * std::abs(referenceValue);
        if (absoluteError > allowedError)
        {
            result.pass = false;
        }
    }
    return result;
}

void PrintComparison(
    const std::string& label,
    const CudaTransformerTensorResult& cudaResult,
    const ComparisonResult& comparison,
    const Tolerance& tolerance)
{
    std::cout << "comparison=" << label
              << " device=" << cudaResult.deviceIndex
              << " device_name=\"" << cudaResult.deviceName << "\""
              << " max_abs=" << comparison.maxAbsoluteError
              << " max_rel=" << comparison.maxRelativeError
              << " max_ref=" << comparison.maxReferenceMagnitude
              << " worst_index=" << comparison.worstAbsoluteIndex
              << " abs_tol=" << tolerance.absolute
              << " rel_tol=" << tolerance.relative
              << " elapsed_ms=" << cudaResult.elapsedMilliseconds
              << " verdict=" << (comparison.pass ? "PASS" : "FAIL")
              << "\n";
}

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
        else if (argument == "--component" && index + 1 < argc)
        {
            options.component = argv[++index];
        }
        else if (argument == "--fixture-root" && index + 1 < argc)
        {
            options.fixtureRoot = argv[++index];
        }
        else if (argument == "--log-file" && index + 1 < argc)
        {
            options.logFile = argv[++index];
        }
        else if (argument == "--use-flash-attention")
        {
            options.useFlashAttention = true;
        }
        else
        {
            throw std::runtime_error("unknown or incomplete argument: " + argument);
        }
    }
    if (options.deviceIndex < 0)
    {
        throw std::runtime_error("--device is required; no CUDA fallback is permitted");
    }
    if (options.component.empty())
    {
        throw std::runtime_error("--component is required");
    }
    if (options.logFile.empty())
    {
        throw std::runtime_error("--log-file is required; validation stdout must be preserved");
    }
    return options;
}

bool ValidateRmsNorm(const Options& options)
{
    const TransformerGoldenFixture fixture = TransformerGoldenFixtureReader::ReadBinary(
        options.fixtureRoot / "rmsnorm.golden.bin");
    const TransformerGoldenSection& input = fixture.GetSection("input.x");
    const TransformerGoldenSection& gain = fixture.GetSection("input.gain");
    const TransformerGoldenSection& expected = fixture.GetSection("output.y");
    const float epsilon = std::stof(fixture.GetMetadata("epsilon"));
    const int width = static_cast<int>(input.values.size());
    const CudaTransformerTensorResult cudaResult =
        CudaDenseTransformerReference::RunRmsNormForward(
            ToFloat(input.values),
            ToFloat(gain.values),
            1,
            width,
            epsilon,
            options.deviceIndex);
    if (!cudaResult.success)
    {
        std::cerr << "RMSNorm CUDA failure: " << cudaResult.error << "\n";
        return false;
    }

    const Tolerance tolerance{2.0e-6, 2.0e-5};
    const ComparisonResult comparison = Compare(cudaResult.output, expected.values, tolerance);
    PrintComparison("rmsnorm.forward.output", cudaResult, comparison, tolerance);
    return comparison.pass;
}

bool ValidateRmsNormBackward(const Options& options)
{
    const TransformerGoldenFixture fixture = TransformerGoldenFixtureReader::ReadBinary(
        options.fixtureRoot / "rmsnorm.golden.bin");
    const TransformerGoldenSection& input = fixture.GetSection("input.x");
    const int width = static_cast<int>(input.values.size());
    const float epsilon = std::stof(fixture.GetMetadata("epsilon"));
    const CudaTransformerBackwardResult cudaResult =
        CudaDenseTransformerReference::RunRmsNormBackward(
            ToFloat(input.values),
            ToFloat(fixture.GetSection("input.gain").values),
            ToFloat(fixture.GetSection("input.upstream").values),
            1,
            width,
            epsilon,
            options.deviceIndex);
    if (!cudaResult.success)
    {
        std::cerr << "RMSNorm backward CUDA failure: " << cudaResult.error << "\n";
        return false;
    }

    CudaTransformerTensorResult metricContext;
    metricContext.success = true;
    metricContext.deviceIndex = cudaResult.deviceIndex;
    metricContext.deviceName = cudaResult.deviceName;
    metricContext.elapsedMilliseconds = cudaResult.elapsedMilliseconds;
    const Tolerance tolerance{5.0e-6, 5.0e-5};
    bool pass = true;
    const std::vector<std::string> gradientNames = {"grad.x", "grad.gain"};
    for (const std::string& gradientName : gradientNames)
    {
        const ComparisonResult comparison = Compare(
            cudaResult.gradients.at(gradientName),
            fixture.GetSection(gradientName).values,
            tolerance);
        PrintComparison("rmsnorm.backward." + gradientName, metricContext, comparison, tolerance);
        pass = pass && comparison.pass;
    }
    return pass;
}

bool ValidateRope(const Options& options)
{
    const TransformerGoldenFixture fixture = TransformerGoldenFixtureReader::ReadBinary(
        options.fixtureRoot / "rope.golden.bin");
    const TransformerGoldenSection& input = fixture.GetSection("input.x");
    const TransformerGoldenSection& expected = fixture.GetSection("output.y");
    const int headCount = std::stoi(fixture.GetMetadata("head_count"));
    const int position = std::stoi(fixture.GetMetadata("position"));
    const CudaTransformerTensorResult cudaResult =
        CudaDenseTransformerReference::RunRopeForward(
            ToFloat(input.values),
            headCount,
            position,
            options.deviceIndex);
    if (!cudaResult.success)
    {
        std::cerr << "RoPE CUDA failure: " << cudaResult.error << "\n";
        return false;
    }

    const Tolerance tolerance{2.0e-6, 2.0e-5};
    const ComparisonResult comparison = Compare(cudaResult.output, expected.values, tolerance);
    PrintComparison("rope.forward.output", cudaResult, comparison, tolerance);
    return comparison.pass;
}

bool ValidateRopeBackward(const Options& options)
{
    const TransformerGoldenFixture fixture = TransformerGoldenFixtureReader::ReadBinary(
        options.fixtureRoot / "rope.golden.bin");
    const int headCount = std::stoi(fixture.GetMetadata("head_count"));
    const int position = std::stoi(fixture.GetMetadata("position"));
    const CudaTransformerTensorResult cudaResult =
        CudaDenseTransformerReference::RunRopeBackward(
            ToFloat(fixture.GetSection("input.upstream").values),
            headCount,
            position,
            options.deviceIndex);
    if (!cudaResult.success)
    {
        std::cerr << "RoPE backward CUDA failure: " << cudaResult.error << "\n";
        return false;
    }

    const Tolerance tolerance{5.0e-6, 5.0e-5};
    const ComparisonResult comparison = Compare(
        cudaResult.output,
        fixture.GetSection("grad.x").values,
        tolerance);
    PrintComparison("rope.backward.grad.x", cudaResult, comparison, tolerance);
    return comparison.pass;
}

bool ValidateAttention(const Options& options)
{
    const TransformerGoldenFixture fixture = TransformerGoldenFixtureReader::ReadBinary(
        options.fixtureRoot / "attention.golden.bin");
    const TransformerGoldenSection& input = fixture.GetSection("input.x");
    const TransformerGoldenSection& expected = fixture.GetSection("output.y");
    const int sequenceLength = std::stoi(fixture.GetMetadata("sequence_length"));
    const int modelDimension = std::stoi(fixture.GetMetadata("model_dim"));
    const int headCount = std::stoi(fixture.GetMetadata("head_count"));
    const CudaTransformerTensorResult cudaResult =
        CudaDenseTransformerReference::RunAttentionForward(
            ToFloat(input.values),
            ToFloat(fixture.GetSection("input.wq").values),
            ToFloat(fixture.GetSection("input.wk").values),
            ToFloat(fixture.GetSection("input.wv").values),
            ToFloat(fixture.GetSection("input.wo").values),
            sequenceLength,
            modelDimension,
            headCount,
            options.deviceIndex,
            options.useFlashAttention);
    if (!cudaResult.success)
    {
        std::cerr << "attention CUDA failure: " << cudaResult.error << "\n";
        return false;
    }
    if (options.useFlashAttention)
    {
        const size_t expectedLseCount =
            static_cast<size_t>(sequenceLength) * headCount;
        if (cudaResult.attentionLogSumExp.size() != expectedLseCount ||
            !std::all_of(
                cudaResult.attentionLogSumExp.begin(),
                cudaResult.attentionLogSumExp.end(),
                [](float value) { return std::isfinite(value); }))
        {
            std::cerr << "FlashAttention LSE shape/finiteness validation failed\n";
            return false;
        }
        std::cout << "flash_attention_lse count=" << expectedLseCount
                  << " finite=true verdict=PASS\n";
    }

    const Tolerance tolerance{1.0e-5, 1.0e-4};
    const ComparisonResult comparison = Compare(cudaResult.output, expected.values, tolerance);
    PrintComparison("attention.forward.output", cudaResult, comparison, tolerance);
    return comparison.pass;
}

bool ValidateAttentionBackward(const Options& options)
{
    const TransformerGoldenFixture fixture = TransformerGoldenFixtureReader::ReadBinary(
        options.fixtureRoot / "attention.golden.bin");
    const int sequenceLength = std::stoi(fixture.GetMetadata("sequence_length"));
    const int modelDimension = std::stoi(fixture.GetMetadata("model_dim"));
    const int headCount = std::stoi(fixture.GetMetadata("head_count"));
    const CudaTransformerBackwardResult cudaResult =
        CudaDenseTransformerReference::RunAttentionBackward(
            ToFloat(fixture.GetSection("input.x").values),
            ToFloat(fixture.GetSection("input.wq").values),
            ToFloat(fixture.GetSection("input.wk").values),
            ToFloat(fixture.GetSection("input.wv").values),
            ToFloat(fixture.GetSection("input.wo").values),
            ToFloat(fixture.GetSection("input.upstream").values),
            sequenceLength,
            modelDimension,
            headCount,
            options.deviceIndex);
    if (!cudaResult.success)
    {
        std::cerr << "attention backward CUDA failure: " << cudaResult.error << "\n";
        return false;
    }

    CudaTransformerTensorResult metricContext;
    metricContext.success = true;
    metricContext.deviceIndex = cudaResult.deviceIndex;
    metricContext.deviceName = cudaResult.deviceName;
    metricContext.elapsedMilliseconds = cudaResult.elapsedMilliseconds;
    const Tolerance tolerance{2.0e-5, 2.0e-4};
    bool pass = true;
    const std::vector<std::string> gradientNames = {
        "grad.x",
        "grad.wq",
        "grad.wk",
        "grad.wv",
        "grad.wo"
    };
    for (const std::string& gradientName : gradientNames)
    {
        const ComparisonResult comparison = Compare(
            cudaResult.gradients.at(gradientName),
            fixture.GetSection(gradientName).values,
            tolerance);
        PrintComparison("attention.backward." + gradientName, metricContext, comparison, tolerance);
        pass = pass && comparison.pass;
    }
    return pass;
}

bool ValidateFfn(const Options& options)
{
    const TransformerGoldenFixture fixture = TransformerGoldenFixtureReader::ReadBinary(
        options.fixtureRoot / "ffn.golden.bin");
    const TransformerGoldenSection& input = fixture.GetSection("input.x");
    const TransformerGoldenSection& expected = fixture.GetSection("output.y");
    const int modelDimension = std::stoi(fixture.GetMetadata("model_dim"));
    const int ffDimension = std::stoi(fixture.GetMetadata("ff_dim"));
    const CudaTransformerTensorResult cudaResult =
        CudaDenseTransformerReference::RunFfnForward(
            ToFloat(input.values),
            ToFloat(fixture.GetSection("input.w_up").values),
            ToFloat(fixture.GetSection("input.b_up").values),
            ToFloat(fixture.GetSection("input.w_down").values),
            ToFloat(fixture.GetSection("input.b_down").values),
            modelDimension,
            ffDimension,
            options.deviceIndex);
    if (!cudaResult.success)
    {
        std::cerr << "FFN CUDA failure: " << cudaResult.error << "\n";
        return false;
    }

    const Tolerance tolerance{1.0e-5, 1.0e-4};
    const ComparisonResult comparison = Compare(cudaResult.output, expected.values, tolerance);
    PrintComparison("ffn.forward.output", cudaResult, comparison, tolerance);
    return comparison.pass;
}

bool ValidateFfnBackward(const Options& options)
{
    const TransformerGoldenFixture fixture = TransformerGoldenFixtureReader::ReadBinary(
        options.fixtureRoot / "ffn.golden.bin");
    const int modelDimension = std::stoi(fixture.GetMetadata("model_dim"));
    const int ffDimension = std::stoi(fixture.GetMetadata("ff_dim"));
    const CudaTransformerBackwardResult cudaResult =
        CudaDenseTransformerReference::RunFfnBackward(
            ToFloat(fixture.GetSection("input.x").values),
            ToFloat(fixture.GetSection("input.w_up").values),
            ToFloat(fixture.GetSection("input.b_up").values),
            ToFloat(fixture.GetSection("input.w_down").values),
            ToFloat(fixture.GetSection("input.b_down").values),
            ToFloat(fixture.GetSection("input.upstream").values),
            modelDimension,
            ffDimension,
            options.deviceIndex);
    if (!cudaResult.success)
    {
        std::cerr << "FFN backward CUDA failure: " << cudaResult.error << "\n";
        return false;
    }

    CudaTransformerTensorResult metricContext;
    metricContext.success = true;
    metricContext.deviceIndex = cudaResult.deviceIndex;
    metricContext.deviceName = cudaResult.deviceName;
    metricContext.elapsedMilliseconds = cudaResult.elapsedMilliseconds;
    const Tolerance tolerance{2.0e-5, 2.0e-4};
    bool pass = true;
    const std::vector<std::string> gradientNames = {
        "grad.x",
        "grad.w_up",
        "grad.b_up",
        "grad.w_down",
        "grad.b_down"
    };
    for (const std::string& gradientName : gradientNames)
    {
        const ComparisonResult comparison = Compare(
            cudaResult.gradients.at(gradientName),
            fixture.GetSection(gradientName).values,
            tolerance);
        PrintComparison("ffn.backward." + gradientName, metricContext, comparison, tolerance);
        pass = pass && comparison.pass;
    }
    return pass;
}

bool ValidateTiedEmbeddingOutput(const Options& options)
{
    const TransformerGoldenFixture fixture = TransformerGoldenFixtureReader::ReadBinary(
        options.fixtureRoot / "embedding_tied_output.golden.bin");
    const TransformerGoldenSection& embedding = fixture.GetSection("input.embedding");
    const TransformerGoldenSection& expected = fixture.GetSection("output.logits");
    const int vocabSize = std::stoi(fixture.GetMetadata("vocab_size"));
    const int modelDimension = std::stoi(fixture.GetMetadata("model_dim"));
    const int inputToken = std::stoi(fixture.GetMetadata("input_token"));
    const CudaTransformerTensorResult cudaResult =
        CudaDenseTransformerReference::RunTiedEmbeddingOutputForward(
            ToFloat(embedding.values),
            vocabSize,
            modelDimension,
            inputToken,
            options.deviceIndex);
    if (!cudaResult.success)
    {
        std::cerr << "tied-embedding output CUDA failure: " << cudaResult.error << "\n";
        return false;
    }

    const Tolerance tolerance{1.0e-5, 1.0e-4};
    const ComparisonResult comparison = Compare(cudaResult.output, expected.values, tolerance);
    PrintComparison("tied_embedding.forward.logits", cudaResult, comparison, tolerance);
    return comparison.pass;
}

bool ValidateTiedEmbeddingOutputBackward(const Options& options)
{
    const TransformerGoldenFixture fixture = TransformerGoldenFixtureReader::ReadBinary(
        options.fixtureRoot / "embedding_tied_output.golden.bin");
    const TransformerGoldenSection& embedding = fixture.GetSection("input.embedding");
    const int vocabSize = std::stoi(fixture.GetMetadata("vocab_size"));
    const int modelDimension = std::stoi(fixture.GetMetadata("model_dim"));
    const int inputToken = std::stoi(fixture.GetMetadata("input_token"));
    const int targetToken = std::stoi(fixture.GetMetadata("target_token"));
    const CudaTransformerBackwardResult cudaResult =
        CudaDenseTransformerReference::RunTiedEmbeddingOutputBackward(
            ToFloat(embedding.values),
            vocabSize,
            modelDimension,
            inputToken,
            targetToken,
            options.deviceIndex);
    if (!cudaResult.success)
    {
        std::cerr << "tied-embedding backward CUDA failure: " << cudaResult.error << "\n";
        return false;
    }

    CudaTransformerTensorResult metricContext;
    metricContext.success = true;
    metricContext.deviceIndex = cudaResult.deviceIndex;
    metricContext.deviceName = cudaResult.deviceName;
    metricContext.elapsedMilliseconds = cudaResult.elapsedMilliseconds;
    const Tolerance tolerance{2.0e-5, 2.0e-4};
    bool pass = true;
    const std::vector<std::string> gradientNames = {
        "grad.hidden",
        "grad.output_embedding",
        "grad.embedding"
    };
    for (const std::string& gradientName : gradientNames)
    {
        const ComparisonResult comparison = Compare(
            cudaResult.gradients.at(gradientName),
            fixture.GetSection(gradientName).values,
            tolerance);
        PrintComparison("tied_embedding.backward." + gradientName, metricContext, comparison, tolerance);
        pass = pass && comparison.pass;
    }
    return pass;
}

bool ValidateCrossEntropy(const Options& options)
{
    const TransformerGoldenFixture fixture = TransformerGoldenFixtureReader::ReadBinary(
        options.fixtureRoot / "cross_entropy.golden.bin");
    const TransformerGoldenSection& logits = fixture.GetSection("input.logits");
    const TransformerGoldenSection& expected = fixture.GetSection("output.loss");
    const int targetToken = std::stoi(fixture.GetMetadata("target"));
    const CudaTransformerTensorResult cudaResult =
        CudaDenseTransformerReference::RunCrossEntropyForward(
            ToFloat(logits.values),
            targetToken,
            options.deviceIndex);
    if (!cudaResult.success)
    {
        std::cerr << "cross-entropy CUDA failure: " << cudaResult.error << "\n";
        return false;
    }

    const Tolerance tolerance{1.0e-5, 1.0e-4};
    const ComparisonResult comparison = Compare(cudaResult.output, expected.values, tolerance);
    PrintComparison("cross_entropy.forward.loss", cudaResult, comparison, tolerance);
    return comparison.pass;
}

bool ValidateCrossEntropyBackward(const Options& options)
{
    const TransformerGoldenFixture fixture = TransformerGoldenFixtureReader::ReadBinary(
        options.fixtureRoot / "cross_entropy.golden.bin");
    const TransformerGoldenSection& logits = fixture.GetSection("input.logits");
    const TransformerGoldenSection& expected = fixture.GetSection("grad.logits");
    const int targetToken = std::stoi(fixture.GetMetadata("target"));
    const CudaTransformerTensorResult cudaResult =
        CudaDenseTransformerReference::RunCrossEntropyBackward(
            ToFloat(logits.values),
            targetToken,
            options.deviceIndex);
    if (!cudaResult.success)
    {
        std::cerr << "cross-entropy backward CUDA failure: " << cudaResult.error << "\n";
        return false;
    }

    const Tolerance tolerance{2.0e-5, 2.0e-4};
    const ComparisonResult comparison = Compare(cudaResult.output, expected.values, tolerance);
    PrintComparison("cross_entropy.backward.grad_logits", cudaResult, comparison, tolerance);
    return comparison.pass;
}

CudaDenseTransformerModel LoadWholeModel(const TransformerGoldenFixture& fixture)
{
    CudaDenseTransformerModel model;
    model.vocabSize = std::stoi(fixture.GetMetadata("vocab_size"));
    model.modelDimension = std::stoi(fixture.GetMetadata("model_dim"));
    model.layerCount = std::stoi(fixture.GetMetadata("layers"));
    model.ffDimension = std::stoi(fixture.GetMetadata("ff_dim"));
    model.headCount = std::stoi(fixture.GetMetadata("heads"));
    model.rmsNormEpsilon = std::stof(fixture.GetMetadata("rms_norm_epsilon"));
    model.tokenEmbedding = ToFloat(fixture.GetSection("input.embedding").values);
    model.finalNormGain = ToFloat(fixture.GetSection("input.final_norm_gain").values);
    model.layers.resize(static_cast<size_t>(model.layerCount));
    for (int layerIndex = 0; layerIndex < model.layerCount; ++layerIndex)
    {
        const std::string prefix = "input.layer" + std::to_string(layerIndex) + ".";
        CudaDenseTransformerLayer& layer = model.layers[static_cast<size_t>(layerIndex)];
        layer.attentionNormGain = ToFloat(fixture.GetSection(prefix + "attention_norm_gain").values);
        layer.wq = ToFloat(fixture.GetSection(prefix + "wq").values);
        layer.wk = ToFloat(fixture.GetSection(prefix + "wk").values);
        layer.wv = ToFloat(fixture.GetSection(prefix + "wv").values);
        layer.wo = ToFloat(fixture.GetSection(prefix + "wo").values);
        layer.ffnNormGain = ToFloat(fixture.GetSection(prefix + "ffn_norm_gain").values);
        layer.wUp = ToFloat(fixture.GetSection(prefix + "w_up").values);
        layer.bUp = ToFloat(fixture.GetSection(prefix + "b_up").values);
        layer.wDown = ToFloat(fixture.GetSection(prefix + "w_down").values);
        layer.bDown = ToFloat(fixture.GetSection(prefix + "b_down").values);
    }
    return model;
}

DenseTransformerModel LoadWholeCpuModel(const TransformerGoldenFixture& fixture)
{
    DenseTransformerModel model;
    model.config.vocabSize = std::stoi(fixture.GetMetadata("vocab_size"));
    model.config.contextLength = std::stoi(fixture.GetMetadata("context_tokens"));
    model.config.modelDim = std::stoi(fixture.GetMetadata("model_dim"));
    model.config.layerCount = std::stoi(fixture.GetMetadata("layers"));
    model.config.ffDim = std::stoi(fixture.GetMetadata("ff_dim"));
    model.config.headCount = std::stoi(fixture.GetMetadata("heads"));
    model.config.rmsNormEpsilon = std::stod(fixture.GetMetadata("rms_norm_epsilon"));
    model.tokenEmbedding = fixture.GetSection("input.embedding").values;
    model.finalNormGain = fixture.GetSection("input.final_norm_gain").values;
    model.layers.resize(static_cast<size_t>(model.config.layerCount));
    for (int layerIndex = 0; layerIndex < model.config.layerCount; ++layerIndex)
    {
        const std::string prefix = "input.layer" + std::to_string(layerIndex) + ".";
        DenseTransformerLayerValues& layer = model.layers[static_cast<size_t>(layerIndex)];
        layer.attentionNormGain = fixture.GetSection(prefix + "attention_norm_gain").values;
        layer.wq = fixture.GetSection(prefix + "wq").values;
        layer.wk = fixture.GetSection(prefix + "wk").values;
        layer.wv = fixture.GetSection(prefix + "wv").values;
        layer.wo = fixture.GetSection(prefix + "wo").values;
        layer.ffnNormGain = fixture.GetSection(prefix + "ffn_norm_gain").values;
        layer.wUp = fixture.GetSection(prefix + "w_up").values;
        layer.bUp = fixture.GetSection(prefix + "b_up").values;
        layer.wDown = fixture.GetSection(prefix + "w_down").values;
        layer.bDown = fixture.GetSection(prefix + "b_down").values;
    }
    return model;
}

std::map<std::string, std::vector<double>> MapWholeCpuGradients(
    const DenseTransformerGradients& gradients)
{
    std::map<std::string, std::vector<double>> mapped;
    mapped["grad.embedding"] = gradients.tokenEmbedding;
    mapped["grad.final_norm_gain"] = gradients.finalNormGain;
    for (size_t layerIndex = 0; layerIndex < gradients.layers.size(); ++layerIndex)
    {
        const std::string prefix = "grad.layer" + std::to_string(layerIndex) + ".";
        const DenseTransformerLayerValues& layer = gradients.layers[layerIndex];
        mapped[prefix + "attention_norm_gain"] = layer.attentionNormGain;
        mapped[prefix + "wq"] = layer.wq;
        mapped[prefix + "wk"] = layer.wk;
        mapped[prefix + "wv"] = layer.wv;
        mapped[prefix + "wo"] = layer.wo;
        mapped[prefix + "ffn_norm_gain"] = layer.ffnNormGain;
        mapped[prefix + "w_up"] = layer.wUp;
        mapped[prefix + "b_up"] = layer.bUp;
        mapped[prefix + "w_down"] = layer.wDown;
        mapped[prefix + "b_down"] = layer.bDown;
    }
    return mapped;
}

std::vector<std::string> WholeGradientNames(int layerCount)
{
    std::vector<std::string> names = {"grad.final_norm_gain"};
    for (int layerIndex = layerCount - 1; layerIndex >= 0; --layerIndex)
    {
        const std::string prefix = "grad.layer" + std::to_string(layerIndex) + ".";
        names.push_back(prefix + "ffn_norm_gain");
        names.push_back(prefix + "w_up");
        names.push_back(prefix + "b_up");
        names.push_back(prefix + "w_down");
        names.push_back(prefix + "b_down");
        names.push_back(prefix + "attention_norm_gain");
        names.push_back(prefix + "wq");
        names.push_back(prefix + "wk");
        names.push_back(prefix + "wv");
        names.push_back(prefix + "wo");
    }
    names.push_back("grad.embedding");
    return names;
}

bool ValidateWholeModelForward(const Options& options)
{
    const TransformerGoldenFixture fixture = TransformerGoldenFixtureReader::ReadBinary(
        options.fixtureRoot / "whole_model_tiny.golden.bin");
    const TransformerGoldenSection& tokenSection = fixture.GetSection("input.tokens");
    std::vector<int> tokens(tokenSection.values.size(), 0);
    for (size_t index = 0; index < tokenSection.values.size(); ++index)
    {
        tokens[index] = static_cast<int>(tokenSection.values[index]);
    }
    const CudaDenseTransformerModel model = LoadWholeModel(fixture);
    const CudaWholeModelForwardResult cudaResult =
        CudaDenseTransformerReference::RunWholeModelForward(
            model,
            tokens,
            options.deviceIndex,
            options.useFlashAttention);
    if (!cudaResult.success)
    {
        std::cerr << "whole-model CUDA failure: " << cudaResult.error << "\n";
        return false;
    }
    if (options.useFlashAttention)
    {
        const size_t expectedLseCount = tokens.size() *
            static_cast<size_t>(model.headCount);
        for (int layerIndex = 0; layerIndex < model.layerCount; ++layerIndex)
        {
            const std::string traceName =
                "trace.layer" + std::to_string(layerIndex) + ".attention_lse";
            const std::map<std::string, std::vector<float>>::const_iterator lse =
                cudaResult.traces.find(traceName);
            if (lse == cudaResult.traces.end() ||
                lse->second.size() != expectedLseCount ||
                !std::all_of(
                    lse->second.begin(),
                    lse->second.end(),
                    [](float value) { return std::isfinite(value); }))
            {
                std::cerr << "whole-model FlashAttention LSE validation failed: "
                          << traceName << "\n";
                return false;
            }
        }
        std::cout << "whole_model_flash_attention_lse layers=" << model.layerCount
                  << " values_per_layer=" << expectedLseCount
                  << " finite=true verdict=PASS\n";
    }

    const Tolerance tolerance{2.0e-5, 2.0e-4};
    bool pass = true;
    const std::vector<std::string> traceNames = {
        "trace.embedding_residual",
        "trace.layer0.attention_norm",
        "trace.layer0.attention_delta",
        "trace.layer0.post_attention_residual",
        "trace.layer0.ffn_norm",
        "trace.layer0.ffn_delta",
        "trace.layer0.post_ffn_residual",
        "trace.layer1.attention_norm",
        "trace.layer1.attention_delta",
        "trace.layer1.post_attention_residual",
        "trace.layer1.ffn_norm",
        "trace.layer1.ffn_delta",
        "trace.layer1.post_ffn_residual",
        "trace.final_norm",
        "trace.logits",
        "trace.token_losses",
        "output.loss"
    };
    CudaTransformerTensorResult metricContext;
    metricContext.success = true;
    metricContext.deviceIndex = cudaResult.deviceIndex;
    metricContext.deviceName = cudaResult.deviceName;
    metricContext.elapsedMilliseconds = cudaResult.elapsedMilliseconds;
    for (const std::string& traceName : traceNames)
    {
        const std::map<std::string, std::vector<float>>::const_iterator actual =
            cudaResult.traces.find(traceName);
        if (actual == cudaResult.traces.end())
        {
            throw std::runtime_error("whole-model result missing trace: " + traceName);
        }
        const ComparisonResult comparison = Compare(
            actual->second,
            fixture.GetSection(traceName).values,
            tolerance);
        PrintComparison("whole_forward." + traceName, metricContext, comparison, tolerance);
        pass = pass && comparison.pass;
        if (!comparison.pass)
        {
            std::cerr << "EARLIEST_DIVERGENCE_CANDIDATE=" << traceName << "\n";
            break;
        }
    }
    return pass;
}

bool ValidateWholeModelBackward(const Options& options)
{
    const TransformerGoldenFixture fixture = TransformerGoldenFixtureReader::ReadBinary(
        options.fixtureRoot / "whole_model_tiny.golden.bin");
    const TransformerGoldenSection& tokenSection = fixture.GetSection("input.tokens");
    std::vector<int> tokens(tokenSection.values.size(), 0);
    for (size_t index = 0; index < tokenSection.values.size(); ++index)
    {
        tokens[index] = static_cast<int>(tokenSection.values[index]);
    }

    const CudaDenseTransformerModel cudaModel = LoadWholeModel(fixture);
    const CudaTransformerBackwardResult cudaResult =
        CudaDenseTransformerReference::RunWholeModelBackward(
            cudaModel,
            tokens,
            options.deviceIndex,
            options.useFlashAttention);
    if (!cudaResult.success)
    {
        std::cerr << "whole-model backward CUDA failure: " << cudaResult.error << "\n";
        return false;
    }
    const DenseTransformerModel cpuModel = LoadWholeCpuModel(fixture);
    const DenseTransformerResult cpuResult =
        DenseTransformerReference::ForwardBackward(cpuModel, tokens);
    const std::map<std::string, std::vector<double>> cpuGradients =
        MapWholeCpuGradients(cpuResult.gradients);

    CudaTransformerTensorResult metricContext;
    metricContext.success = true;
    metricContext.deviceIndex = cudaResult.deviceIndex;
    metricContext.deviceName = cudaResult.deviceName;
    metricContext.elapsedMilliseconds = cudaResult.elapsedMilliseconds;
    const Tolerance tolerance{5.0e-5, 5.0e-4};
    const std::vector<std::string> gradientNames = WholeGradientNames(cudaModel.layerCount);
    bool fixturePass = true;
    for (const std::string& gradientName : gradientNames)
    {
        const ComparisonResult comparison = Compare(
            cudaResult.gradients.at(gradientName),
            fixture.GetSection(gradientName).values,
            tolerance);
        PrintComparison(
            "whole_backward.fixture." + gradientName,
            metricContext,
            comparison,
            tolerance);
        fixturePass = fixturePass && comparison.pass;
        if (!comparison.pass)
        {
            std::cerr << "EARLIEST_GRADIENT_DIVERGENCE_CANDIDATE="
                      << gradientName << "\n";
            break;
        }
    }
    if (!fixturePass)
    {
        return false;
    }

    bool cpuPass = true;
    for (const std::string& gradientName : gradientNames)
    {
        const ComparisonResult comparison = Compare(
            cudaResult.gradients.at(gradientName),
            cpuGradients.at(gradientName),
            tolerance);
        PrintComparison(
            "whole_gradcheck.cpu_fp64." + gradientName,
            metricContext,
            comparison,
            tolerance);
        cpuPass = cpuPass && comparison.pass;
        if (!comparison.pass)
        {
            std::cerr << "EARLIEST_CPU_GRADCHECK_DIVERGENCE_CANDIDATE="
                      << gradientName << "\n";
            break;
        }
    }
    std::cout << "WHOLE_MODEL_GPU_VS_CPU_GRADCHECK: "
              << (cpuPass ? "PASS" : "FAIL") << "\n";
    return cpuPass;
}

} // namespace

int main(int argc, char** argv)
{
    try
    {
        const Options options = ParseOptions(argc, argv);
        ValidationLog validationLog(options.logFile);
        std::cout << std::scientific << std::setprecision(9);
        ConfirmDeviceIdentity(options.deviceIndex);
        std::cout << "transformer_phase2_cuda_validation"
                  << " component=" << options.component
                  << " device=" << options.deviceIndex
                  << " fixture_root=" << options.fixtureRoot.string()
                  << " log_file=" << options.logFile.string()
                  << " precision=fp32"
                  << " oracle=fp64_binary_v2"
                  << " relative_signal_floor=" << RELATIVE_SIGNAL_FLOOR
                  << "\n";

        bool pass = false;
        if (options.component == "rmsnorm")
        {
            pass = ValidateRmsNorm(options);
        }
        else if (options.component == "rmsnorm_backward")
        {
            pass = ValidateRmsNormBackward(options);
        }
        else if (options.component == "rope")
        {
            pass = ValidateRope(options);
        }
        else if (options.component == "rope_backward")
        {
            pass = ValidateRopeBackward(options);
        }
        else if (options.component == "attention")
        {
            pass = ValidateAttention(options);
        }
        else if (options.component == "attention_backward")
        {
            pass = ValidateAttentionBackward(options);
        }
        else if (options.component == "ffn")
        {
            pass = ValidateFfn(options);
        }
        else if (options.component == "ffn_backward")
        {
            pass = ValidateFfnBackward(options);
        }
        else if (options.component == "tied_embedding")
        {
            pass = ValidateTiedEmbeddingOutput(options);
        }
        else if (options.component == "tied_embedding_backward")
        {
            pass = ValidateTiedEmbeddingOutputBackward(options);
        }
        else if (options.component == "cross_entropy")
        {
            pass = ValidateCrossEntropy(options);
        }
        else if (options.component == "cross_entropy_backward")
        {
            pass = ValidateCrossEntropyBackward(options);
        }
        else if (options.component == "whole_forward")
        {
            pass = ValidateWholeModelForward(options);
        }
        else if (options.component == "whole_backward")
        {
            pass = ValidateWholeModelBackward(options);
        }
        else
        {
            throw std::runtime_error("unsupported component: " + options.component);
        }

        std::cout << "VERDICT: " << (pass ? "PASS" : "FAIL") << "\n";
        return pass ? 0 : 1;
    }
    catch (const std::exception& exception)
    {
        std::cerr << "FAIL: " << exception.what() << "\n";
        return 1;
    }
}
