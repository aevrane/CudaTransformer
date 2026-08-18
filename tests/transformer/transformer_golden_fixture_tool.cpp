#include "slm/transformer/DenseTransformerReference.h"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{

using Mina::Slm::Transformer::DenseTransformerAttentionResult;
using Mina::Slm::Transformer::DenseTransformerConfig;
using Mina::Slm::Transformer::DenseTransformerCrossEntropyResult;
using Mina::Slm::Transformer::DenseTransformerEmbeddingTiedOutputResult;
using Mina::Slm::Transformer::DenseTransformerFfnResult;
using Mina::Slm::Transformer::DenseTransformerLayerValues;
using Mina::Slm::Transformer::DenseTransformerModel;
using Mina::Slm::Transformer::DenseTransformerReference;
using Mina::Slm::Transformer::DenseTransformerResult;
using Mina::Slm::Transformer::DenseTransformerRmsNormResult;
using Mina::Slm::Transformer::DenseTransformerRopeResult;

constexpr char kTextMagic[] = "MINA_TRANSFORMER_GOLDEN_TEXT_V2";
constexpr char kBinaryMagic[] = "MINA_TRANSFORMER_GOLDEN_BIN_V2";
constexpr uint32_t kBinaryVersion = 2;

struct Section
{
    std::vector<uint64_t> shape;
    std::vector<double> values;
};

struct Fixture
{
    std::string name;
    std::map<std::string, std::string> metadata;
    std::map<std::string, Section> sections;
};

void AddPhase2TargetMetadata(Fixture& fixture)
{
    const DenseTransformerConfig targetConfig = DenseTransformerReference::MakeTargetConfig();
    fixture.metadata["oracle_target"] = "transformer_phase2_stage_a_dense";
    fixture.metadata["target_vocab_size"] = std::to_string(targetConfig.vocabSize);
    fixture.metadata["target_context_length"] = std::to_string(targetConfig.contextLength);
    fixture.metadata["target_model_dim"] = std::to_string(targetConfig.modelDim);
    fixture.metadata["target_layers"] = std::to_string(targetConfig.layerCount);
    fixture.metadata["target_ff_dim"] = std::to_string(targetConfig.ffDim);
    fixture.metadata["target_heads"] = std::to_string(targetConfig.headCount);
    fixture.metadata["target_tied_embeddings"] = "true";
    fixture.metadata["target_position_encoding"] = "rope";
    fixture.metadata["target_norm"] = "pre_norm_rmsnorm";
    fixture.metadata["target_activation"] = "exact_erf_gelu";
    fixture.metadata["value_type"] = "ieee754_binary64";
}

std::vector<double> Sequence(size_t count, double scale, int modulus, int offset)
{
    std::vector<double> values(count, 0.0);
    for (size_t i = 0; i < count; ++i)
    {
        values[i] = scale * static_cast<double>(static_cast<int>(i % static_cast<size_t>(modulus)) - offset);
    }
    return values;
}

std::vector<double> Upstream(size_t count)
{
    std::vector<double> values(count, 0.0);
    for (size_t i = 0; i < count; ++i)
    {
        values[i] = 0.01 * static_cast<double>(static_cast<int>((i * 3) % 11) - 5);
    }
    return values;
}

uint64_t ShapeCount(const std::vector<uint64_t>& shape)
{
    uint64_t count = 1;
    for (uint64_t dim : shape)
    {
        count *= dim;
    }
    return count;
}

void AddSection(Fixture& fixture, const std::string& name, std::vector<uint64_t> shape, std::vector<double> values)
{
    if (ShapeCount(shape) != values.size())
    {
        throw std::runtime_error("shape/value mismatch for section " + name);
    }
    fixture.sections[name] = Section{std::move(shape), std::move(values)};
}

void AddScalarSection(Fixture& fixture, const std::string& name, double value)
{
    AddSection(fixture, name, {}, {value});
}

void WriteU32(std::ofstream& out, uint32_t value)
{
    out.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

void WriteU64(std::ofstream& out, uint64_t value)
{
    out.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

uint32_t ReadU32(std::ifstream& in)
{
    uint32_t value = 0;
    in.read(reinterpret_cast<char*>(&value), sizeof(value));
    if (!in) throw std::runtime_error("truncated binary fixture");
    return value;
}

uint64_t ReadU64(std::ifstream& in)
{
    uint64_t value = 0;
    in.read(reinterpret_cast<char*>(&value), sizeof(value));
    if (!in) throw std::runtime_error("truncated binary fixture");
    return value;
}

void WriteString(std::ofstream& out, const std::string& value)
{
    WriteU64(out, static_cast<uint64_t>(value.size()));
    out.write(value.data(), static_cast<std::streamsize>(value.size()));
}

std::string ReadString(std::ifstream& in)
{
    const uint64_t length = ReadU64(in);
    if (length > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()))
    {
        throw std::runtime_error("binary fixture string too large");
    }
    std::string value(static_cast<size_t>(length), '\0');
    in.read(value.data(), static_cast<std::streamsize>(value.size()));
    if (!in) throw std::runtime_error("truncated binary fixture string");
    return value;
}

void WriteBinaryFixture(const std::filesystem::path& path, const Fixture& fixture)
{
    std::ofstream out(path, std::ios::binary);
    if (!out)
    {
        throw std::runtime_error("failed to write binary fixture: " + path.string());
    }

    WriteString(out, kBinaryMagic);
    WriteU32(out, kBinaryVersion);
    WriteString(out, fixture.name);
    WriteU64(out, static_cast<uint64_t>(fixture.metadata.size()));
    for (const std::pair<const std::string, std::string>& item : fixture.metadata)
    {
        WriteString(out, item.first);
        WriteString(out, item.second);
    }
    WriteU64(out, static_cast<uint64_t>(fixture.sections.size()));
    for (const std::pair<const std::string, Section>& section : fixture.sections)
    {
        WriteString(out, section.first);
        WriteU64(out, static_cast<uint64_t>(section.second.shape.size()));
        for (uint64_t dim : section.second.shape)
        {
            WriteU64(out, dim);
        }
        WriteU64(out, static_cast<uint64_t>(section.second.values.size()));
        out.write(reinterpret_cast<const char*>(section.second.values.data()),
            static_cast<std::streamsize>(section.second.values.size() * sizeof(double)));
    }
}

Fixture ReadBinaryFixture(const std::filesystem::path& path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in)
    {
        throw std::runtime_error("failed to read binary fixture: " + path.string());
    }

    const std::string magic = ReadString(in);
    if (magic != kBinaryMagic)
    {
        throw std::runtime_error("bad binary fixture magic: " + path.string());
    }
    const uint32_t version = ReadU32(in);
    if (version != kBinaryVersion)
    {
        throw std::runtime_error("bad binary fixture version: " + path.string());
    }

    Fixture fixture;
    fixture.name = ReadString(in);
    const uint64_t metadataCount = ReadU64(in);
    for (uint64_t i = 0; i < metadataCount; ++i)
    {
        const std::string key = ReadString(in);
        const std::string value = ReadString(in);
        fixture.metadata[key] = value;
    }
    const uint64_t sectionCount = ReadU64(in);
    for (uint64_t i = 0; i < sectionCount; ++i)
    {
        const std::string name = ReadString(in);
        const uint64_t rank = ReadU64(in);
        std::vector<uint64_t> shape(static_cast<size_t>(rank));
        for (uint64_t d = 0; d < rank; ++d)
        {
            shape[static_cast<size_t>(d)] = ReadU64(in);
        }
        const uint64_t count = ReadU64(in);
        if (ShapeCount(shape) != count)
        {
            throw std::runtime_error("binary fixture shape/count mismatch in " + name);
        }
        std::vector<double> values(static_cast<size_t>(count), 0.0);
        in.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(values.size() * sizeof(double)));
        if (!in) throw std::runtime_error("truncated binary fixture values");
        fixture.sections[name] = Section{std::move(shape), std::move(values)};
    }
    return fixture;
}

void WriteTextFixture(const std::filesystem::path& path, const Fixture& fixture)
{
    std::ofstream out(path);
    if (!out)
    {
        throw std::runtime_error("failed to write text fixture: " + path.string());
    }

    out << kTextMagic << "\n";
    out << "fixture " << fixture.name << "\n";
    for (const std::pair<const std::string, std::string>& item : fixture.metadata)
    {
        out << "meta " << item.first << " " << item.second << "\n";
    }
    out << std::setprecision(17);
    for (const std::pair<const std::string, Section>& section : fixture.sections)
    {
        out << "section " << section.first << " " << section.second.shape.size();
        for (uint64_t dim : section.second.shape)
        {
            out << " " << dim;
        }
        out << " " << section.second.values.size() << "\n";
        for (double value : section.second.values)
        {
            out << value << "\n";
        }
    }
    out << "end\n";
}

Fixture ReadTextFixture(const std::filesystem::path& path)
{
    std::ifstream in(path);
    if (!in)
    {
        throw std::runtime_error("failed to read text fixture: " + path.string());
    }

    std::string magic;
    in >> magic;
    if (magic != kTextMagic)
    {
        throw std::runtime_error("bad text fixture magic: " + path.string());
    }

    Fixture fixture;
    std::string tag;
    while (in >> tag)
    {
        if (tag == "fixture")
        {
            in >> fixture.name;
        }
        else if (tag == "meta")
        {
            std::string key;
            std::string value;
            in >> key >> value;
            fixture.metadata[key] = value;
        }
        else if (tag == "section")
        {
            std::string name;
            uint64_t rank = 0;
            in >> name >> rank;
            std::vector<uint64_t> shape(static_cast<size_t>(rank), 0);
            for (uint64_t i = 0; i < rank; ++i)
            {
                in >> shape[static_cast<size_t>(i)];
            }
            uint64_t count = 0;
            in >> count;
            if (ShapeCount(shape) != count)
            {
                throw std::runtime_error("text fixture shape/count mismatch in " + name);
            }
            std::vector<double> values(static_cast<size_t>(count), 0.0);
            for (uint64_t i = 0; i < count; ++i)
            {
                in >> values[static_cast<size_t>(i)];
            }
            fixture.sections[name] = Section{std::move(shape), std::move(values)};
        }
        else if (tag == "end")
        {
            break;
        }
        else
        {
            throw std::runtime_error("unknown text fixture tag: " + tag);
        }
    }
    return fixture;
}

void RequireClose(const std::vector<double>& actual, const std::vector<double>& expected, const std::string& label)
{
    if (actual.size() != expected.size())
    {
        throw std::runtime_error(label + " size mismatch");
    }
    for (size_t i = 0; i < actual.size(); ++i)
    {
        const double absError = std::abs(actual[i] - expected[i]);
        const double relError = absError / std::max(1.0e-12, std::abs(actual[i]) + std::abs(expected[i]));
        if (absError > 1.0e-9 && relError > 1.0e-9)
        {
            throw std::runtime_error(label + " mismatch at index " + std::to_string(i));
        }
    }
}

void RequireFixtureValuesClose(const Fixture& actual, const Fixture& expected, const std::string& label)
{
    if (actual.name != expected.name)
    {
        throw std::runtime_error(label + " fixture name mismatch");
    }
    for (const std::pair<const std::string, Section>& section : expected.sections)
    {
        const std::map<std::string, Section>::const_iterator it = actual.sections.find(section.first);
        if (it == actual.sections.end())
        {
            throw std::runtime_error(label + " missing section " + section.first);
        }
        if (it->second.shape != section.second.shape)
        {
            throw std::runtime_error(label + " shape mismatch in " + section.first);
        }
        RequireClose(it->second.values, section.second.values, label + "." + section.first);
    }
    for (const std::pair<const std::string, Section>& section : actual.sections)
    {
        if (expected.sections.find(section.first) == expected.sections.end())
        {
            throw std::runtime_error(label + " extra section " + section.first);
        }
    }
}

void RequireFixtureExact(const Fixture& actual, const Fixture& expected, const std::string& label)
{
    if (actual.name != expected.name || actual.metadata != expected.metadata)
    {
        throw std::runtime_error(label + " metadata mismatch");
    }
    if (actual.sections.size() != expected.sections.size())
    {
        throw std::runtime_error(label + " section count mismatch");
    }
    for (const std::pair<const std::string, Section>& section : expected.sections)
    {
        const std::map<std::string, Section>::const_iterator it = actual.sections.find(section.first);
        if (it == actual.sections.end())
        {
            throw std::runtime_error(label + " missing section " + section.first);
        }
        if (it->second.shape != section.second.shape)
        {
            throw std::runtime_error(label + " shape mismatch in " + section.first);
        }
        if (it->second.values.size() != section.second.values.size())
        {
            throw std::runtime_error(label + " value count mismatch in " + section.first);
        }
        for (size_t i = 0; i < section.second.values.size(); ++i)
        {
            if (it->second.values[i] != section.second.values[i])
            {
                throw std::runtime_error(label + " exact value mismatch in " + section.first + " at index " + std::to_string(i));
            }
        }
    }
}

std::vector<double> Flatten(const std::vector<std::vector<double>>& matrix)
{
    std::vector<double> flat;
    for (const std::vector<double>& row : matrix)
    {
        flat.insert(flat.end(), row.begin(), row.end());
    }
    return flat;
}

std::vector<double> MatVecDouble(const std::vector<double>& x, const std::vector<double>& weights, int outDim)
{
    const int inDim = static_cast<int>(x.size());
    std::vector<double> out(static_cast<size_t>(outDim), 0.0);
    for (int i = 0; i < inDim; ++i)
    {
        for (int o = 0; o < outDim; ++o)
        {
            out[static_cast<size_t>(o)] += x[static_cast<size_t>(i)] * weights[static_cast<size_t>(i * outDim + o)];
        }
    }
    return out;
}

std::vector<double> RmsNormDouble(const std::vector<double>& x, const std::vector<double>& gain, double epsilon)
{
    double sumSquares = 0.0;
    for (double value : x)
    {
        sumSquares += value * value;
    }
    const double denom = std::sqrt(sumSquares / static_cast<double>(x.size()) + epsilon);
    std::vector<double> out(x.size(), 0.0);
    for (size_t i = 0; i < x.size(); ++i)
    {
        out[i] = (x[i] / denom) * gain[i];
    }
    return out;
}

double GeluDouble(double x)
{
    return x * 0.5 * (1.0 + std::erf(x / std::sqrt(2.0)));
}

void AddLayerInputs(Fixture& fixture, const DenseTransformerLayerValues& layer, size_t layerIndex, int modelDim, int ffDim)
{
    const std::string prefix = "input.layer" + std::to_string(layerIndex) + ".";
    AddSection(fixture, prefix + "attention_norm_gain", {static_cast<uint64_t>(modelDim)}, layer.attentionNormGain);
    AddSection(fixture, prefix + "wq", {static_cast<uint64_t>(modelDim), static_cast<uint64_t>(modelDim)}, layer.wq);
    AddSection(fixture, prefix + "wk", {static_cast<uint64_t>(modelDim), static_cast<uint64_t>(modelDim)}, layer.wk);
    AddSection(fixture, prefix + "wv", {static_cast<uint64_t>(modelDim), static_cast<uint64_t>(modelDim)}, layer.wv);
    AddSection(fixture, prefix + "wo", {static_cast<uint64_t>(modelDim), static_cast<uint64_t>(modelDim)}, layer.wo);
    AddSection(fixture, prefix + "ffn_norm_gain", {static_cast<uint64_t>(modelDim)}, layer.ffnNormGain);
    AddSection(fixture, prefix + "w_up", {static_cast<uint64_t>(modelDim), static_cast<uint64_t>(ffDim)}, layer.wUp);
    AddSection(fixture, prefix + "b_up", {static_cast<uint64_t>(ffDim)}, layer.bUp);
    AddSection(fixture, prefix + "w_down", {static_cast<uint64_t>(ffDim), static_cast<uint64_t>(modelDim)}, layer.wDown);
    AddSection(fixture, prefix + "b_down", {static_cast<uint64_t>(modelDim)}, layer.bDown);
}

void AddLayerGradients(Fixture& fixture, const DenseTransformerLayerValues& layer, size_t layerIndex, int modelDim, int ffDim)
{
    const std::string prefix = "grad.layer" + std::to_string(layerIndex) + ".";
    AddSection(fixture, prefix + "attention_norm_gain", {static_cast<uint64_t>(modelDim)}, layer.attentionNormGain);
    AddSection(fixture, prefix + "wq", {static_cast<uint64_t>(modelDim), static_cast<uint64_t>(modelDim)}, layer.wq);
    AddSection(fixture, prefix + "wk", {static_cast<uint64_t>(modelDim), static_cast<uint64_t>(modelDim)}, layer.wk);
    AddSection(fixture, prefix + "wv", {static_cast<uint64_t>(modelDim), static_cast<uint64_t>(modelDim)}, layer.wv);
    AddSection(fixture, prefix + "wo", {static_cast<uint64_t>(modelDim), static_cast<uint64_t>(modelDim)}, layer.wo);
    AddSection(fixture, prefix + "ffn_norm_gain", {static_cast<uint64_t>(modelDim)}, layer.ffnNormGain);
    AddSection(fixture, prefix + "w_up", {static_cast<uint64_t>(modelDim), static_cast<uint64_t>(ffDim)}, layer.wUp);
    AddSection(fixture, prefix + "b_up", {static_cast<uint64_t>(ffDim)}, layer.bUp);
    AddSection(fixture, prefix + "w_down", {static_cast<uint64_t>(ffDim), static_cast<uint64_t>(modelDim)}, layer.wDown);
    AddSection(fixture, prefix + "b_down", {static_cast<uint64_t>(modelDim)}, layer.bDown);
}

double AddWholeModelTrace(Fixture& fixture, const DenseTransformerModel& model, const std::vector<int>& tokens)
{
    const DenseTransformerConfig& cfg = model.config;
    std::vector<std::vector<double>> x(tokens.size(), std::vector<double>(static_cast<size_t>(cfg.modelDim), 0.0));
    for (size_t t = 0; t < tokens.size(); ++t)
    {
        for (int d = 0; d < cfg.modelDim; ++d)
        {
            x[t][static_cast<size_t>(d)] = model.tokenEmbedding[static_cast<size_t>(tokens[t] * cfg.modelDim + d)];
        }
    }
    AddSection(fixture, "trace.embedding_residual", {static_cast<uint64_t>(tokens.size()), static_cast<uint64_t>(cfg.modelDim)}, Flatten(x));

    for (int layerIndex = 0; layerIndex < cfg.layerCount; ++layerIndex)
    {
        const DenseTransformerLayerValues& layer = model.layers[static_cast<size_t>(layerIndex)];
        std::vector<std::vector<double>> attentionNorm(tokens.size());
        for (size_t t = 0; t < tokens.size(); ++t)
        {
            attentionNorm[t] = RmsNormDouble(x[t], layer.attentionNormGain, cfg.rmsNormEpsilon);
        }
        AddSection(fixture, "trace.layer" + std::to_string(layerIndex) + ".attention_norm",
            {static_cast<uint64_t>(tokens.size()), static_cast<uint64_t>(cfg.modelDim)}, Flatten(attentionNorm));

        const DenseTransformerAttentionResult attention = DenseTransformerReference::RunAttentionOracle(
            Flatten(attentionNorm),
            layer.wq,
            layer.wk,
            layer.wv,
            layer.wo,
            static_cast<int>(tokens.size()),
            cfg.modelDim,
            cfg.headCount,
            std::vector<double>(tokens.size() * static_cast<size_t>(cfg.modelDim), 0.0));
        AddSection(fixture, "trace.layer" + std::to_string(layerIndex) + ".attention_delta",
            {static_cast<uint64_t>(tokens.size()), static_cast<uint64_t>(cfg.modelDim)}, attention.output);
        for (size_t i = 0; i < attention.output.size(); ++i)
        {
            x[i / static_cast<size_t>(cfg.modelDim)][i % static_cast<size_t>(cfg.modelDim)] += attention.output[i];
        }
        AddSection(fixture, "trace.layer" + std::to_string(layerIndex) + ".post_attention_residual",
            {static_cast<uint64_t>(tokens.size()), static_cast<uint64_t>(cfg.modelDim)}, Flatten(x));

        std::vector<std::vector<double>> ffnNorm(tokens.size());
        std::vector<std::vector<double>> ffnDelta(tokens.size());
        for (size_t t = 0; t < tokens.size(); ++t)
        {
            ffnNorm[t] = RmsNormDouble(x[t], layer.ffnNormGain, cfg.rmsNormEpsilon);
            const DenseTransformerFfnResult ffn = DenseTransformerReference::RunFfnOracle(
                ffnNorm[t],
                layer.wUp,
                layer.bUp,
                layer.wDown,
                layer.bDown,
                cfg.modelDim,
                cfg.ffDim,
                std::vector<double>(static_cast<size_t>(cfg.modelDim), 0.0));
            ffnDelta[t] = ffn.output;
            for (int d = 0; d < cfg.modelDim; ++d)
            {
                x[t][static_cast<size_t>(d)] += ffn.output[static_cast<size_t>(d)];
            }
        }
        AddSection(fixture, "trace.layer" + std::to_string(layerIndex) + ".ffn_norm",
            {static_cast<uint64_t>(tokens.size()), static_cast<uint64_t>(cfg.modelDim)}, Flatten(ffnNorm));
        AddSection(fixture, "trace.layer" + std::to_string(layerIndex) + ".ffn_delta",
            {static_cast<uint64_t>(tokens.size()), static_cast<uint64_t>(cfg.modelDim)}, Flatten(ffnDelta));
        AddSection(fixture, "trace.layer" + std::to_string(layerIndex) + ".post_ffn_residual",
            {static_cast<uint64_t>(tokens.size()), static_cast<uint64_t>(cfg.modelDim)}, Flatten(x));
    }

    const size_t activeTokens = tokens.size() - 1;
    std::vector<std::vector<double>> finalNorm(activeTokens);
    std::vector<double> logits(activeTokens * static_cast<size_t>(cfg.vocabSize), 0.0);
    std::vector<double> tokenLosses(activeTokens, 0.0);
    double totalLoss = 0.0;
    for (size_t t = 0; t < activeTokens; ++t)
    {
        finalNorm[t] = RmsNormDouble(x[t], model.finalNormGain, cfg.rmsNormEpsilon);
        double maxLogit = -std::numeric_limits<double>::infinity();
        for (int v = 0; v < cfg.vocabSize; ++v)
        {
            double logit = 0.0;
            for (int d = 0; d < cfg.modelDim; ++d)
            {
                logit += finalNorm[t][static_cast<size_t>(d)] *
                    model.tokenEmbedding[static_cast<size_t>(v * cfg.modelDim + d)];
            }
            logits[t * static_cast<size_t>(cfg.vocabSize) + static_cast<size_t>(v)] = logit;
            maxLogit = std::max(maxLogit, logit);
        }
        double denom = 0.0;
        for (int v = 0; v < cfg.vocabSize; ++v)
        {
            denom += std::exp(logits[t * static_cast<size_t>(cfg.vocabSize) + static_cast<size_t>(v)] - maxLogit);
        }
        tokenLosses[t] = std::log(denom) + maxLogit -
            logits[t * static_cast<size_t>(cfg.vocabSize) + static_cast<size_t>(tokens[t + 1])];
        totalLoss += tokenLosses[t];
    }
    AddSection(fixture, "trace.final_norm", {static_cast<uint64_t>(activeTokens), static_cast<uint64_t>(cfg.modelDim)}, Flatten(finalNorm));
    AddSection(fixture, "trace.logits", {static_cast<uint64_t>(activeTokens), static_cast<uint64_t>(cfg.vocabSize)}, logits);
    AddSection(fixture, "trace.token_losses", {static_cast<uint64_t>(activeTokens)}, tokenLosses);
    return totalLoss / static_cast<double>(activeTokens);
}

Fixture MakeRmsNormFixture()
{
    const std::vector<double> input = {0.25, -0.4, 0.7, -0.2};
    const std::vector<double> gain = {1.0, 0.9, 1.1, 0.8};
    const std::vector<double> upstream = Upstream(input.size());
    const DenseTransformerRmsNormResult result =
        DenseTransformerReference::RunRmsNormOracle(input, gain, upstream, 1.0e-5);

    Fixture fixture;
    fixture.name = "rmsnorm";
    fixture.metadata = {{"layout", "vectors"}, {"epsilon", "1e-5"}};
    AddPhase2TargetMetadata(fixture);
    AddSection(fixture, "input.x", {4}, input);
    AddSection(fixture, "input.gain", {4}, gain);
    AddSection(fixture, "input.upstream", {4}, upstream);
    AddSection(fixture, "output.y", {4}, result.output);
    AddSection(fixture, "grad.x", {4}, result.inputGradient);
    AddSection(fixture, "grad.gain", {4}, result.gainGradient);
    return fixture;
}

Fixture MakeRopeFixture()
{
    const std::vector<double> input = {0.2, -0.3, 0.5, 0.7, -0.4, 0.1, 0.6, -0.2};
    const std::vector<double> upstream = Upstream(input.size());
    const DenseTransformerRopeResult result =
        DenseTransformerReference::RunRopeOracle(input, 2, 3, upstream);

    Fixture fixture;
    fixture.name = "rope";
    fixture.metadata = {{"layout", "heads_then_head_dim"}, {"head_count", "2"}, {"position", "3"}};
    AddPhase2TargetMetadata(fixture);
    AddSection(fixture, "input.x", {2, 4}, input);
    AddSection(fixture, "input.upstream", {2, 4}, upstream);
    AddSection(fixture, "output.y", {2, 4}, result.output);
    AddSection(fixture, "grad.x", {2, 4}, result.inputGradient);
    return fixture;
}

Fixture MakeAttentionFixture()
{
    constexpr int sequenceLength = 4;
    constexpr int modelDim = 4;
    constexpr int headCount = 2;
    const std::vector<double> input = Sequence(sequenceLength * modelDim, 0.40, 9, 4);
    const std::vector<double> wq = Sequence(modelDim * modelDim, 0.30, 7, 3);
    const std::vector<double> wk = Sequence(modelDim * modelDim, 0.20, 5, 2);
    const std::vector<double> wv = Sequence(modelDim * modelDim, 0.25, 6, 2);
    const std::vector<double> wo = Sequence(modelDim * modelDim, 0.15, 8, 3);
    const std::vector<double> upstream = Upstream(sequenceLength * modelDim);
    const DenseTransformerAttentionResult result = DenseTransformerReference::RunAttentionOracle(
        input, wq, wk, wv, wo, sequenceLength, modelDim, headCount, upstream);

    Fixture fixture;
    fixture.name = "attention";
    fixture.metadata = {{"layout", "row_major_t_d_and_i_o"}, {"sequence_length", "4"}, {"model_dim", "4"}, {"head_count", "2"}};
    AddPhase2TargetMetadata(fixture);
    AddSection(fixture, "input.x", {4, 4}, input);
    AddSection(fixture, "input.wq", {4, 4}, wq);
    AddSection(fixture, "input.wk", {4, 4}, wk);
    AddSection(fixture, "input.wv", {4, 4}, wv);
    AddSection(fixture, "input.wo", {4, 4}, wo);
    AddSection(fixture, "input.upstream", {4, 4}, upstream);
    AddSection(fixture, "output.y", {4, 4}, result.output);
    AddSection(fixture, "grad.x", {4, 4}, result.inputGradient);
    AddSection(fixture, "grad.wq", {4, 4}, result.wqGradient);
    AddSection(fixture, "grad.wk", {4, 4}, result.wkGradient);
    AddSection(fixture, "grad.wv", {4, 4}, result.wvGradient);
    AddSection(fixture, "grad.wo", {4, 4}, result.woGradient);
    return fixture;
}

Fixture MakeFfnFixture()
{
    constexpr int modelDim = 4;
    constexpr int ffDim = 6;
    const std::vector<double> input = {0.1, -0.2, 0.3, -0.4};
    const std::vector<double> wUp = Sequence(modelDim * ffDim, 0.01, 7, 3);
    const std::vector<double> bUp = {0.02, 0.04, 0.06, 0.08, 0.10, 0.12};
    const std::vector<double> wDown = Sequence(ffDim * modelDim, 0.015, 5, 2);
    const std::vector<double> bDown = {-0.01, -0.02, -0.03, -0.04};
    const std::vector<double> upstream = Upstream(modelDim);
    const DenseTransformerFfnResult result = DenseTransformerReference::RunFfnOracle(
        input, wUp, bUp, wDown, bDown, modelDim, ffDim, upstream);

    Fixture fixture;
    fixture.name = "ffn";
    fixture.metadata = {{"layout", "row_major_i_o"}, {"model_dim", "4"}, {"ff_dim", "6"}};
    AddPhase2TargetMetadata(fixture);
    AddSection(fixture, "input.x", {4}, input);
    AddSection(fixture, "input.w_up", {4, 6}, wUp);
    AddSection(fixture, "input.b_up", {6}, bUp);
    AddSection(fixture, "input.w_down", {6, 4}, wDown);
    AddSection(fixture, "input.b_down", {4}, bDown);
    AddSection(fixture, "input.upstream", {4}, upstream);
    AddSection(fixture, "output.y", {4}, result.output);
    AddSection(fixture, "grad.x", {4}, result.inputGradient);
    AddSection(fixture, "grad.w_up", {4, 6}, result.wUpGradient);
    AddSection(fixture, "grad.b_up", {6}, result.bUpGradient);
    AddSection(fixture, "grad.w_down", {6, 4}, result.wDownGradient);
    AddSection(fixture, "grad.b_down", {4}, result.bDownGradient);
    return fixture;
}

Fixture MakeCrossEntropyFixture()
{
    const std::vector<double> logits = {0.2, -0.1, 0.5, -0.3, 0.0};
    const DenseTransformerCrossEntropyResult result =
        DenseTransformerReference::RunCrossEntropyOracle(logits, 2);

    Fixture fixture;
    fixture.name = "cross_entropy";
    fixture.metadata = {{"layout", "vocab"}, {"target", "2"}};
    AddPhase2TargetMetadata(fixture);
    AddSection(fixture, "input.logits", {5}, logits);
    AddScalarSection(fixture, "output.loss", result.loss);
    AddSection(fixture, "grad.logits", {5}, result.logitsGradient);
    return fixture;
}

Fixture MakeEmbeddingFixture()
{
    constexpr int vocabSize = 5;
    constexpr int modelDim = 4;
    const std::vector<double> embedding = Sequence(vocabSize * modelDim, 0.02, 11, 5);
    const DenseTransformerEmbeddingTiedOutputResult result =
        DenseTransformerReference::RunEmbeddingTiedOutputOracle(embedding, vocabSize, modelDim, 1, 3);

    Fixture fixture;
    fixture.name = "embedding_tied_output";
    fixture.metadata = {{"layout", "row_major_vocab_dim"}, {"vocab_size", "5"}, {"model_dim", "4"}, {"input_token", "1"}, {"target_token", "3"}};
    AddPhase2TargetMetadata(fixture);
    AddSection(fixture, "input.embedding", {5, 4}, embedding);
    AddSection(fixture, "output.logits", {5}, result.logits);
    AddScalarSection(fixture, "output.loss", result.loss);
    AddSection(fixture, "grad.hidden", {4}, result.hiddenGradient);
    AddSection(fixture, "grad.output_embedding", {5, 4}, result.outputEmbeddingGradient);
    AddSection(fixture, "grad.embedding", {5, 4}, result.embeddingGradient);
    return fixture;
}

Fixture MakeWholeModelFixture()
{
    const std::vector<int> tokens = {3, 5, 7, 11, 13, 2, 9, 4};
    DenseTransformerModel model = DenseTransformerReference::MakeDeterministicModel(
        DenseTransformerReference::MakeTinyTwoLayerGradcheckConfig(),
        1337);
    const DenseTransformerResult result = DenseTransformerReference::ForwardBackward(model, tokens);

    Fixture fixture;
    fixture.name = "whole_model_tiny";
    fixture.metadata = {{"layout", "row_major"}, {"vocab_size", "17"}, {"model_dim", "8"}, {"layers", "2"}, {"ff_dim", "16"}, {"heads", "2"}, {"context_tokens", "8"}};
    fixture.metadata["rms_norm_epsilon"] = std::to_string(model.config.rmsNormEpsilon);
    AddPhase2TargetMetadata(fixture);
    AddSection(fixture, "input.tokens", {8}, {3.0, 5.0, 7.0, 11.0, 13.0, 2.0, 9.0, 4.0});
    AddSection(fixture, "input.embedding", {17, 8}, model.tokenEmbedding);
    AddSection(fixture, "input.final_norm_gain", {8}, model.finalNormGain);
    for (size_t layerIndex = 0; layerIndex < model.layers.size(); ++layerIndex)
    {
        AddLayerInputs(fixture, model.layers[layerIndex], layerIndex, model.config.modelDim, model.config.ffDim);
    }

    const double tracedLoss = AddWholeModelTrace(fixture, model, tokens);
    RequireClose({tracedLoss}, {result.loss}, "whole_model_tiny.trace.loss");
    AddScalarSection(fixture, "output.loss", result.loss);
    AddSection(fixture, "grad.embedding", {17, 8}, result.gradients.tokenEmbedding);
    AddSection(fixture, "grad.final_norm_gain", {8}, result.gradients.finalNormGain);
    for (size_t layerIndex = 0; layerIndex < result.gradients.layers.size(); ++layerIndex)
    {
        AddLayerGradients(fixture, result.gradients.layers[layerIndex], layerIndex, model.config.modelDim, model.config.ffDim);
    }
    return fixture;
}

std::vector<Fixture> MakeAllFixtures()
{
    return {
        MakeRmsNormFixture(),
        MakeRopeFixture(),
        MakeAttentionFixture(),
        MakeFfnFixture(),
        MakeCrossEntropyFixture(),
        MakeEmbeddingFixture(),
        MakeWholeModelFixture()
    };
}

Fixture RecomputeFixture(const Fixture& fixture)
{
    if (fixture.name == "rmsnorm") return MakeRmsNormFixture();
    if (fixture.name == "rope") return MakeRopeFixture();
    if (fixture.name == "attention") return MakeAttentionFixture();
    if (fixture.name == "ffn") return MakeFfnFixture();
    if (fixture.name == "cross_entropy") return MakeCrossEntropyFixture();
    if (fixture.name == "embedding_tied_output") return MakeEmbeddingFixture();
    if (fixture.name == "whole_model_tiny") return MakeWholeModelFixture();
    throw std::runtime_error("unknown fixture name: " + fixture.name);
}

void CheckFixture(const std::filesystem::path& binaryPath)
{
    const Fixture loaded = ReadBinaryFixture(binaryPath);
    const std::filesystem::path textPath = binaryPath.parent_path() / (loaded.name + ".golden.txt");
    const Fixture textBackup = ReadTextFixture(textPath);
    RequireFixtureExact(textBackup, loaded, loaded.name + ".text_backup");
    const Fixture expected = RecomputeFixture(loaded);
    RequireFixtureValuesClose(loaded, expected, loaded.name);
}

int WriteAll(const std::filesystem::path& directory)
{
    std::filesystem::create_directories(directory);
    for (const Fixture& fixture : MakeAllFixtures())
    {
        const std::filesystem::path binaryPath = directory / (fixture.name + ".golden.bin");
        const std::filesystem::path textPath = directory / (fixture.name + ".golden.txt");
        WriteBinaryFixture(binaryPath, fixture);
        WriteTextFixture(textPath, fixture);
        RequireFixtureExact(ReadTextFixture(textPath), ReadBinaryFixture(binaryPath), fixture.name + ".write_text_backup");
        std::cout << "wrote " << binaryPath.string() << "\n";
        std::cout << "wrote " << textPath.string() << "\n";
    }
    std::cout << "TEXT_BACKUP_EXACT: PASS\n";
    return 0;
}

int CheckAll(const std::filesystem::path& directory)
{
    const std::vector<std::string> names = {
        "rmsnorm",
        "rope",
        "attention",
        "ffn",
        "cross_entropy",
        "embedding_tied_output",
        "whole_model_tiny"
    };
    for (const std::string& name : names)
    {
        const std::filesystem::path path = directory / (name + ".golden.bin");
        CheckFixture(path);
        std::cout << "checked " << path.string() << "\n";
    }
    std::cout << "TEXT_BACKUP_EXACT: PASS\n";
    std::cout << "GOLDEN_SELF_CHECK: PASS\n";
    return 0;
}

} // namespace

int main(int argc, char** argv)
{
    try
    {
        if (argc != 3)
        {
            std::cerr << "usage: transformer_golden_fixture_tool --write|--check <directory>\n";
            return 2;
        }

        const std::string mode = argv[1];
        const std::filesystem::path directory = argv[2];
        if (mode == "--write")
        {
            return WriteAll(directory);
        }
        if (mode == "--check")
        {
            return CheckAll(directory);
        }

        std::cerr << "unknown mode: " << mode << "\n";
        return 2;
    }
    catch (const std::exception& ex)
    {
        std::cerr << "FAIL: " << ex.what() << "\n";
        return 1;
    }
}
