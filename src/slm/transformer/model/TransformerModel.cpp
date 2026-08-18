#include "slm/transformer/TransformerModel.h"
#include <numeric>
#include <sstream>
#include <algorithm>
#include <iostream>
#include <cmath>

namespace Mina::Slm::Transformer
{
    SparseWeightMatrix::SparseWeightMatrix(uint32_t rows, uint32_t cols, float targetSparsity)
        : rows(rows), cols(cols)
    {
        uint32_t total = rows * cols;
        mask.resize(total, false);
        weights.resize(total, 0.1f);
        optimizerState.resize(total, 0.0f);

        uint32_t activeCount = static_cast<uint32_t>(total * (1.0f - targetSparsity));
        for (uint32_t i = 0; i < activeCount; ++i)
        {
            mask[i] = true; // Simple structured sparsity for scaffold
        }
    }

    float SparseWeightMatrix::GetActualSparsity() const
    {
        size_t active = std::count(mask.begin(), mask.end(), true);
        return 1.0f - (static_cast<float>(active) / mask.size());
    }

    std::string SparseWeightMatrix::GetMaskSummary() const
    {
        std::stringstream ss;
        ss << "SparseMatrix[" << rows << "x" << cols << "] sparsity=" << GetActualSparsity();
        return ss.str();
    }

    bool SparseWeightMatrix::Save(std::ofstream& ofs) const
    {
        ofs.write(reinterpret_cast<const char*>(&rows), sizeof(rows));
        ofs.write(reinterpret_cast<const char*>(&cols), sizeof(cols));
        size_t maskSize = mask.size();
        ofs.write(reinterpret_cast<const char*>(&maskSize), sizeof(maskSize));
        // Pack bools (simplified for scaffold)
        for (bool b : mask) {
            uint8_t val = b ? 1 : 0;
            ofs.write(reinterpret_cast<const char*>(&val), sizeof(val));
        }
        size_t weightSize = weights.size();
        ofs.write(reinterpret_cast<const char*>(&weightSize), sizeof(weightSize));
        if (weightSize > 0) {
            ofs.write(reinterpret_cast<const char*>(weights.data()), weightSize * sizeof(float));
        }
        return ofs.good();
    }

    bool SparseWeightMatrix::Load(std::ifstream& ifs)
    {
        ifs.read(reinterpret_cast<char*>(&rows), sizeof(rows));
        ifs.read(reinterpret_cast<char*>(&cols), sizeof(cols));
        size_t maskSize;
        ifs.read(reinterpret_cast<char*>(&maskSize), sizeof(maskSize));
        if (!ifs) return false;

        mask.resize(maskSize);
        for (size_t i = 0; i < maskSize; ++i) {
            uint8_t val;
            ifs.read(reinterpret_cast<char*>(&val), sizeof(val));
            mask[i] = (val != 0);
        }
        
        size_t weightSize;
        ifs.read(reinterpret_cast<char*>(&weightSize), sizeof(weightSize));
        if (!ifs) return false;
        weights.resize(weightSize, 0.1f);
        if (weightSize > 0) {
            ifs.read(reinterpret_cast<char*>(weights.data()), weightSize * sizeof(float));
        }
        optimizerState.resize(weightSize, 0.0f);
        return ifs.good();
    }

    bool SparseWeightMatrix::SaveOptimizerState(std::ofstream& ofs) const
    {
        size_t stateSize = optimizerState.size();
        ofs.write(reinterpret_cast<const char*>(&stateSize), sizeof(stateSize));
        if (stateSize > 0) {
            ofs.write(reinterpret_cast<const char*>(optimizerState.data()), stateSize * sizeof(float));
        }
        return ofs.good();
    }

    bool SparseWeightMatrix::LoadOptimizerState(std::ifstream& ifs)
    {
        size_t stateSize;
        ifs.read(reinterpret_cast<char*>(&stateSize), sizeof(stateSize));
        if (!ifs) return false;
        optimizerState.resize(stateSize, 0.0f);
        if (stateSize > 0) {
            ifs.read(reinterpret_cast<char*>(optimizerState.data()), stateSize * sizeof(float));
        }
        return ifs.good();
    }

    void SparseWeightMatrix::UpdateWeights(float learningRate, float gradient)
    {
        if (!weights.empty()) {
            optimizerState[0] = 0.9f * optimizerState[0] + 0.1f * gradient;
            weights[0] -= learningRate * optimizerState[0];
        }
    }

    float SparseWeightMatrix::GetFirstWeight() const
    {
        return weights.empty() ? 0.0f : weights[0];
    }

    TransformerModel::TransformerModel()
    {
        Initialize();
    }

    void TransformerModel::Initialize()
    {
        denseReferenceModel = DenseTransformerReference::MakeDeterministicModel(
            DenseTransformerReference::MakeTinyGradcheckConfig(),
            424242u);

        // Kept only for existing checkpoint/lifecycle scaffold compatibility.
        // Dense correctness is now handled by denseReferenceModel.
        layers.clear();
    }

    std::string TransformerModel::GetModelDescriptor() const
    {
        return "DenseTransformerReference-v1 (tiny CPU reference core)";
    }

    std::vector<float> TransformerModel::GetLayerSparsity() const
    {
        std::vector<float> sparsity;
        for (const auto& layer : layers)
        {
            sparsity.push_back(layer.GetActualSparsity());
        }
        return sparsity;
    }

    bool TransformerModel::Save(const std::string& directory) const
    {
        std::ofstream ofs(directory + "/model_weights.bin", std::ios::binary);
        if (!ofs) return false;
        size_t layerCount = layers.size();
        ofs.write(reinterpret_cast<const char*>(&layerCount), sizeof(layerCount));
        for (const auto& layer : layers) {
            if (!layer.Save(ofs)) return false;
        }
        return true;
    }

    bool TransformerModel::Load(const std::string& directory)
    {
        std::ifstream ifs(directory + "/model_weights.bin", std::ios::binary);
        if (!ifs) return false;
        size_t layerCount;
        ifs.read(reinterpret_cast<char*>(&layerCount), sizeof(layerCount));
        if (!ifs) return false;
        
        layers.clear();
        for (size_t i = 0; i < layerCount; ++i) {
            SparseWeightMatrix m(0, 0, 0.0f); // dummy init
            if (!m.Load(ifs)) return false;
            layers.push_back(m);
        }
        return true;
    }

    bool TransformerModel::SaveOptimizerState(const std::string& directory) const
    {
        std::ofstream ofs(directory + "/optimizer_state.bin", std::ios::binary);
        if (!ofs) return false;
        size_t layerCount = layers.size();
        ofs.write(reinterpret_cast<const char*>(&layerCount), sizeof(layerCount));
        for (const auto& layer : layers) {
            if (!layer.SaveOptimizerState(ofs)) return false;
        }
        return true;
    }

    bool TransformerModel::LoadOptimizerState(const std::string& directory)
    {
        std::ifstream ifs(directory + "/optimizer_state.bin", std::ios::binary);
        if (!ifs) return false;
        size_t layerCount;
        ifs.read(reinterpret_cast<char*>(&layerCount), sizeof(layerCount));
        if (!ifs) return false;
        
        if (layerCount != layers.size()) return false;
        for (size_t i = 0; i < layerCount; ++i) {
            if (!layers[i].LoadOptimizerState(ifs)) return false;
        }
        return true;
    }

    float TransformerModel::Step(float targetValue, float learningRate)
    {
        const int vocab = denseReferenceModel.config.vocabSize;
        const int target = std::max(0, std::min(vocab - 1, static_cast<int>(std::lround(targetValue))));
        const std::vector<int> tokens = {1, 2, 3, target};
        const DenseTransformerResult result = DenseTransformerReference::ForwardBackward(denseReferenceModel, tokens);

        for (size_t i = 0; i < denseReferenceModel.tokenEmbedding.size(); ++i) denseReferenceModel.tokenEmbedding[i] -= learningRate * result.gradients.tokenEmbedding[i];
        for (size_t i = 0; i < denseReferenceModel.finalNormGain.size(); ++i) denseReferenceModel.finalNormGain[i] -= learningRate * result.gradients.finalNormGain[i];
        for (size_t layerIndex = 0; layerIndex < denseReferenceModel.layers.size(); ++layerIndex)
        {
            DenseTransformerLayerValues& layer = denseReferenceModel.layers[layerIndex];
            const DenseTransformerLayerValues& gradient = result.gradients.layers[layerIndex];
            for (size_t i = 0; i < layer.attentionNormGain.size(); ++i) layer.attentionNormGain[i] -= learningRate * gradient.attentionNormGain[i];
            for (size_t i = 0; i < layer.wq.size(); ++i) layer.wq[i] -= learningRate * gradient.wq[i];
            for (size_t i = 0; i < layer.wk.size(); ++i) layer.wk[i] -= learningRate * gradient.wk[i];
            for (size_t i = 0; i < layer.wv.size(); ++i) layer.wv[i] -= learningRate * gradient.wv[i];
            for (size_t i = 0; i < layer.wo.size(); ++i) layer.wo[i] -= learningRate * gradient.wo[i];
            for (size_t i = 0; i < layer.ffnNormGain.size(); ++i) layer.ffnNormGain[i] -= learningRate * gradient.ffnNormGain[i];
            for (size_t i = 0; i < layer.wUp.size(); ++i) layer.wUp[i] -= learningRate * gradient.wUp[i];
            for (size_t i = 0; i < layer.bUp.size(); ++i) layer.bUp[i] -= learningRate * gradient.bUp[i];
            for (size_t i = 0; i < layer.wDown.size(); ++i) layer.wDown[i] -= learningRate * gradient.wDown[i];
            for (size_t i = 0; i < layer.bDown.size(); ++i) layer.bDown[i] -= learningRate * gradient.bDown[i];
        }
        return static_cast<float>(result.loss);
    }

    uint16_t TransformerModel::PredictNextToken(const std::vector<uint16_t>& context, uint64_t seed)
    {
        if (context.empty()) return 0;

        std::vector<int> prefix;
        const size_t start = context.size() > 3 ? context.size() - 3 : 0;
        for (size_t i = start; i < context.size(); ++i)
        {
            prefix.push_back(static_cast<int>((context[i] + seed) % denseReferenceModel.config.vocabSize));
        }
        if (prefix.empty())
        {
            prefix.push_back(0);
        }

        int bestToken = 0;
        double bestLoss = 1.0e300;
        for (int candidate = 0; candidate < denseReferenceModel.config.vocabSize; ++candidate)
        {
            std::vector<int> scored = prefix;
            scored.push_back(candidate);
            const double loss = DenseTransformerReference::ForwardLoss(denseReferenceModel, scored);
            if (loss < bestLoss)
            {
                bestLoss = loss;
                bestToken = candidate;
            }
        }
        return static_cast<uint16_t>(bestToken);
    }
}
