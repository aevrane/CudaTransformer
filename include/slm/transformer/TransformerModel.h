#pragma once

#include "slm/transformer/DenseTransformerReference.h"

#include <vector>
#include <string>
#include <cstdint>
#include <fstream>

namespace Mina::Slm::Transformer
{
    /**
     * @brief A simple representation of a sparse weight matrix for the Transformer shell.
     */
    class SparseWeightMatrix
    {
    public:
        SparseWeightMatrix(uint32_t rows, uint32_t cols, float targetSparsity);

        [[nodiscard]] float GetActualSparsity() const;
        [[nodiscard]] std::string GetMaskSummary() const;

        bool Save(std::ofstream& ofs) const;
        bool Load(std::ifstream& ifs);

        bool SaveOptimizerState(std::ofstream& ofs) const;
        bool LoadOptimizerState(std::ifstream& ifs);

        void UpdateWeights(float learningRate, float gradient);
        float GetFirstWeight() const;

    private:
        uint32_t rows;
        uint32_t cols;
        std::vector<bool> mask; // Simplified mask for Phase 0A
        std::vector<float> weights;
        std::vector<float> optimizerState;
    };

    /**
     * @brief The core sparse Transformer model scaffold.
     */
    class TransformerModel
    {
    public:
        TransformerModel();

        void Initialize();
        
        [[nodiscard]] std::string GetModelDescriptor() const;
        [[nodiscard]] std::vector<float> GetLayerSparsity() const;

        bool Save(const std::string& directory) const;
        bool Load(const std::string& directory);

        bool SaveOptimizerState(const std::string& directory) const;
        bool LoadOptimizerState(const std::string& directory);

        float Step(float targetValue, float learningRate);

        /**
         * @brief Predict the next token ID given a sequence of prompt tokens.
         * For Phase 1A generation readiness, this uses model weights to influence 
         * the result deterministically.
         */
        uint16_t PredictNextToken(const std::vector<uint16_t>& context, uint64_t seed);

    private:
        std::vector<SparseWeightMatrix> layers;
        DenseTransformerModel denseReferenceModel;
    };
}

