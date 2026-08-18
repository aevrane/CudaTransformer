#pragma once

#include <string>
#include <vector>
#include <map>
#include <memory>

namespace Mina::Slm::Transformer::Training {

    /**
     * @brief A Transformer-owned bridge for the operational tokenizer.
     * Integrates according to manifests/training/operational_tokenizer_reference.json.
     */
    class TransformerTokenizer {
    public:
        TransformerTokenizer();
        ~TransformerTokenizer();

        /**
         * @brief Load and validate the tokenizer based on the operational reference.
         * @param referencePath Path to manifests/training/operational_tokenizer_reference.json
         * @return true if loaded and validated, false otherwise.
         */
        bool Load(const std::string& referencePath);

        /**
         * @brief Encode text to token IDs using the operational model.
         */
        std::vector<uint16_t> Encode(const std::string& input) const;

        /**
         * @brief Decode token IDs to text.
         */
        std::string Decode(const std::vector<uint16_t>& tokens) const;

        std::string GetTokenizerId() const { return tokenizerId; }
        std::string GetTokenizerVersion() const { return tokenizerVersion; }
        std::string GetModelHash() const { return modelHash; }
        bool IsLoaded() const { return loaded; }

    private:
        std::string tokenizerId;
        std::string tokenizerVersion;
        std::string modelHash;
        bool loaded = false;

        struct Impl;
        std::unique_ptr<Impl> impl;
    };
}
