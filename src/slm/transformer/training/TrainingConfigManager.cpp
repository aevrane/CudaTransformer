#include "slm/transformer/training/TrainingConfigManager.h"
#include <fstream>
#include <sstream>
#include <iostream>

namespace Mina::Slm::Transformer::Training {
    static std::string ExtractJsonValue(const std::string& json, const std::string& key) {
        std::string searchKey = "\"" + key + "\"";
        size_t keyPos = json.find(searchKey);
        if (keyPos == std::string::npos) return "";

        size_t colonPos = json.find(":", keyPos + searchKey.length());
        if (colonPos == std::string::npos) return "";

        size_t startPos = json.find_first_not_of(" \t\n\r", colonPos + 1);
        if (startPos == std::string::npos) return "";

        if (json[startPos] == '\"') {
            size_t endPos = json.find('\"', startPos + 1);
            if (endPos == std::string::npos) return "";
            return json.substr(startPos + 1, endPos - startPos - 1);
        } else {
            size_t endPos = json.find_first_of(",} \t\n\r", startPos);
            if (endPos == std::string::npos) return json.substr(startPos);
            return json.substr(startPos, endPos - startPos);
        }
    }

    std::string TrainingConfigManager::ComputeConfigHash(const std::string& path) {
        std::ifstream ifs(path);
        if (!ifs) return "";
        std::stringstream ss;
        ss << ifs.rdbuf();
        std::string content = ss.str();

        // Simple FNV1a-64
        uint64_t hash = 0xcbf29ce484222325ULL;
        for (char c : content) {
            hash ^= static_cast<uint8_t>(c);
            hash *= 0x100000001b3ULL;
        }

        std::stringstream res;
        res << "fnv1a64:" << std::hex << hash;
        return res.str();
    }

    TrainingConfig TrainingConfigManager::LoadFrozenConfig(const std::string& path) {
        TrainingConfig config;
        config.config_hash = ComputeConfigHash(path);

        std::ifstream ifs(path);
        if (!ifs) {
            std::cerr << "Failed to open config file: " << path << std::endl;
            exit(1);
        }
        std::stringstream ss;
        ss << ifs.rdbuf();
        std::string json = ss.str();

        std::string batchSizeStr = ExtractJsonValue(json, "batch_size");
        if (!batchSizeStr.empty()) config.batch_size = std::stoi(batchSizeStr);

        std::string lrStr = ExtractJsonValue(json, "learning_rate");
        if (!lrStr.empty()) config.learning_rate = std::stof(lrStr);

        std::string modelDimStr = ExtractJsonValue(json, "model_dimension");
        if (!modelDimStr.empty()) config.model_dimension = std::stoi(modelDimStr);

        std::string sparsityStr = ExtractJsonValue(json, "sparsity_target");
        if (!sparsityStr.empty()) config.sparsity_target = std::stof(sparsityStr);

        std::string tokenizerRoot = ExtractJsonValue(json, "tokenizer_root");
        if (!tokenizerRoot.empty()) config.tokenizer_root = tokenizerRoot;

        std::string corpusRoot = ExtractJsonValue(json, "corpus_root");
        if (!corpusRoot.empty()) config.corpus_root = corpusRoot;

        return config;
    }
}

