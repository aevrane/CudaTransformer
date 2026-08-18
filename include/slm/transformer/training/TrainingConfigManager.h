#pragma once

#include <string>

namespace Mina::Slm::Transformer::Training {
    struct TrainingConfig {
        int batch_size = 1;
        float learning_rate = 0.001f;
        int model_dimension = 512;
        float sparsity_target = 0.8f;
        std::string tokenizer_root;
        std::string corpus_root;
        std::string config_hash;
    };

    class TrainingConfigManager {
    public:
        static TrainingConfig LoadFrozenConfig(const std::string& path);
        static std::string ComputeConfigHash(const std::string& path);
    };
}
