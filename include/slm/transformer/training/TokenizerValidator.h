#pragma once

#include <string>

namespace Mina::Slm::Transformer::Training {
    class TokenizerValidator {
    public:
        static bool Validate(const std::string& operationalRefPath, 
                             const std::string& corpusManifestPath,
                             const std::string& corpusRoot);
    };
}
