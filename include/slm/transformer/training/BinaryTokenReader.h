#pragma once

#include <string>
#include <vector>
#include <cstdint>
#include <fstream>

namespace Mina::Slm::Transformer::Training {
    class BinaryTokenReader {
    public:
        BinaryTokenReader(const std::string& corpusRoot);
        ~BinaryTokenReader();
        bool OpenShard(const std::string& relativePath);
        bool ReadNextToken(uint16_t& outToken);
    private:
        std::string root;
        std::ifstream currentStream;
    };
}
