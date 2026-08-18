#include "slm/transformer/training/BinaryTokenReader.h"
#include <iostream>

namespace Mina::Slm::Transformer::Training {
    BinaryTokenReader::BinaryTokenReader(const std::string& corpusRoot) : root(corpusRoot) {}

    BinaryTokenReader::~BinaryTokenReader() {
        if (currentStream.is_open()) currentStream.close();
    }

    bool BinaryTokenReader::OpenShard(const std::string& relativePath) {
        if (currentStream.is_open()) currentStream.close();
        std::string fullPath = root + "/" + relativePath;
        currentStream.open(fullPath, std::ios::binary);
        return currentStream.is_open();
    }

    bool BinaryTokenReader::ReadNextToken(uint16_t& outToken) {
        if (!currentStream.is_open() || currentStream.eof()) return false;
        currentStream.read(reinterpret_cast<char*>(&outToken), sizeof(uint16_t));
        return currentStream.gcount() == sizeof(uint16_t);
    }
}
