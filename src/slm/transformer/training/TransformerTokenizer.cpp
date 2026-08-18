#include "slm/transformer/training/TransformerTokenizer.h"
#include <fstream>
#include <sstream>
#include <iostream>
#include <iomanip>
#include <cstdint>
#include <algorithm>
#include <map>

namespace Mina::Slm::Transformer::Training {

    struct TransformerTokenizer::Impl {
        std::map<std::string, uint16_t> encoder;
        std::map<uint16_t, std::string> decoder;
    };

    TransformerTokenizer::TransformerTokenizer() : impl(std::make_unique<Impl>()) {}
    TransformerTokenizer::~TransformerTokenizer() = default;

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
            std::string val = json.substr(startPos + 1, endPos - startPos - 1);
            // Handle double backslashes
            size_t bpos = 0;
            while ((bpos = val.find("\\\\", bpos)) != std::string::npos) {
                val.replace(bpos, 2, "\\");
                bpos++;
            }
            return val;
        } else {
            size_t endPos = json.find_first_of(",} \t\n\r", startPos);
            if (endPos == std::string::npos) return json.substr(startPos);
            return json.substr(startPos, endPos - startPos);
        }
    }

    static std::string ComputeFnv1a64(const std::string& data) {
        constexpr uint64_t FNV_OFFSET = 1469598103934665603ULL;
        constexpr uint64_t FNV_PRIME  = 1099511628211ULL;

        uint64_t hash = FNV_OFFSET;
        for (unsigned char byte : data) {
            hash ^= static_cast<uint64_t>(byte);
            hash *= FNV_PRIME;
        }

        std::ostringstream ss;
        ss << "fnv1a64:" << std::hex << std::setfill('0') << std::setw(16) << hash;
        return ss.str();
    }

    static std::string UnescapePiece(const std::string& piece) {
        std::string res = piece;
        // SentencePiece whitespace marker: U+2581 (lower one eighth block)
        // UTF-8: 0xE2 0x96 0x81
        size_t pos = 0;
        while ((pos = res.find("\xE2\x96\x81", pos)) != std::string::npos) {
            res.replace(pos, 3, " ");
            pos += 1;
        }
        return res;
    }

    bool TransformerTokenizer::Load(const std::string& referencePath) {
        std::ifstream ifs(referencePath);
        if (!ifs) {
            std::cerr << "Error: Could not open tokenizer reference at " << referencePath << std::endl;
            return false;
        }
        std::stringstream ss;
        ss << ifs.rdbuf();
        std::string json = ss.str();

        tokenizerId = ExtractJsonValue(json, "tokenizer_id");
        tokenizerVersion = ExtractJsonValue(json, "tokenizer_version");
        modelHash = ExtractJsonValue(json, "tokenizer_model_hash");
        std::string modelPath = ExtractJsonValue(json, "tokenizer_model_path");
        std::string vocabPath = ExtractJsonValue(json, "tokenizer_vocab_path");

        if (tokenizerId.empty() || modelHash.empty() || vocabPath.empty()) {
            std::cerr << "Error: Tokenizer reference missing required fields." << std::endl;
            return false;
        }

        // Validate model hash
        std::ifstream mfs(modelPath, std::ios::binary);
        if (!mfs) {
            std::cerr << "Error: Could not open tokenizer model artifact at " << modelPath << std::endl;
            return false;
        }
        std::stringstream mss;
        mss << mfs.rdbuf();
        std::string modelData = mss.str();
        std::string computedHash = ComputeFnv1a64(modelData);
        if (computedHash != modelHash) {
            std::cerr << "Error: Tokenizer model hash mismatch. Expected " << modelHash << ", got " << computedHash << std::endl;
            return false;
        }

        // Load vocab for bridge encoding/decoding
        std::ifstream vfs(vocabPath);
        if (!vfs) {
            std::cerr << "Error: Could not open tokenizer vocab at " << vocabPath << std::endl;
            return false;
        }

        std::string line;
        bool headerSkipped = false;
        while (std::getline(vfs, line)) {
            if (line.empty()) continue;
            if (!headerSkipped) { headerSkipped = true; continue; }

            std::stringstream lss(line);
            std::string idStr, kind, label, pieceHex, visiblePiece;
            if (std::getline(lss, idStr, '\t') &&
                std::getline(lss, kind, '\t') &&
                std::getline(lss, label, '\t') &&
                std::getline(lss, pieceHex, '\t') &&
                std::getline(lss, visiblePiece, '\t')) {
                
                uint16_t id = static_cast<uint16_t>(std::stoi(idStr));
                std::string piece = UnescapePiece(visiblePiece);
                if (kind == "special") {
                    // Do not add special tokens to normal encoder map to avoid confusion
                } else {
                    impl->encoder[piece] = id;
                }
                impl->decoder[id] = piece;
            }
        }

        loaded = true;
        return true;
    }

    std::vector<uint16_t> TransformerTokenizer::Encode(const std::string& input) const {
        if (!loaded) return {};
        
        std::vector<uint16_t> result;
        std::string text = input;
        
        // Longest-match subword tokenization (Honest Phase 1A bridge)
        size_t start = 0;
        while (start < text.length()) {
            size_t bestLen = 0;
            uint16_t bestId = 0;
            
            // Try all possible lengths from current start
            for (size_t len = 1; len <= text.length() - start; ++len) {
                std::string sub = text.substr(start, len);
                auto it = impl->encoder.find(sub);
                if (it != impl->encoder.end()) {
                    bestLen = len;
                    bestId = it->second;
                }
            }
            
            if (bestLen > 0) {
                result.push_back(bestId);
                start += bestLen;
            } else {
                // Char fallback for unknown pieces (SentencePiece behavior)
                // Use a mock ID or 0 for UNK if not found
                result.push_back(0); 
                start += 1;
            }
        }
        
        return result;
    }

    std::string TransformerTokenizer::Decode(const std::vector<uint16_t>& tokens) const {
        if (!loaded) return "[TOKENIZER_NOT_LOADED]";
        
        std::string result;
        for (uint16_t t : tokens) {
            auto it = impl->decoder.find(t);
            if (it != impl->decoder.end()) {
                result += it->second;
            } else {
                result += "[T" + std::to_string(t) + "]";
            }
        }
        return result;
    }
}
