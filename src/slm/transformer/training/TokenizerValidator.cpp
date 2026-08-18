#include "slm/transformer/training/TokenizerValidator.h"
#include <fstream>
#include <sstream>
#include <iostream>
#include <vector>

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
            // Handle escaped characters or backslashes if needed, simple for now
            std::string val = json.substr(startPos + 1, endPos - startPos - 1);
            // Quick unescape for paths like D:\\ConvertedTokens
            size_t pos = 0;
            while ((pos = val.find("\\\\", pos)) != std::string::npos) {
                 val.replace(pos, 2, "\\");
                 pos++;
            }
            return val;
        } else {
            size_t endPos = json.find_first_of(",} \t\n\r", startPos);
            if (endPos == std::string::npos) return json.substr(startPos);
            return json.substr(startPos, endPos - startPos);
        }
    }

    bool TokenizerValidator::Validate(const std::string& operationalRefPath, 
                                      const std::string& corpusManifestPath,
                                      const std::string& corpusRoot) {
        auto readAll = [](const std::string& path) {
            std::ifstream ifs(path);
            if (!ifs) return std::string();
            std::stringstream ss;
            ss << ifs.rdbuf();
            return ss.str();
        };

        std::string refJson = readAll(operationalRefPath);
        std::string corpJson = readAll(corpusManifestPath);

        if (refJson.empty() || corpJson.empty()) {
            std::cerr << "Error: Could not read manifest files." << std::endl;
            return false;
        }

        std::string refId = ExtractJsonValue(refJson, "tokenizer_id");
        std::string refVersion = ExtractJsonValue(refJson, "tokenizer_version");
        std::string refIdType = ExtractJsonValue(refJson, "token_id_type");

        std::string corpHash = ExtractJsonValue(corpJson, "tokenizer_model_hash");
        std::string corpStatus = ExtractJsonValue(corpJson, "conversion_status");
        std::string corpOutRoot = ExtractJsonValue(corpJson, "output_root");

        if (refId != "shared-shell-tokenizer") {
            std::cerr << "Error: Tokenizer ID mismatch. Found '" << refId << "'" << std::endl;
            return false;
        }
        if (refVersion != "tokenizer-v0001") {
            std::cerr << "Error: Tokenizer Version mismatch. Found '" << refVersion << "'" << std::endl;
            return false;
        }
        if (refIdType != "uint16_le") {
            std::cerr << "Error: Tokenizer ID type mismatch. Found '" << refIdType << "'" << std::endl;
            return false;
        }
        if (corpHash != "fnv1a64:8a7fcd1b9e3fcc80") {
            std::cerr << "Error: Tokenizer Model Hash mismatch. Found '" << corpHash << "'" << std::endl;
            return false;
        }
        if (corpStatus != "completed") {
            std::cerr << "Error: Corpus conversion not completed. Found '" << corpStatus << "'" << std::endl;
            return false;
        }

        std::string fileRecordsPath = corpusRoot + "/file_records.tsv";
        std::ifstream ifs(fileRecordsPath);
        if (!ifs) {
            std::cerr << "Error: Missing file_records.tsv at " << fileRecordsPath << std::endl;
            return false;
        }

        std::string line;
        bool headerSkipped = false;
        while (std::getline(ifs, line)) {
            if (line.empty()) continue;
            if (!headerSkipped) { headerSkipped = true; continue; }

            std::stringstream ss(line);
            std::string inputPath, outputPath;
            if (std::getline(ss, inputPath, '\t') && std::getline(ss, outputPath, '\t')) {
                std::string fullPath = corpusRoot + "/" + outputPath;
                std::ifstream shardFs(fullPath, std::ios::binary);
                if (!shardFs) {
                    std::cerr << "Error: Missing listed shard file at " << fullPath << std::endl;
                    return false;
                }
            }
        }

        return true;
    }
}

