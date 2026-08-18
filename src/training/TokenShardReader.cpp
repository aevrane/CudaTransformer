#include "training/TokenShardReader.h"
#include "training/MambaJsonReader.h"

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <algorithm>
#include <filesystem>

namespace Mina::Training
{

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

static std::string NormalizePath(const std::string& path)
{
    std::string result = path;
    for (char& c : result)
    {
        if (c == '\\') c = '/';
    }
    return result;
}

// "shard-000000.txt" -> "tokens/shard-000000.tokens.bin"
static std::string InputPathToOutputPath(const std::string& inputRelPath)
{
    std::filesystem::path p(inputRelPath);
    std::string stem = p.stem().string();
    return "tokens/" + stem + ".tokens.bin";
}

static std::vector<std::string> ParseOrderedFilesTsv(const std::string& tsvPath)
{
    std::ifstream f(tsvPath);
    if (!f.is_open())
    {
        throw std::runtime_error("Cannot open ordered_files.tsv: " + tsvPath);
    }

    std::vector<std::pair<int32_t, std::string>> entries;
    std::string line;
    bool headerSkipped = false;

    while (std::getline(f, line))
    {
        if (!headerSkipped)
        {
            headerSkipped = true;
            continue;
        }
        if (line.empty()) continue;
        if (!line.empty() && line.back() == '\r') line.pop_back();

        size_t tab1 = line.find('\t');
        if (tab1 == std::string::npos) continue;
        size_t tab2 = line.find('\t', tab1 + 1);

        std::string indexStr = line.substr(0, tab1);
        std::string relPath  = (tab2 != std::string::npos)
                               ? line.substr(tab1 + 1, tab2 - tab1 - 1)
                               : line.substr(tab1 + 1);

        try
        {
            int32_t idx = std::stoi(indexStr);
            entries.push_back({idx, relPath});
        }
        catch (...) {}
    }

    std::sort(entries.begin(), entries.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    std::vector<std::string> result;
    result.reserve(entries.size());
    for (auto& [idx, path] : entries)
    {
        result.push_back(path);
    }
    return result;
}

// ---------------------------------------------------------------------------
// Impl
// ---------------------------------------------------------------------------

struct TokenShardReader::Impl
{
    std::string              outputRoot;
    std::string              orderedFilesTsvPath;
    std::string              splitPolicyPath;
    std::vector<std::string> allInputFiles;
    std::vector<int32_t>     splitFileIndices;
    ShardCursor              cursor;

    void LoadCorpusManifest(const std::string& manifestPath)
    {
        std::string json = ReadFileToString(manifestPath);
        outputRoot = NormalizePath(JsonExtractString(json, "output_root"));
        if (outputRoot.empty())
            throw std::runtime_error("corpus manifest missing output_root");

        orderedFilesTsvPath = NormalizePath(JsonExtractString(json, "ordered_files_tsv"));
        if (orderedFilesTsvPath.empty())
            throw std::runtime_error("corpus manifest missing ordered_files_tsv");
    }

    void LoadOrderedFiles()
    {
        allInputFiles = ParseOrderedFilesTsv(orderedFilesTsvPath);
    }

    void LoadSplitPolicy(const std::string& splitName)
    {
        std::string json = ReadFileToString(splitPolicyPath);

        std::string splitKey = "\"" + splitName + "\"";
        size_t splitPos = json.find(splitKey);
        if (splitPos == std::string::npos)
            throw std::runtime_error("Split not found in policy: " + splitName);

        size_t bracePos = json.find('{', splitPos);
        if (bracePos == std::string::npos)
            throw std::runtime_error("Malformed split policy: no { after split key");

        size_t selectionsPos = json.find("\"selections\"", bracePos);
        if (selectionsPos == std::string::npos)
            throw std::runtime_error("No selections in split: " + splitName);

        size_t arrStart = json.find('[', selectionsPos);
        if (arrStart == std::string::npos)
            throw std::runtime_error("No [ for selections array");

        int depth = 1;
        size_t arrEnd = arrStart + 1;
        while (arrEnd < json.size() && depth > 0)
        {
            if (json[arrEnd] == '[') ++depth;
            else if (json[arrEnd] == ']') --depth;
            ++arrEnd;
        }

        std::string selectionsJson = json.substr(arrStart, arrEnd - arrStart);

        splitFileIndices.clear();
        size_t pos = 0;

        while (pos < selectionsJson.size())
        {
            size_t objStart = selectionsJson.find('{', pos);
            if (objStart == std::string::npos) break;

            int d = 1;
            size_t objEnd = objStart + 1;
            while (objEnd < selectionsJson.size() && d > 0)
            {
                if (selectionsJson[objEnd] == '{') ++d;
                else if (selectionsJson[objEnd] == '}') --d;
                ++objEnd;
            }

            std::string objJson = selectionsJson.substr(objStart, objEnd - objStart);
            std::string kind = JsonExtractString(objJson, "kind");

            if (kind == "shard_index_range")
            {
                int64_t start = JsonExtractInt(objJson, "start_inclusive", -1);
                int64_t end   = JsonExtractInt(objJson, "end_inclusive", -1);
                if (start >= 0 && end >= start)
                {
                    for (int64_t i = start; i <= end; ++i)
                    {
                        if (i < static_cast<int64_t>(allInputFiles.size()))
                            splitFileIndices.push_back(static_cast<int32_t>(i));
                    }
                }
            }
            else if (kind == "explicit_file")
            {
                std::string relInputPath = JsonExtractString(objJson, "relative_input_path");
                for (int32_t i = 0; i < static_cast<int32_t>(allInputFiles.size()); ++i)
                {
                    std::filesystem::path p(allInputFiles[static_cast<size_t>(i)]);
                    if (p.filename().string() == relInputPath ||
                        allInputFiles[static_cast<size_t>(i)] == relInputPath)
                    {
                        splitFileIndices.push_back(i);
                        break;
                    }
                }
            }

            pos = objEnd;
        }
    }

    std::string GetFullTokenPath(int32_t splitIdx) const
    {
        int32_t allIdx = splitFileIndices[static_cast<size_t>(splitIdx)];
        std::string inputRelPath = allInputFiles[static_cast<size_t>(allIdx)];
        std::string outputRelPath = InputPathToOutputPath(inputRelPath);
        return outputRoot + "/" + outputRelPath;
    }
};

// ---------------------------------------------------------------------------
// TokenShardReader
// ---------------------------------------------------------------------------

TokenShardReader::TokenShardReader(const std::string& corpusManifestPath,
                                   const std::string& splitPolicyPath)
    : impl(std::make_unique<Impl>())
{
    impl->splitPolicyPath = splitPolicyPath;
    impl->LoadCorpusManifest(corpusManifestPath);
    impl->LoadOrderedFiles();
}

TokenShardReader::~TokenShardReader() = default;

void TokenShardReader::SetSplit(const std::string& splitName)
{
    impl->cursor = ShardCursor{};
    impl->LoadSplitPolicy(splitName);
}

void TokenShardReader::SetCursor(const ShardCursor& cursor)
{
    impl->cursor = cursor;
}

ShardCursor TokenShardReader::GetCursor() const noexcept
{
    return impl->cursor;
}

TokenBatch TokenShardReader::ReadBatch(size_t maxTokens)
{
    TokenBatch batch;
    batch.cursorAfter = impl->cursor;

    if (impl->splitFileIndices.empty() ||
        impl->cursor.splitFileIndex >= static_cast<int32_t>(impl->splitFileIndices.size()))
    {
        batch.atEndOfSplit = true;
        return batch;
    }

    std::string filePath = impl->GetFullTokenPath(impl->cursor.splitFileIndex);

    std::ifstream file(filePath, std::ios::binary);
    if (!file.is_open())
    {
        throw std::runtime_error("Cannot open token shard file: " + filePath);
    }

    // Seek to byte offset
    int64_t byteOffset = impl->cursor.tokenOffsetInShard * 2;
    file.seekg(byteOffset, std::ios::beg);
    if (!file.good())
    {
        throw std::runtime_error(
            "Cannot seek to byte offset " + std::to_string(byteOffset) +
            " in shard file: " + filePath);
    }

    batch.tokens.resize(maxTokens);
    file.read(reinterpret_cast<char*>(batch.tokens.data()),
              static_cast<std::streamsize>(maxTokens * 2));
    std::streamsize bytesRead = file.gcount();
    size_t tokensRead = static_cast<size_t>(bytesRead) / 2;
    batch.tokens.resize(tokensRead);

    bool fileExhausted = (tokensRead < maxTokens) || file.eof();

    if (fileExhausted && tokensRead == 0)
    {
        // Empty read — advance
        batch.cursorAfter.splitFileIndex = impl->cursor.splitFileIndex + 1;
        batch.cursorAfter.tokenOffsetInShard = 0;
        if (batch.cursorAfter.splitFileIndex >= static_cast<int32_t>(impl->splitFileIndices.size()))
            batch.atEndOfSplit = true;
    }
    else if (fileExhausted)
    {
        batch.cursorAfter.splitFileIndex = impl->cursor.splitFileIndex + 1;
        batch.cursorAfter.tokenOffsetInShard = 0;
        if (batch.cursorAfter.splitFileIndex >= static_cast<int32_t>(impl->splitFileIndices.size()))
            batch.atEndOfSplit = true;
    }
    else
    {
        batch.cursorAfter.splitFileIndex = impl->cursor.splitFileIndex;
        batch.cursorAfter.tokenOffsetInShard = impl->cursor.tokenOffsetInShard + static_cast<int64_t>(tokensRead);
    }

    impl->cursor = batch.cursorAfter;
    return batch;
}

size_t TokenShardReader::SplitFileCount() const noexcept
{
    return impl->splitFileIndices.size();
}

std::string TokenShardReader::SplitFilePath(size_t i) const
{
    if (i >= impl->splitFileIndices.size())
        return "";
    int32_t allIdx = impl->splitFileIndices[i];
    std::string inputRelPath = impl->allInputFiles[static_cast<size_t>(allIdx)];
    return InputPathToOutputPath(inputRelPath);
}

} // namespace Mina::Training
