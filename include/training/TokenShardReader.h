#pragma once
#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>
#include <memory>

namespace Mina::Training
{
struct ShardCursor
{
    int32_t  splitFileIndex      = 0;  // index into the split's ordered file list
    int64_t  tokenOffsetInShard  = 0;  // token (not byte) offset within current shard
};

struct TokenBatch
{
    std::vector<uint16_t> tokens;
    ShardCursor           cursorAfter;  // cursor after consuming this batch
    bool                  atEndOfSplit  = false;
};

// Reads raw uint16_le token shards from D:\ConvertedTokens\tokens\
// ordered by the manifest, filtered to a single split.
//
// corpusManifestPath: manifests/training/converted_token_corpus_manifest.json
// splitPolicyPath:    manifests/training/converted_token_splits.json
class TokenShardReader
{
public:
    explicit TokenShardReader(const std::string& corpusManifestPath,
                              const std::string& splitPolicyPath);
    ~TokenShardReader();

    // Set the active split. Call before ReadBatch.
    void SetSplit(const std::string& splitName); // "train", "validation", "test"

    // Restore cursor (for resume). Must call SetSplit first.
    void SetCursor(const ShardCursor& cursor);

    // Current cursor.
    [[nodiscard]] ShardCursor GetCursor() const noexcept;

    // Read up to maxTokens tokens. Never crosses a file boundary.
    // Returns fewer tokens at end-of-file or end-of-split.
    [[nodiscard]] TokenBatch ReadBatch(size_t maxTokens);

    // Total number of files in the current split.
    [[nodiscard]] size_t SplitFileCount() const noexcept;

    // Relative path of the file at index i in the current split.
    [[nodiscard]] std::string SplitFilePath(size_t i) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
}
