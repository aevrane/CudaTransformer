#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace Mina::Slm::Transformer
{

struct TransformerGoldenSection
{
    std::vector<uint64_t> shape;
    std::vector<double> values;
};

struct TransformerGoldenFixture
{
    std::string name;
    std::map<std::string, std::string> metadata;
    std::map<std::string, TransformerGoldenSection> sections;

    [[nodiscard]]
    const TransformerGoldenSection& GetSection(const std::string& sectionName) const;

    [[nodiscard]]
    const std::string& GetMetadata(const std::string& key) const;
};

class TransformerGoldenFixtureReader
{
public:
    [[nodiscard]]
    static TransformerGoldenFixture ReadBinary(const std::filesystem::path& path);
};

} // namespace Mina::Slm::Transformer
