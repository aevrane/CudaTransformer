#include "slm/transformer/TransformerGoldenFixture.h"

#include <fstream>
#include <limits>
#include <stdexcept>
#include <utility>

namespace Mina::Slm::Transformer
{
namespace
{

constexpr char BINARY_MAGIC[] = "MINA_TRANSFORMER_GOLDEN_BIN_V2";
constexpr uint32_t BINARY_VERSION = 2;

uint32_t ReadU32(std::ifstream& input)
{
    uint32_t value = 0;
    input.read(reinterpret_cast<char*>(&value), sizeof(value));
    if (!input)
    {
        throw std::runtime_error("truncated golden fixture u32");
    }
    return value;
}

uint64_t ReadU64(std::ifstream& input)
{
    uint64_t value = 0;
    input.read(reinterpret_cast<char*>(&value), sizeof(value));
    if (!input)
    {
        throw std::runtime_error("truncated golden fixture u64");
    }
    return value;
}

std::string ReadString(std::ifstream& input)
{
    const uint64_t length = ReadU64(input);
    if (length > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()))
    {
        throw std::runtime_error("golden fixture string is too large");
    }

    std::string value(static_cast<size_t>(length), '\0');
    input.read(value.data(), static_cast<std::streamsize>(value.size()));
    if (!input)
    {
        throw std::runtime_error("truncated golden fixture string");
    }
    return value;
}

uint64_t ShapeValueCount(const std::vector<uint64_t>& shape)
{
    uint64_t count = 1;
    for (uint64_t dimension : shape)
    {
        count *= dimension;
    }
    return count;
}

} // namespace

const TransformerGoldenSection& TransformerGoldenFixture::GetSection(
    const std::string& sectionName) const
{
    const std::map<std::string, TransformerGoldenSection>::const_iterator found =
        sections.find(sectionName);
    if (found == sections.end())
    {
        throw std::runtime_error("missing golden fixture section: " + sectionName);
    }
    return found->second;
}

const std::string& TransformerGoldenFixture::GetMetadata(const std::string& key) const
{
    const std::map<std::string, std::string>::const_iterator found = metadata.find(key);
    if (found == metadata.end())
    {
        throw std::runtime_error("missing golden fixture metadata: " + key);
    }
    return found->second;
}

TransformerGoldenFixture TransformerGoldenFixtureReader::ReadBinary(
    const std::filesystem::path& path)
{
    std::ifstream input(path, std::ios::binary);
    if (!input)
    {
        throw std::runtime_error("failed to open binary golden fixture: " + path.string());
    }

    const std::string magic = ReadString(input);
    if (magic != BINARY_MAGIC)
    {
        throw std::runtime_error("unexpected binary golden fixture magic: " + path.string());
    }
    const uint32_t version = ReadU32(input);
    if (version != BINARY_VERSION)
    {
        throw std::runtime_error("unexpected binary golden fixture version: " + path.string());
    }

    TransformerGoldenFixture fixture;
    fixture.name = ReadString(input);

    const uint64_t metadataCount = ReadU64(input);
    for (uint64_t index = 0; index < metadataCount; ++index)
    {
        const std::string key = ReadString(input);
        fixture.metadata[key] = ReadString(input);
    }

    const uint64_t sectionCount = ReadU64(input);
    for (uint64_t sectionIndex = 0; sectionIndex < sectionCount; ++sectionIndex)
    {
        const std::string name = ReadString(input);
        const uint64_t rank = ReadU64(input);
        std::vector<uint64_t> shape(static_cast<size_t>(rank), 0);
        for (uint64_t dimensionIndex = 0; dimensionIndex < rank; ++dimensionIndex)
        {
            shape[static_cast<size_t>(dimensionIndex)] = ReadU64(input);
        }

        const uint64_t valueCount = ReadU64(input);
        if (ShapeValueCount(shape) != valueCount)
        {
            throw std::runtime_error("golden fixture shape/value mismatch in section: " + name);
        }
        std::vector<double> values(static_cast<size_t>(valueCount), 0.0);
        input.read(
            reinterpret_cast<char*>(values.data()),
            static_cast<std::streamsize>(values.size() * sizeof(double)));
        if (!input)
        {
            throw std::runtime_error("truncated golden fixture values in section: " + name);
        }
        fixture.sections[name] = TransformerGoldenSection{
            std::move(shape),
            std::move(values)};
    }

    return fixture;
}

} // namespace Mina::Slm::Transformer
