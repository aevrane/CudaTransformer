#pragma once
#include <string>
#include <cstdint>

namespace Mina::Training
{
// Minimal JSON field extractor for flat JSON objects.
// Handles string fields (quoted), integer fields, and floating-point fields.
// Does not handle nested objects or arrays.

[[nodiscard]] std::string JsonExtractString(const std::string& json, const std::string& key);
[[nodiscard]] int64_t     JsonExtractInt   (const std::string& json, const std::string& key, int64_t defaultVal = 0);
[[nodiscard]] double      JsonExtractDouble(const std::string& json, const std::string& key, double defaultVal = 0.0);
[[nodiscard]] bool        JsonExtractBool  (const std::string& json, const std::string& key, bool defaultVal = false);
[[nodiscard]] std::string ReadFileToString (const std::string& path); // throws std::runtime_error on failure
}
