#include "training/MambaJsonReader.h"

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <cstdlib>

namespace Mina::Training
{

std::string ReadFileToString(const std::string& path)
{
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open())
    {
        throw std::runtime_error("ReadFileToString: cannot open file: " + path);
    }
    std::ostringstream ss;
    ss << file.rdbuf();
    if (file.bad())
    {
        throw std::runtime_error("ReadFileToString: read error on file: " + path);
    }
    return ss.str();
}

// Find the value substring after "key": in a flat JSON object.
// Returns the raw value token (before any trailing comma/newline/space).
static std::string FindRawValue(const std::string& json, const std::string& key)
{
    // Search for "key" followed by optional whitespace and colon
    std::string searchKey = "\"" + key + "\"";
    size_t keyPos = json.find(searchKey);
    while (keyPos != std::string::npos)
    {
        size_t afterKey = keyPos + searchKey.size();
        // Skip whitespace
        while (afterKey < json.size() && (json[afterKey] == ' ' || json[afterKey] == '\t' ||
               json[afterKey] == '\r' || json[afterKey] == '\n'))
        {
            ++afterKey;
        }
        if (afterKey < json.size() && json[afterKey] == ':')
        {
            ++afterKey;
            // Skip whitespace after colon
            while (afterKey < json.size() && (json[afterKey] == ' ' || json[afterKey] == '\t' ||
                   json[afterKey] == '\r' || json[afterKey] == '\n'))
            {
                ++afterKey;
            }
            // Now afterKey points to the start of the value
            size_t valueStart = afterKey;
            // Find end: comma, newline, closing brace (handle quoted strings separately)
            if (valueStart < json.size() && json[valueStart] == '"')
            {
                // String value — find closing quote, handling escape sequences
                size_t p = valueStart + 1;
                while (p < json.size())
                {
                    if (json[p] == '\\')
                    {
                        p += 2; // skip escaped character
                    }
                    else if (json[p] == '"')
                    {
                        break;
                    }
                    else
                    {
                        ++p;
                    }
                }
                // Return including quotes
                return json.substr(valueStart, p - valueStart + 1);
            }
            else
            {
                // Non-string value — read until comma, newline, or closing brace
                size_t p = valueStart;
                while (p < json.size() && json[p] != ',' && json[p] != '\n' &&
                       json[p] != '\r' && json[p] != '}' && json[p] != ']')
                {
                    ++p;
                }
                // Trim trailing whitespace
                size_t end = p;
                while (end > valueStart && (json[end-1] == ' ' || json[end-1] == '\t'))
                {
                    --end;
                }
                return json.substr(valueStart, end - valueStart);
            }
        }
        // Not a key:value pattern, search further
        keyPos = json.find(searchKey, keyPos + 1);
    }
    return "";
}

std::string JsonExtractString(const std::string& json, const std::string& key)
{
    std::string raw = FindRawValue(json, key);
    if (raw.size() >= 2 && raw.front() == '"' && raw.back() == '"')
    {
        // Unescape basic escape sequences
        std::string result;
        result.reserve(raw.size());
        for (size_t i = 1; i + 1 < raw.size(); ++i)
        {
            if (raw[i] == '\\' && i + 2 < raw.size())
            {
                char next = raw[i + 1];
                if (next == '"')  { result += '"';  ++i; }
                else if (next == '\\') { result += '\\'; ++i; }
                else if (next == '/') { result += '/';  ++i; }
                else if (next == 'n') { result += '\n'; ++i; }
                else if (next == 'r') { result += '\r'; ++i; }
                else if (next == 't') { result += '\t'; ++i; }
                else { result += raw[i]; }
            }
            else
            {
                result += raw[i];
            }
        }
        return result;
    }
    return "";
}

int64_t JsonExtractInt(const std::string& json, const std::string& key, int64_t defaultVal)
{
    std::string raw = FindRawValue(json, key);
    if (raw.empty())
    {
        return defaultVal;
    }
    // Strip quotes if present (shouldn't be for int, but defensive)
    if (raw.front() == '"') return defaultVal;
    try
    {
        return static_cast<int64_t>(std::stoll(raw));
    }
    catch (...)
    {
        return defaultVal;
    }
}

double JsonExtractDouble(const std::string& json, const std::string& key, double defaultVal)
{
    std::string raw = FindRawValue(json, key);
    if (raw.empty())
    {
        return defaultVal;
    }
    if (raw.front() == '"') return defaultVal;
    try
    {
        return std::stod(raw);
    }
    catch (...)
    {
        return defaultVal;
    }
}

bool JsonExtractBool(const std::string& json, const std::string& key, bool defaultVal)
{
    std::string raw = FindRawValue(json, key);
    if (raw == "true")  return true;
    if (raw == "false") return false;
    return defaultVal;
}

} // namespace Mina::Training
