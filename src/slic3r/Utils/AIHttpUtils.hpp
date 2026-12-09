#ifndef slic3r_AIHttpUtils_hpp_
#define slic3r_AIHttpUtils_hpp_

// Shared, dependency-free helpers for the BYOK AI clients (OpenRouter and
// Pollinations). Header-only on purpose: both clients and the slicer bridge
// log redactor must scrub secrets and describe HTTP failures identically,
// and the pure helpers need to be unit-testable without any GUI/HTTP stack.

#include "nlohmann/json.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <string>
#include <vector>

namespace Slic3r {
namespace AIHttp {

inline std::string TrimCopy(std::string value)
{
    const auto is_space = [](unsigned char ch) { return std::isspace(ch) != 0; };
    const auto begin = std::find_if_not(value.begin(), value.end(), is_space);
    const auto end = std::find_if_not(value.rbegin(), value.rend(), is_space).base();
    if (begin >= end)
        return {};
    return std::string(begin, end);
}

inline std::string LowerCopy(std::string value)
{
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });
    return value;
}

// Single secret-scrubbing implementation used by every AI client and by log
// redaction. Redacts the exact secret and any Bearer credential, and caps
// diagnostic length so a provider error body cannot flood logs/UI.
inline std::string ScrubSecretText(std::string text, const std::string& secret)
{
    constexpr const char* kReplacement = "[REDACTED]";
    if (!secret.empty()) {
        std::string::size_type pos = 0;
        while ((pos = text.find(secret, pos)) != std::string::npos) {
            text.replace(pos, secret.size(), kReplacement);
            pos += std::char_traits<char>::length(kReplacement);
        }
    }
    const std::string marker = "Bearer ";
    std::string::size_type pos = 0;
    while ((pos = text.find(marker, pos)) != std::string::npos) {
        const std::string::size_type begin = pos + marker.size();
        std::string::size_type end = begin;
        while (end < text.size() && !std::isspace(static_cast<unsigned char>(text[end])) && text[end] != '"' && text[end] != '\'')
            ++end;
        if (end > begin) {
            text.replace(begin, end - begin, kReplacement);
            pos = begin + std::char_traits<char>::length(kReplacement);
        } else {
            pos = begin;
        }
    }
    if (text.size() > 4000)
        text.resize(4000);
    return text;
}

// Exponential backoff with a cap. A provider-supplied Retry-After (seconds)
// wins when present; the cap always wins over both so a hostile or buggy
// upstream cannot stall the UI/worker indefinitely.
inline long RetryDelayMs(int attempt, long base_ms = 1000, long cap_ms = 30000, long retry_after_seconds = -1)
{
    const long capped_base = std::max(0L, std::min(base_ms, cap_ms));
    if (retry_after_seconds >= 0) {
        const unsigned long long wanted = static_cast<unsigned long long>(retry_after_seconds) * 1000ULL;
        return static_cast<long>(std::min<unsigned long long>(wanted, static_cast<unsigned long long>(std::max(0L, cap_ms))));
    }
    const int shift = std::max(0, std::min(attempt, 10));
    const unsigned long long delay = static_cast<unsigned long long>(capped_base) << shift;
    return static_cast<long>(std::min<unsigned long long>(delay, static_cast<unsigned long long>(std::max(0L, cap_ms))));
}

// Parses a Retry-After header value. Integer-seconds form only; the HTTP-date
// form is intentionally ignored (treated as "no hint") rather than guessed.
inline long ParseRetryAfterSeconds(const std::string& value)
{
    const std::string trimmed = TrimCopy(value);
    if (trimmed.empty() || !std::isdigit(static_cast<unsigned char>(trimmed.front())))
        return -1;
    char* end = nullptr;
    const long parsed = std::strtol(trimmed.c_str(), &end, 10);
    return parsed < 0 ? -1 : parsed;
}

inline bool IsRetryableHttpStatus(int status)
{
    return status == 429 || status == 500 || status == 502 || status == 503 || status == 504;
}

// Turns a bare HTTP status + provider body into an actionable message.
// The body snippet is secret-scrubbed and truncated.
inline std::string DescribeHttpError(int status, const std::string& body, const std::string& secret)
{
    std::string snippet = ScrubSecretText(TrimCopy(body), secret);
    if (snippet.size() > 300)
        snippet.resize(300);
    std::string headline;
    switch (status) {
    case 400: headline = "Bad request"; break;
    case 401:
    case 403: headline = "Authentication failed (check the API key and provider settings)"; break;
    case 402: headline = "Insufficient provider balance or credits"; break;
    case 404: headline = "Model or endpoint not found (check the model ID and base URL)"; break;
    case 429: headline = "Rate limited by the provider; retry shortly"; break;
    case 500:
    case 502:
    case 503:
    case 504: headline = "Provider server error; retry shortly"; break;
    default:
        if (status >= 500)
            headline = "Provider server error; retry shortly";
        else if (status >= 400)
            headline = "Provider request failed";
        else
            headline = "Provider request failed";
        break;
    }
    std::string out = headline + " (HTTP " + std::to_string(status) + ")";
    if (!snippet.empty())
        out += ": " + snippet;
    return out;
}

// Extracts an asynchronous result URL from response headers or a JSON body.
// Header values win; a JSON body is probed for the documented key spellings;
// a bare URL body is accepted as a last resort.
inline std::string ExtractAsyncOutputUrl(const std::string& body, const std::string& location_header, const std::string& link_header)
{
    const std::string location = TrimCopy(location_header);
    if (!location.empty())
        return location;
    const std::string link = TrimCopy(link_header);
    const auto link_begin = link.find('<');
    if (link_begin != std::string::npos) {
        const auto link_end = link.find('>', link_begin + 1);
        if (link_end != std::string::npos && link_end > link_begin + 1)
            return link.substr(link_begin + 1, link_end - link_begin - 1);
    }

    const std::string trimmed = TrimCopy(body);
    if (trimmed.empty())
        return {};
    if (trimmed.front() == '{') {
        try {
            const nlohmann::json parsed = nlohmann::json::parse(trimmed);
            const char* keys[] = {"url", "output_url", "outputUrl", "download_url", "result_url"};
            for (const char* key : keys) {
                if (parsed.is_object() && parsed.contains(key) && parsed.at(key).is_string()) {
                    const std::string url = TrimCopy(parsed.at(key).get<std::string>());
                    if (!url.empty())
                        return url;
                }
            }
            if (parsed.is_object() && parsed.contains("result") && parsed.at("result").is_object()) {
                const nlohmann::json& result = parsed.at("result");
                for (const char* key : keys) {
                    if (result.contains(key) && result.at(key).is_string()) {
                        const std::string url = TrimCopy(result.at(key).get<std::string>());
                        if (!url.empty())
                            return url;
                    }
                }
            }
        } catch (...) {
            // Not JSON after all; fall through to the bare-URL check.
        }
        return {};
    }
    const std::string lowered = LowerCopy(trimmed.substr(0, 8));
    if (lowered.rfind("https://", 0) == 0 || lowered.rfind("http://", 0) == 0) {
        const auto end = trimmed.find_first_of(" \t\r\n");
        return trimmed.substr(0, end);
    }
    return {};
}

} // namespace AIHttp
} // namespace Slic3r

#endif // slic3r_AIHttpUtils_hpp_
