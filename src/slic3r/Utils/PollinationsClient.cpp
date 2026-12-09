#include "PollinationsClient.hpp"

#include "AIHttpUtils.hpp"
#include "Http.hpp"
#include "SecretStore.hpp"
#include "libslic3r/AppConfig.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <sstream>
#include <thread>

namespace Slic3r {
namespace Pollinations {
namespace {

std::string query_escape(const std::string& value)
{
    return Slic3r::Http::url_encode(value);
}

std::string trim_copy(std::string value)
{
    const auto is_space = [](unsigned char ch) { return std::isspace(ch) != 0; };
    value.erase(value.begin(), std::find_if_not(value.begin(), value.end(), is_space));
    value.erase(std::find_if_not(value.rbegin(), value.rend(), is_space).base(), value.end());
    return value;
}

std::string lower_copy(std::string value)
{
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });
    return value;
}

void append_query(std::string& query, const std::string& name, const std::string& value)
{
    if (value.empty())
        return;
    query += query.empty() ? "?" : "&";
    query += query_escape(name);
    query += "=";
    query += query_escape(value);
}

bool secure_url(const std::string& raw_url, bool allow_local_http = true)
{
    const std::string url = trim_copy(raw_url);
    if (url.empty())
        return false;
    const auto scheme_pos = url.find("://");
    if (scheme_pos == std::string::npos || scheme_pos == 0)
        return false;
    const std::string scheme = lower_copy(url.substr(0, scheme_pos));
    const std::string rest = url.substr(scheme_pos + 3);
    const auto authority_end = rest.find_first_of("/?#");
    const std::string authority = rest.substr(0, authority_end);
    if (authority.empty() || authority.find('@') != std::string::npos)
        return false;
    if (rest.find('#') != std::string::npos)
        return false;
    if (scheme == "https")
        return true;
    if (scheme != "http" || !allow_local_http)
        return false;
    std::string host;
    if (authority.front() == '[') {
        const auto close = authority.find(']');
        if (close == std::string::npos)
            return false;
        host = lower_copy(authority.substr(1, close - 1));
    } else {
        const auto colon = authority.find(':');
        host = lower_copy(authority.substr(0, colon));
    }
    return host == "localhost" || host == "127.0.0.1" || host == "::1";
}

bool is_cancelled(const Config3D& config)
{
    return config.cancel_flag && config.cancel_flag->load();
}

// Interruptible sleep used by polling: wakes early when cancelled.
void sleep_cancellable(const Config3D& config, long delay_ms)
{
    for (long slept = 0; slept < delay_ms; slept += 100) {
        if (is_cancelled(config))
            return;
        std::this_thread::sleep_for(std::chrono::milliseconds(std::min(100L, delay_ms - slept)));
    }
}

Result3D http_get_3d(const std::string& url, bool authorization, const std::string& api_key, long timeout_seconds)
{
    Result3D result;
    if (!secure_url(url, true)) {
        result.error = "Output URL must use HTTPS, or HTTP only for localhost/127.0.0.1/::1";
        return result;
    }

    int http_status = 0;
    std::string transport_error;
    try {
        Slic3r::Http http = Slic3r::Http::get(url);
        http.clear_header().header("Accept", "model/gltf-binary, image/*, application/octet-stream, application/json");
        if (authorization && !trim_copy(api_key).empty())
            http.header("Authorization", "Bearer " + trim_copy(api_key));
        http.timeout_connect(30)
            .timeout_max(timeout_seconds > 0 ? timeout_seconds : 1200)
            .size_limit(512 * 1024 * 1024)
            .on_complete([&](std::string response_body, unsigned status) {
                http_status = static_cast<int>(status);
                result.body = std::move(response_body);
            })
            .on_error([&](std::string response_body, std::string error, unsigned status) {
                http_status = static_cast<int>(status);
                result.body.clear(); // error pages are diagnostics, not generated model data
                transport_error = ScrubSecret(error.empty() ? std::move(response_body) : std::move(error), api_key);
            })
            .perform_sync();
    } catch (const std::exception& exc) {
        result.error = ScrubSecret(exc.what(), api_key);
        return result;
    }

    result.http_status = http_status;
    result.success = http_status >= 200 && http_status < 300 && transport_error.empty() && !result.body.empty();
    if (!result.success)
        result.error = !transport_error.empty() ? transport_error : "No output returned";
    return result;
}

} // namespace

std::string ScrubSecret(std::string text, const std::string& secret)
{
    // Shared implementation (AIHttpUtils) so every AI client scrubs identically.
    return AIHttp::ScrubSecretText(std::move(text), secret);
}

std::string TrimTrailingSlash(std::string value)
{
    while (!value.empty() && value.back() == '/')
        value.pop_back();
    return value;
}

std::string Build3DUrl(const Config3D& config)
{
    std::string base_url = trim_copy(config.base_url);
    std::string base = TrimTrailingSlash(base_url.empty() ? std::string("https://gen.pollinations.ai") : base_url);
    // Image-only models don't need a prompt, but Pollinations requires the path
    // segment; use a harmless non-empty placeholder just as its docs recommend.
    const std::string prompt = config.prompt.empty() ? std::string("no_prompt_for_trellis_needed") : config.prompt;
    std::string url = base + "/3d/" + query_escape(prompt);

    std::string query;
    append_query(query, "model", config.model.empty() ? std::string("hyper3d/rodin-2.5") : config.model);
    append_query(query, "resolution", config.resolution);
    if (config.seed >= 0)
        append_query(query, "seed", std::to_string(config.seed));
    if (config.safe)
        append_query(query, "safe", "true");
    if (!config.image_urls.empty()) {
        std::string images;
        for (const std::string& image : config.image_urls) {
            if (image.empty())
                continue;
            if (!images.empty())
                images += ",";
            images += image;
        }
        append_query(query, "image", images);
    }

    return url + query;
}

bool IsGlb(const std::string& body)
{
    if (body.size() < 20 || std::memcmp(body.data(), "glTF", 4) != 0)
        return false;
    const unsigned char* bytes = reinterpret_cast<const unsigned char*>(body.data());
    const unsigned int version = static_cast<unsigned int>(bytes[4]) |
        (static_cast<unsigned int>(bytes[5]) << 8) |
        (static_cast<unsigned int>(bytes[6]) << 16) |
        (static_cast<unsigned int>(bytes[7]) << 24);
    if (version != 2)
        return false;
    const unsigned int declared_length = static_cast<unsigned int>(bytes[8]) |
        (static_cast<unsigned int>(bytes[9]) << 8) |
        (static_cast<unsigned int>(bytes[10]) << 16) |
        (static_cast<unsigned int>(bytes[11]) << 24);
    return declared_length == body.size();
}

Result3D Poll3D(const Config3D& config, const std::string& output_url, int max_attempts, int retry_seconds)
{
    Result3D result;
    if (trim_copy(output_url).empty()) {
        result.error = "No asynchronous output URL was supplied";
        return result;
    }
    std::string current_url = output_url;
    for (int attempt = 0; attempt < max_attempts; ++attempt) {
        if (is_cancelled(config)) {
            result.success = false;
            result.error = "Pollinations generation cancelled";
            return result;
        }
        if (config.on_status)
            config.on_status("Waiting for Pollinations to finish generating the model (attempt " + std::to_string(attempt + 1) + ")");
        result = http_get_3d(current_url, false, config.api_key, config.timeout_seconds);
        if (is_cancelled(config)) {
            result.success = false;
            result.error = "Pollinations generation cancelled";
            return result;
        }
        if (result.success) {
            if (IsGlb(result.body))
                return result;
            // A 2xx JSON body naming a download URL is an async hand-off, not
            // the model itself: follow it instead of returning non-GLB bytes.
            const std::string next_url = AIHttp::ExtractAsyncOutputUrl(result.body, {}, {});
            if (!next_url.empty() && next_url != current_url) {
                current_url = next_url;
                continue;
            }
            return result;
        }
        if (result.http_status == 202 || result.http_status == 204 || result.http_status == 404 || result.http_status == 425 || result.http_status == 429) {
            if (attempt + 1 < max_attempts) {
                const long base_ms = retry_seconds > 0 ? static_cast<long>(retry_seconds) * 1000L : 1000L;
                sleep_cancellable(config, AIHttp::RetryDelayMs(attempt, base_ms, 30000));
            }
            continue;
        }
        if (result.http_status >= 400)
            result.error = AIHttp::DescribeHttpError(result.http_status, result.body.empty() ? result.error : result.body, config.api_key);
        return result;
    }
    result.success = false;
    result.error = "Timed out waiting for Pollinations output";
    return result;
}

Result3D Generate3D(const Config3D& config)
{
    Result3D result;
    if (trim_copy(config.api_key).empty()) {
        result.error = "Pollinations API key is not configured";
        return result;
    }
    if (trim_copy(config.model).empty()) {
        result.error = "Pollinations 3D model is not selected";
        return result;
    }
    if (config.prompt.empty() && config.image_urls.empty()) {
        result.error = "Provide a prompt or reference image";
        return result;
    }

    const std::string base_url = trim_copy(config.base_url).empty() ? "https://gen.pollinations.ai" : trim_copy(config.base_url);
    if (!secure_url(base_url, true)) {
        result.error = "Pollinations base URL must use HTTPS, or HTTP only for localhost/127.0.0.1/::1";
        return result;
    }

    if (base_url.find('?') != std::string::npos || base_url.find('#') != std::string::npos) {
        result.error = "Pollinations base URL must not contain a query or fragment";
        return result;
    }

    if (is_cancelled(config)) {
        result.error = "Pollinations generation cancelled";
        return result;
    }
    if (config.on_status)
        config.on_status("Requesting Pollinations 3D generation");
    const std::string url = Build3DUrl(config);

    int http_status = 0;
    std::string transport_error;

    try {
        Slic3r::Http http = Slic3r::Http::get(url);
        http.clear_header()
            .header("Authorization", "Bearer " + trim_copy(config.api_key))
            .header("Accept", "model/gltf-binary, image/*, application/octet-stream, application/json")
            .timeout_connect(30)
            .timeout_max(config.timeout_seconds > 0 ? config.timeout_seconds : 1200)
            .size_limit(512 * 1024 * 1024)
            .on_header_callback([&](std::string headers) {
                // Header callback receives raw headers; inspect only safe response
                // fields and never log them (Set-Cookie or other tokens may appear).
                std::istringstream stream(headers);
                std::string line;
                while (std::getline(stream, line)) {
                    if (!line.empty() && line.back() == '\r')
                        line.pop_back();
                    const std::string::size_type colon = line.find(':');
                    if (colon == std::string::npos)
                        continue;
                    std::string name = line.substr(0, colon);
                    std::transform(name.begin(), name.end(), name.begin(), [](unsigned char ch) {
                        return static_cast<char>(std::tolower(ch));
                    });
                    std::string value = line.substr(colon + 1);
                    const auto first = value.find_first_not_of(" \t");
                    if (first != std::string::npos)
                        value = value.substr(first);
                    if (name == "content-type")
                        result.content_type = value;
                    else if (name == "location")
                        result.location_header = value;
                    else if (name == "link")
                        result.link_header = value;
                }
            })
            .on_complete([&](std::string response_body, unsigned status) {
                http_status = static_cast<int>(status);
                result.body = std::move(response_body);
            })
            .on_error([&](std::string response_body, std::string error, unsigned status) {
                http_status = static_cast<int>(status);
                result.body = std::move(response_body);
                transport_error = error;
            })
            .perform_sync();
    } catch (const std::exception& exc) {
        result.error = ScrubSecret(exc.what(), trim_copy(config.api_key));
        return result;
    }

    result.http_status = http_status;
    const bool has_body = !result.body.empty();
    const bool async_accepted = (http_status == 202 || http_status == 204) && transport_error.empty() && !has_body;
    result.output_url = AIHttp::ExtractAsyncOutputUrl(result.body, result.location_header, result.link_header);
    // Async is signalled by headers, by 202/204, or by a 2xx JSON body that
    // names a download URL instead of carrying GLB bytes.
    result.async_pending = !result.output_url.empty() && transport_error.empty() &&
                           (async_accepted || (http_status >= 200 && http_status < 300 && !IsGlb(result.body)));
    result.success = (http_status >= 200 && http_status < 300 && transport_error.empty() && (has_body || result.async_pending));
    if (!result.success) {
        result.error = !transport_error.empty() ? transport_error :
            (result.body.empty() ? "Pollinations returned an empty response" : result.body.substr(0, 4000));
        if (http_status >= 400)
            result.error = AIHttp::DescribeHttpError(http_status, result.error, trim_copy(config.api_key));
        else
            result.error = ScrubSecret(result.error, trim_copy(config.api_key));
    }
    if (is_cancelled(config)) {
        result.success = false;
        result.async_pending = false;
        result.error = "Pollinations generation cancelled";
    }
    return result;
}

Config3D ResolvePollinationsConfig(const AppConfig* app_config, bool image_mode,
                                   const std::string& prompt, const std::vector<std::string>& image_urls)
{
    const auto app_value = [app_config](const char* key) -> std::string {
        if (app_config == nullptr)
            return {};
        if (std::string(key) == "pollinations_api_key") {
            const std::string keychain_value = SecretStore::load(key);
            if (!keychain_value.empty())
                return keychain_value;
        }
        return trim_copy(app_config->get(key));
    };
    const auto env_value = [](const char* name) -> std::string {
        const char* value = std::getenv(name);
        return value == nullptr ? std::string() : trim_copy(value);
    };
    const auto first_nonempty = [](std::initializer_list<std::string> values) -> std::string {
        for (const std::string& value : values)
            if (!value.empty())
                return value;
        return {};
    };

    Config3D config;
    config.api_key = first_nonempty({app_value("pollinations_api_key"), env_value("POLLINATIONS_API_KEY")});
    config.base_url = first_nonempty({app_value("pollinations_base_url"), env_value("POLLINATIONS_BASE_URL"), config.base_url});
    config.prompt = prompt;
    config.image_urls = image_urls;
    config.model = image_mode
        ? first_nonempty({app_value("pollinations_image_to_3d_model"), app_value("pollinations_3d_model"),
                          env_value("POLLINATIONS_3D_MODEL"), std::string("microsoft/trellis-2")})
        : first_nonempty({app_value("pollinations_text_to_3d_model"), app_value("pollinations_3d_model"),
                          env_value("POLLINATIONS_3D_MODEL"), std::string("hyper3d/rodin-2.5")});
    config.resolution = app_value("pollinations_resolution");
    const std::string safe = AIHttp::LowerCopy(app_value("pollinations_safe"));
    config.safe = safe == "true" || safe == "1";
    const std::string seed_text = app_value("pollinations_seed");
    if (!seed_text.empty()) {
        try {
            config.seed = std::stol(seed_text);
        } catch (...) {
            config.seed = -1;
        }
    }
    return config;
}

} // namespace Pollinations
} // namespace Slic3r
