#ifndef slic3r_PollinationsClient_hpp_
#define slic3r_PollinationsClient_hpp_

#include <atomic>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace Slic3r {

class AppConfig;

namespace Pollinations {

struct Config3D
{
    std::string api_key;
    std::string base_url = "https://gen.pollinations.ai";
    std::string model = "hyper3d/rodin-2.5";
    std::string prompt;
    std::vector<std::string> image_urls;
    std::string resolution; // low, medium, high; only sent for models that support it.
    long seed = -1;
    bool safe = false;
    long timeout_seconds = 1200;
    // When set and flagged, generation/polling stops promptly.
    std::shared_ptr<const std::atomic<bool>> cancel_flag;
    // Human-readable stage updates (transport thread).
    std::function<void(const std::string&)> on_status;
};

struct Result3D
{
    bool success = false;
    int http_status = 0;
    std::string error;
    std::string body; // Binary GLB or provider response.
    std::string content_type;
    std::string location_header;
    std::string link_header;
    bool async_pending = false;
    std::string output_url;
};

std::string TrimTrailingSlash(std::string value);
std::string ScrubSecret(std::string text, const std::string& secret);
std::string Build3DUrl(const Config3D& config);
bool IsGlb(const std::string& body);
Result3D Poll3D(const Config3D& config, const std::string& output_url, int max_attempts = 120, int retry_seconds = 5);
Result3D Generate3D(const Config3D& config);

// Resolves key (keychain -> AppConfig -> env), base URL, per-mode model,
// resolution and safe flag for a text-to-3D or image-to-3D request.
Config3D ResolvePollinationsConfig(const AppConfig* app_config, bool image_mode,
                                   const std::string& prompt, const std::vector<std::string>& image_urls);

} // namespace Pollinations
} // namespace Slic3r

#endif
