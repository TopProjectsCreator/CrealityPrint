#ifndef slic3r_OpenRouterClient_hpp_
#define slic3r_OpenRouterClient_hpp_

#include "nlohmann/json.hpp"
#include "OpenRouterValidation.hpp"

#include <atomic>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace Slic3r {

class AppConfig;

namespace OpenRouter {

using json = nlohmann::json;

struct Config
{
    std::string api_key;
    std::string model;
    std::string base_url = "https://openrouter.ai/api/v1";
    std::string referer;
    std::string title = "Creality Print";
    long timeout_seconds = 120;
    // Optional model fallbacks tried by the provider when `model` is
    // unavailable (sent as OpenRouter's `models` array). Empty = primary only.
    std::vector<std::string> model_fallbacks;
    // Retry budget for transient provider failures (429/5xx). 0 disables.
    int max_retries = 2;
    long retry_base_ms = 1000;
    // UI-configured generation defaults (0 / -1 = per-call-site defaults).
    int default_max_tokens = 0;
    double default_temperature = -1.0;
    // When set and flagged, the request is cancelled between/within attempts.
    std::shared_ptr<const std::atomic<bool>> cancel_flag;
};

struct ToolCall
{
    std::string id;
    std::string name;
    std::string arguments; // OpenRouter returns a JSON string.
};

struct ChatCompletionRequest
{
    std::vector<json> messages;
    json tools = json::array();
    json response_format;
    json model_fallbacks = json::array();
    bool parallel_tool_calls = false;
    bool stream = false;
    int max_tokens = 0;
    double temperature = -1.0;
    // Streamed content-delta callback (invoked on the transport thread).
    std::function<void(const std::string&)> on_content_delta;
    // Streamed reasoning-delta callback (invoked on the transport thread).
    std::function<void(const std::string&)> on_reasoning_delta;
    std::shared_ptr<const std::atomic<bool>> cancel_flag;
};

struct ChatCompletionResult
{
    bool success = false;
    int http_status = 0;
    std::string error;
    std::string content;
    std::string reasoning;
    std::string refusal;
    std::string finish_reason;
    std::vector<ToolCall> tool_calls;
    json raw = json::object();
    json usage = json::object();
};

struct ModelInfo
{
    std::string id;
    std::string name;
    std::string description;
    long context_length = 0;
    bool supports_tools = false;
    bool supports_vision = false;
    bool supports_json = false;
    bool supports_json_schema = false;
    bool paid_only = false;
    json raw = json::object();
};

// Pure protocol helpers; these are intentionally testable without network access.
json BuildChatCompletionPayload(const Config& config, const ChatCompletionRequest& request);
ChatCompletionResult ParseChatCompletion(const json& response);
std::vector<ModelInfo> ParseModels(const json& response);
std::string ScrubSecret(std::string text, const std::string& secret);
json ScrubSecretJson(json value, const std::string& secret);
std::string TrimTrailingSlash(std::string value);
std::string ChatCompletionsUrl(const std::string& base_url);
std::string ModelsUrl(const std::string& base_url);

ChatCompletionResult ChatCompletion(const Config& config, const ChatCompletionRequest& request);
ChatCompletionResult AnalyzePrintFailure(const Config& config, const std::string& image_data_url, const json& print_state = json::object());
std::vector<ModelInfo> ListModels(const Config& config);
// As ListModels, but reports why listing failed (scrubbed) and the HTTP status.
std::vector<ModelInfo> ListModelsEx(const Config& config, std::string& error, int& http_status);
// Actionable message for a non-2xx provider response (secret-scrubbed).
std::string HttpErrorMessage(int status, const std::string& body, const std::string& secret);

Config FromEnvironment(const std::string& model = {});
Config FromAppConfig(const AppConfig* app_config, const std::string& feature, const std::string& model = {});
bool FeatureUsesOpenRouter(const AppConfig* app_config, const std::string& feature);
std::string ResolveFeatureModel(const AppConfig* app_config, const std::string& feature, const std::string& fallback = {});

// Single entry point every feature should use: provider decision matrix
// (specific setting -> general default -> Creality) plus the resolved
// OpenRouter config (keychain/env key, per-feature model, comma-separated
// fallbacks, generation defaults) for that feature.
struct ResolvedConfig
{
    ProviderDecision decision;
    Config config;
};
ResolvedConfig ResolveFeatureConfig(const AppConfig* app_config, const std::string& feature, const std::string& model = {});

} // namespace OpenRouter
} // namespace Slic3r

#endif
