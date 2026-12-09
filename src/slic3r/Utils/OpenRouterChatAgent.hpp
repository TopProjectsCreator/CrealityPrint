#ifndef slic3r_OpenRouterChatAgent_hpp_
#define slic3r_OpenRouterChatAgent_hpp_

#include "nlohmann/json.hpp"
#include "OpenRouterClient.hpp"

#include <atomic>
#include <functional>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace Slic3r {
namespace OpenRouter {

using ChatJson = nlohmann::json;

// Convert Creality Print's native tool catalogue to OpenRouter function tools.
ChatJson ConvertSlicerTools(const ChatJson& creality_tools);
std::set<std::string> CollectToolsRequiringConfirmation(const ChatJson& creality_tools);

// Sanitize model arguments; safety/confirmation flags are never model-controlled.
ChatJson SanitizeToolArguments(const std::string& tool_name, const ChatJson& arguments, bool confirmation_granted);

struct AgentResult
{
    bool success = false;
    std::string error;
    std::string content;
    std::string reasoning;
    ChatJson history = ChatJson::array();
    int tool_iterations = 0;
    // Summed provider usage across every completion of this turn.
    ChatJson usage = ChatJson::object();
};

class ChatAgent
{
public:
    using ToolExecutor = std::function<ChatJson(const std::string& name, const ChatJson& arguments)>;
    using Confirmation = std::function<bool(const std::string& name, const ChatJson& arguments)>;
    // Transport seam: defaults to the real OpenRouter ChatCompletion. Tests
    // inject a fake so RunTurn's confirmation/limits logic is unit-testable.
    using Completion = std::function<ChatCompletionResult(const Config& config, const ChatCompletionRequest& request)>;

    ChatJson tools = ChatJson::array();
    std::set<std::string> requires_confirmation;
    std::set<std::string> always_require_confirmation;
    std::set<std::string> disabled_tools;
    int max_tool_iterations = 24;
    int max_tool_calls_per_turn = 16;
    long max_runtime_seconds = 300;
    // Optional overrides; 0 / -1 fall back to Config defaults, then built-ins.
    int max_tokens_override = 0;
    double temperature_override = -1.0;
    std::vector<std::string> fallback_models;
    // Streaming + cancellation plumbing (defaults preserve sync behavior).
    bool stream = false;
    std::function<void(const std::string&)> on_content_delta;
    std::function<void(const std::string&)> on_reasoning_delta;
    std::shared_ptr<const std::atomic<bool>> cancel_flag;
    Completion completion;

    AgentResult RunTurn(
        const Config& config,
        std::vector<ChatJson> messages,
        const ChatJson& user_message,
        const ToolExecutor& execute_tool,
        const Confirmation& confirm_tool = Confirmation()) const;
};

} // namespace OpenRouter
} // namespace Slic3r

#endif
