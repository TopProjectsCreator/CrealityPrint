#include "OpenRouterChatAgent.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <exception>
#include <utility>

namespace Slic3r {
namespace OpenRouter {
namespace {

std::string trim_copy(std::string value)
{
    const auto is_space = [](unsigned char ch) { return std::isspace(ch) != 0; };
    value.erase(value.begin(), std::find_if_not(value.begin(), value.end(), is_space));
    value.erase(std::find_if_not(value.rbegin(), value.rend(), is_space).base(), value.end());
    return value;
}

std::string json_string_or(const ChatJson& object, const std::string& key, const std::string& fallback = {})
{
    if (!object.is_object() || !object.contains(key) || object.at(key).is_null())
        return fallback;
    const ChatJson& value = object.at(key);
    return value.is_string() ? value.get<std::string>() : fallback;
}

std::string safe_dump(const ChatJson& value)
{
    return value.dump(512, ' ', false, ChatJson::error_handler_t::replace);
}

ChatJson sanitize_schema_node(const ChatJson& node)
{
    if (node.is_array()) {
        ChatJson out = ChatJson::array();
        for (const auto& item : node)
            out.push_back(sanitize_schema_node(item));
        return out;
    }
    if (!node.is_object())
        return node;

    ChatJson out = ChatJson::object();
    for (auto it = node.begin(); it != node.end(); ++it) {
        const std::string key = it.key();
        if (key == "x-original-type" || key == "default_text")
            continue;
        out[key] = sanitize_schema_node(it.value());
    }
    return out;
}

bool dangerous_tool(const std::string& name)
{
    static const std::set<std::string> names = {
        // Printing, device, and safety.
        "send_to_printer", "send_print", "print_control", "stop_printing", "pause_printing", "resume_printing",
        "move_print_head", "set_filament_type", "add_filament", "delete_filament", "auto_map_filaments",
        // Destructive model/project operations.
        "delete_model", "delete_plate", "new_project", "reset_config", "save_and_create_new_project",
        "clone_model", "split_model", "fill_bed", "auto_orient", "auto_arrange", "repair_mesh", "repair_model",
        "fix_model", "simplify_model", "arrange_single_plate", "arrange_all_plates", "arrange_current_plate",
        "arrange_all_plate", "arrange_all_plate_s", "set_object_color", "edit_plate_name",
        // Model movement/scaling and scene changes.
        "move_object", "rotate_object", "scale_object", "select_objects", "select_preset", "select_printer",
        "import_generated_model", "import_model", "import_model_from_search", "smart_model_import", "undo", "redo",
        // Configuration, slicing, export, and other mutations/output.
        "apply_config", "apply_param_patch", "set_config", "start_slice", "run_slice", "slice_plate",
        "export_gcode", "export_3mf", "save_project", "add_plate", "add_test_model", "open_model_library",
        "generate_3d_model",
    };
    return names.count(name) != 0;
}

bool read_only_tool(const std::string& name)
{
    static const std::set<std::string> names = {
        "get_slicer_state", "get_scene_diagnostics", "get_presets", "get_edited_config", "get_config_options",
        "get_project_3mf_context", "get_parameter_differences", "get_parameter_diff", "get_slice_result",
        "get_scene_warnings", "list_printers", "list_prints", "capture_model_views", "capture_device_camera_frame",
        "rendered_views", "recommend_model", "smart_model_search", "search_models", "query_model", "query_state",
        "analyze_print_failure", "print_monitor", "enhance_prompt", "suggest_prompt", "get_print_status",
    };
    if (names.count(name) != 0)
        return true;
    return name.find("get_") == 0 || name.find("list_") == 0 || name.find("query_") == 0 ||
           name.find("capture_") == 0 || name.find("analyze_") == 0;
}

std::string abnormal_finish_reason(const std::string& reason)
{
    static const std::set<std::string> abnormal = {
        "length", "content_filter", "content-filter", "error", "failed", "cancelled", "canceled",
        "safety", "blocked", "recitation", "refusal", "max_tokens", "max_output_tokens",
    };
    return abnormal.count(reason) != 0 ? reason : std::string();
}

ChatJson tool_error(const std::string& code, const std::string& message)
{
    return {{"success", false}, {"code", code}, {"message", message}};
}

} // namespace

ChatJson ConvertSlicerTools(const ChatJson& creality_tools)
{
    ChatJson out = ChatJson::array();
    if (!creality_tools.is_array())
        return out;

    for (const auto& item : creality_tools) {
        if (!item.is_object())
            continue;
        // Accept both the native catalogue shape ({name, inputSchema}) and
        // the already-converted OpenRouter shape ({type:function, function}).
        // Conversion is therefore idempotent: converting twice must not drop
        // every tool (regression guard for the MCP panel wiring).
        const ChatJson* function_obj = nullptr;
        std::string name = json_string_or(item, "name");
        if (name.empty() && item.contains("function") && item.at("function").is_object()) {
            function_obj = &item.at("function");
            name = json_string_or(*function_obj, "name");
        }
        if (name.empty())
            continue;

        ChatJson parameters = ChatJson::object();
        if (function_obj != nullptr && function_obj->contains("parameters") && function_obj->at("parameters").is_object())
            parameters = function_obj->at("parameters");
        else if (item.contains("inputSchema") && item.at("inputSchema").is_object())
            parameters = item.at("inputSchema");
        if (!parameters.contains("type"))
            parameters["type"] = "object";
        if (!parameters.contains("properties") || !parameters.at("properties").is_object())
            parameters["properties"] = ChatJson::object();
        parameters = sanitize_schema_node(parameters);

        std::string description = function_obj != nullptr ? json_string_or(*function_obj, "description") : std::string();
        if (description.empty())
            description = json_string_or(item, "description");
        if (description.empty())
            description = json_string_or(item, "title", name);

        out.push_back({
            {"type", "function"},
            {"function", {
                {"name", name},
                {"description", description},
                {"parameters", parameters},
            }},
        });
    }
    return out;
}

bool json_bool_field(const ChatJson& object, const std::string& key);

std::set<std::string> CollectToolsRequiringConfirmation(const ChatJson& creality_tools)
{
    std::set<std::string> result;
    if (!creality_tools.is_array())
        return result;
    for (const auto& item : creality_tools) {
        if (!item.is_object())
            continue;
        const std::string name = json_string_or(item, "name");
        if (name.empty())
            continue;
        if (json_bool_field(item, "requires_confirm") || json_bool_field(item, "requires_confirmation") ||
            json_bool_field(item, "always_require_confirmation") || dangerous_tool(name))
            result.insert(name);
    }
    return result;
}

// Keep JSON type checks explicit; malformed schemas must not terminate a chat.
bool json_bool_field(const ChatJson& object, const std::string& key)
{
    return object.is_object() && object.contains(key) && object.at(key).is_boolean() && object.at(key).get<bool>();
}

ChatJson SanitizeToolArguments(const std::string& tool_name, const ChatJson& arguments, bool confirmation_granted)
{
    ChatJson out = arguments.is_object() ? arguments : ChatJson::object();

    // The model cannot authorize itself or turn a confirmation-only route into
    // direct printing. Confirmation comes from a separate native user check.
    out.erase("skip_local_confirmation");
    out.erase("dispatch_mode");
    out.erase("print_halt");
    out.erase("force");
    out.erase("bypass_confirmation");
    out.erase("safety_confirmed");
    out.erase("direct_start_print");
    out.erase("requires_confirmation");
    out.erase("requires_confirm");
    out.erase("native_confirmation");
    out.erase("user_confirmed");
    out.erase("confirmation_granted");

    if (dangerous_tool(tool_name) || !read_only_tool(tool_name)) {
        if (tool_name == "send_to_printer") {
            out["direct_start_print"] = false;
            out["safety_confirmed"] = confirmation_granted;
        }
    }

    return out;
}

AgentResult ChatAgent::RunTurn(
    const Config& config,
    std::vector<ChatJson> messages,
    const ChatJson& user_message,
    const ToolExecutor& execute_tool,
    const Confirmation& confirm_tool) const
{
    AgentResult agent_result;
    if (trim_copy(config.api_key).empty()) {
        agent_result.error = "OpenRouter API key is not configured";
        return agent_result;
    }
    if (trim_copy(config.model).empty()) {
        agent_result.error = "OpenRouter model is not selected";
        return agent_result;
    }
    if (user_message.is_null() || user_message.empty() ||
        (user_message.is_string() && user_message.get<std::string>().empty())) {
        agent_result.error = "Message is empty";
        return agent_result;
    }
    if (!execute_tool) {
        agent_result.error = "No slicer tool executor is available";
        return agent_result;
    }

    const auto started = std::chrono::steady_clock::now();
    messages.push_back({{"role", "user"}, {"content", user_message}});

    const ChatJson openrouter_tools = ConvertSlicerTools(tools);
    std::set<std::string> known_tools;
    for (const auto& tool : openrouter_tools)
        known_tools.insert(tool.at("function").at("name").get<std::string>());

    int total_tool_calls = 0;
    for (int iteration = 0; iteration < max_tool_iterations; ++iteration) {
        if (cancel_flag && cancel_flag->load()) {
            agent_result.error = "OpenRouter agent request cancelled";
            agent_result.history = messages;
            agent_result.tool_iterations = iteration;
            return agent_result;
        }
        const auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - started).count();
        if (max_runtime_seconds > 0 && elapsed > max_runtime_seconds) {
            agent_result.error = "OpenRouter agent exceeded its runtime limit";
            agent_result.history = messages;
            return agent_result;
        }

        ChatCompletionRequest request;
        request.messages = messages;
        request.tools = openrouter_tools;
        request.parallel_tool_calls = false;
        request.max_tokens = max_tokens_override > 0 ? max_tokens_override
                             : (config.default_max_tokens > 0 ? config.default_max_tokens : 8192);
        request.temperature = temperature_override >= 0.0 ? temperature_override : config.default_temperature;
        request.stream = stream;
        request.on_content_delta = on_content_delta;
        request.on_reasoning_delta = on_reasoning_delta;
        request.cancel_flag = cancel_flag;
        if (!fallback_models.empty()) {
            request.model_fallbacks = ChatJson::array();
            for (const std::string& fallback : fallback_models)
                if (!fallback.empty())
                    request.model_fallbacks.push_back(fallback);
        }

        Config effective_config = config;
        if (max_runtime_seconds > 0) {
            const long remaining = max_runtime_seconds - static_cast<long>(elapsed);
            if (remaining <= 0) {
                agent_result.error = "OpenRouter agent exceeded its runtime limit";
                agent_result.history = messages;
                return agent_result;
            }
            const long request_timeout = effective_config.timeout_seconds > 0 ? effective_config.timeout_seconds : 120;
            effective_config.timeout_seconds = std::min(request_timeout, remaining);
        }

        ChatCompletionResult response;
        try {
            response = completion ? completion(effective_config, request) : ChatCompletion(effective_config, request);
        } catch (const std::exception& exc) {
            agent_result.error = ScrubSecret(exc.what(), config.api_key);
            agent_result.history = messages;
            return agent_result;
        } catch (...) {
            agent_result.error = "Unknown OpenRouter agent error";
            agent_result.history = messages;
            return agent_result;
        }

        if (!response.success) {
            agent_result.error = ScrubSecret(response.error.empty() ? "OpenRouter request failed" : response.error, config.api_key);
            agent_result.history = messages;
            return agent_result;
        }
        agent_result.usage = AddUsageTotals(agent_result.usage, response.usage);
        agent_result.reasoning += response.reasoning;

        // A provider refusal is not a successful answer. A truncated response is
        // never safe to return or to use as a complete tool call.
        if (!response.refusal.empty()) {
            agent_result.error = ScrubSecret(response.refusal, config.api_key);
            agent_result.history = messages;
            return agent_result;
        }
        if (response.finish_reason == "length") {
            agent_result.error = "OpenRouter output was truncated; no tools were run for this turn";
            agent_result.history = messages;
            return agent_result;
        }
        if (const std::string abnormal = abnormal_finish_reason(response.finish_reason); !abnormal.empty()) {
            agent_result.error = "OpenRouter completion ended abnormally: " + abnormal;
            agent_result.history = messages;
            return agent_result;
        }

        ChatJson assistant = {{"role", "assistant"}, {"content", response.content}};
        if (!response.tool_calls.empty()) {
            ChatJson calls = ChatJson::array();
            for (const ToolCall& call : response.tool_calls) {
                calls.push_back({
                    {"id", call.id},
                    {"type", "function"},
                    {"function", {{"name", call.name}, {"arguments", call.arguments}}},
                });
            }
            assistant["tool_calls"] = calls;
        }
        messages.push_back(assistant);

        if (response.tool_calls.empty()) {
            agent_result.success = true;
            agent_result.content = response.content;
            agent_result.history = messages;
            agent_result.tool_iterations = iteration;
            return agent_result;
        }

        if (static_cast<int>(response.tool_calls.size()) > max_tool_calls_per_turn) {
            agent_result.error = "OpenRouter returned too many tool calls; no calls from this response were run";
            agent_result.history = messages;
            return agent_result;
        }

        // Validate the entire response before executing any call. A malformed or
        // excessive multi-call response cannot partially mutate the slicer.
        for (const ToolCall& call : response.tool_calls) {
            if (call.id.empty() || call.name.empty()) {
                agent_result.error = "OpenRouter returned an incomplete tool call; no calls from this response were run";
                agent_result.history = messages;
                return agent_result;
            }
            try {
                ChatJson check = call.arguments.empty() ? ChatJson::object() : ChatJson::parse(call.arguments);
                if (!check.is_object()) {
                    agent_result.error = "OpenRouter tool arguments must be a JSON object; no calls from this response were run";
                    agent_result.history = messages;
                    return agent_result;
                }
            } catch (...) {
                agent_result.error = "OpenRouter returned invalid JSON tool arguments; no calls from this response were run";
                agent_result.history = messages;
                return agent_result;
            }
        }

        for (const ToolCall& call : response.tool_calls) {
            if (++total_tool_calls > max_tool_iterations * max_tool_calls_per_turn) {
                agent_result.error = "OpenRouter agent exceeded total tool-call limit";
                agent_result.history = messages;
                return agent_result;
            }

            ChatJson args = ChatJson::object();
            bool args_valid = true;
            try {
                args = call.arguments.empty() ? ChatJson::object() : ChatJson::parse(call.arguments);
                if (!args.is_object())
                    args_valid = false;
            } catch (...) {
                args_valid = false;
            }

            ChatJson result;
            bool confirmation_granted = false;
            const bool confirmation_required =
                requires_confirmation.count(call.name) != 0 ||
                always_require_confirmation.count(call.name) != 0 ||
                dangerous_tool(call.name) ||
                !read_only_tool(call.name);

            if (disabled_tools.count(call.name) != 0) {
                result = tool_error("TOOL_DISABLED", "Tool is disabled in this provider mode.");
            } else if (known_tools.count(call.name) == 0) {
                result = tool_error("UNSUPPORTED_TOOL", "Unknown tool: " + call.name);
            } else if (!args_valid) {
                result = tool_error("INVALID_ARGUMENTS", "Tool arguments must be a JSON object.");
            } else {
                // Native confirmation, never model-supplied `safety_confirmed`.
                // Remove model confirmation fields before showing/forwarding arguments.
                const ChatJson confirmation_args = SanitizeToolArguments(call.name, args, false);
                if (confirmation_required) {
                    try {
                        confirmation_granted = confirm_tool ? confirm_tool(call.name, confirmation_args) : false;
                    } catch (const std::exception& exc) {
                        result = tool_error("CONFIRMATION_ERROR", ScrubSecret(exc.what(), config.api_key));
                        result["request_id"] = call.id;
                        messages.push_back({{"role", "tool"}, {"tool_call_id", call.id}, {"name", call.name}, {"content", safe_dump(result)}});
                        continue;
                    } catch (...) {
                        result = tool_error("CONFIRMATION_ERROR", "Native confirmation failed.");
                        result["request_id"] = call.id;
                        messages.push_back({{"role", "tool"}, {"tool_call_id", call.id}, {"name", call.name}, {"content", safe_dump(result)}});
                        continue;
                    }
                } else {
                    confirmation_granted = true;
                }

                if (confirmation_required && !confirmation_granted) {
                    result = tool_error("CONFIRMATION_REJECTED", "User confirmation is required.");
                } else {
                    const ChatJson safe_args = SanitizeToolArguments(call.name, args, confirmation_granted);
                    try {
                        result = execute_tool(call.name, safe_args);
                    } catch (const std::exception& exc) {
                        result = tool_error("TOOL_ERROR", ScrubSecret(exc.what(), config.api_key));
                    } catch (...) {
                        result = tool_error("TOOL_ERROR", "Unknown slicer tool error.");
                    }
                    if (!result.is_object())
                        result = {{"success", result}};
                }
            }

            result["request_id"] = call.id;
            std::string serialized_result;
            try {
                serialized_result = safe_dump(result);
            } catch (const std::exception& exc) {
                serialized_result = safe_dump(tool_error("TOOL_ERROR", ScrubSecret(exc.what(), config.api_key)));
            } catch (...) {
                serialized_result = safe_dump(tool_error("TOOL_ERROR", "Tool result could not be serialized."));
            }
            serialized_result = ScrubSecret(serialized_result, config.api_key);
            messages.push_back({
                {"role", "tool"},
                {"tool_call_id", call.id},
                {"name", call.name},
                {"content", serialized_result},
            });
        }
    }

    agent_result.error = "OpenRouter agent reached its tool-iteration limit";
    agent_result.history = messages;
    agent_result.tool_iterations = max_tool_iterations;
    return agent_result;
}

} // namespace OpenRouter
} // namespace Slic3r