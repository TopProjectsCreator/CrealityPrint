#include <catch2/catch.hpp>

#include "slic3r/Utils/OpenRouterClient.hpp"

using Slic3r::OpenRouter::BuildChatCompletionPayload;
using Slic3r::OpenRouter::ChatCompletionRequest;
using Slic3r::OpenRouter::Config;
using Slic3r::OpenRouter::ParseChatCompletion;
using Slic3r::OpenRouter::ParseModels;
using Slic3r::OpenRouter::ScrubSecret;
using json = nlohmann::json;

TEST_CASE("OpenRouter chat payload preserves model tools images JSON and overrides", "[OpenRouter]")
{
    Config config;
    config.model = "user-selected-model";

    ChatCompletionRequest request;
    request.messages = {{
        {"role", "user"},
        {"content", json::array({
            {{"type", "text"}, {"text", "Inspect this rendered view"}},
            {{"type", "image_url"}, {"image_url", {{"url", "data:image/png;base64,AA=="}}}},
        })},
    }};
    request.tools = json::array({
        {{"type", "function"}, {"function", {{"name", "get_slicer_state"}, {"description", "state"}, {"parameters", {{"type", "object"}}}}}},
    });
    request.response_format = {{"type", "json_object"}};

    const json payload = BuildChatCompletionPayload(config, request);
    CHECK(payload.at("model") == "user-selected-model");
    CHECK(payload.at("messages").at(0).at("content").size() == 2);
    CHECK(payload.at("tools").size() == 1);
    CHECK(payload.at("tool_choice") == "auto");
    CHECK(payload.at("response_format").at("type") == "json_object");
    CHECK(payload.at("stream") == false);
}

TEST_CASE("OpenRouter chat response parses content tools usage and errors", "[OpenRouter]")
{
    json call = {
        {"id", "call_1"},
        {"type", "function"},
        {"function", {{"name", "apply_param_patch"}, {"arguments", "{\"layer_height\":0.2}"}}},
    };
    json response = {
        {"choices", json::array({{{"finish_reason", "tool_calls"}, {"message", {{"content", nullptr}, {"tool_calls", json::array({call})}}}}})},
        {"usage", {{"total_tokens", 12}}},
    };

    const auto parsed = ParseChatCompletion(response);
    REQUIRE(parsed.success);
    REQUIRE(parsed.tool_calls.size() == 1);
    CHECK(parsed.tool_calls[0].id == "call_1");
    CHECK(parsed.tool_calls[0].name == "apply_param_patch");
    CHECK(json::parse(parsed.tool_calls[0].arguments).at("layer_height") == 0.2);
    CHECK(parsed.usage.at("total_tokens") == 12);
    CHECK(parsed.finish_reason == "tool_calls");

    auto text = ParseChatCompletion(json::parse(R"({"choices":[{"message":{"content":"ok"}}]})"));
    CHECK(text.content == "ok");

    // Reasoning is preserved separately from the answer (R1/o-series style),
    // including the reasoning_details array shape.
    auto reasoning = ParseChatCompletion(json::parse(
        R"json({"choices":[{"message":{"content":"answer","reasoning_content":"thinking aloud","reasoning_details":[{"type":"reasoning.text","text":" + more"}]}}]})json"));
    CHECK(reasoning.success);
    CHECK(reasoning.content == "answer");
    CHECK(reasoning.reasoning == "thinking aloud + more");
    CHECK(!ParseChatCompletion(json::parse(R"({"error":{"message":"bad"}})")).success);
    CHECK(!ParseChatCompletion(json::parse(R"({"choices":[]})")).success);
}

TEST_CASE("OpenRouter model listing exposes capabilities aliases source and selection data", "[OpenRouter]")
{
    json response = {{"data", json::array({
        {{"id", "a"}, {"name", "A"}, {"supported_parameters", {"tools", "response_format"}}, {"architecture", {{"input_modalities", {"text", "image"}}}}, {"context_length", 128000}},
        {{"id", "b"}, {"name", "B"}},
    })}};

    const auto models = ParseModels(response);
    REQUIRE(models.size() == 2);
    CHECK(models[0].id == "a");
    CHECK(models[0].supports_tools);
    CHECK(models[0].supports_json);
    CHECK(models[0].supports_vision);
    CHECK(models[0].context_length == 128000);
    CHECK(!models[1].supports_tools);
}

TEST_CASE("Secrets are redacted from diagnostics", "[OpenRouter]")
{
    const std::string secret = "sk-or-secret";
    const std::string dirty = "Authorization: Bearer abc123 " + secret;
    const std::string clean = ScrubSecret(dirty, secret);
    CHECK(clean.find(secret) == std::string::npos);
    CHECK(clean.find("abc123") == std::string::npos);
    CHECK(clean.find("[REDACTED]") != std::string::npos);
}

TEST_CASE("URLs preserve Creality defaults replacement but do not inject account headers", "[OpenRouter]")
{
    CHECK(Slic3r::OpenRouter::ChatCompletionsUrl("https://openrouter.ai/api/v1/") == "https://openrouter.ai/api/v1/chat/completions");
    CHECK(Slic3r::OpenRouter::ModelsUrl("https://openrouter.ai/api/v1/") == "https://openrouter.ai/api/v1/models");
}

TEST_CASE("OpenRouter explicit nulls wrong types and missing fields are safe", "[OpenRouter]")
{
    json response = {{"choices", json::array({{
        {"finish_reason", nullptr},
        {"message", {{"content", nullptr}, {"refusal", nullptr}}},
    }})}};
    const auto parsed = ParseChatCompletion(response);
    CHECK(!parsed.success);
    CHECK(parsed.content.empty());
    CHECK(parsed.refusal.empty());
    CHECK(parsed.finish_reason.empty());
    CHECK(!parsed.success);
}

TEST_CASE("OpenRouter malformed model entries do not poison valid models", "[OpenRouter]")
{
    json response = {{"data", json::array({
        {{"id", "good"}, {"name", nullptr}, {"description", nullptr}, {"architecture", nullptr}, {"supported_parameters", nullptr}, {"context_length", nullptr}, {"paid_only", nullptr}},
        {{"id", nullptr}},
        {{"id", "schema"}, {"supported_parameters", json::array({"structured_outputs"})}},
    })}};
    const auto models = ParseModels(response);
    REQUIRE(models.size() == 2);
    CHECK(models[0].id == "good");
    CHECK(models[0].name == "good");
    CHECK(!models[0].supports_json);
    CHECK(models[1].id == "schema");
    CHECK(models[1].supports_json_schema);
}

TEST_CASE("Recursive diagnostic scrubbing redacts nested credentials", "[OpenRouter]")
{
    const std::string secret = "sk-or-secret";
    json dirty = {{"error", {{"message", "Bearer abc123 " + secret}}}, {"nested", json::array({{{"key", secret}}})}};
    const json clean = Slic3r::OpenRouter::ScrubSecretJson(dirty, secret);
    const std::string serialized = clean.dump();
    CHECK(serialized.find(secret) == std::string::npos);
    CHECK(serialized.find("abc123") == std::string::npos);
}
