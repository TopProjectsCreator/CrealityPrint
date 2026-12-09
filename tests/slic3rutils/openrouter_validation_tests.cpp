#include <catch2/catch.hpp>

#include "slic3r/Utils/AIHttpUtils.hpp"
#include "slic3r/Utils/OpenRouterChatAgent.hpp"
#include "slic3r/Utils/OpenRouterValidation.hpp"
#include "slic3r/Utils/SecretStore.hpp"

#include <atomic>
#include <deque>
#include <memory>

using Slic3r::OpenRouter::ChatAgent;
using Slic3r::OpenRouter::ChatCompletionResult;
using Slic3r::OpenRouter::Config;
using Slic3r::OpenRouter::ToolCall;
using json = nlohmann::json;

TEST_CASE("Provider decision matrix per feature", "[AIProvider]")
{
    using namespace Slic3r::OpenRouter;
    auto chat_pollinations = DecideAIProvider("chat", "pollinations", "openrouter");
    CHECK(!chat_pollinations.supported);
    CHECK(chat_pollinations.provider == AIProviderKind::Pollinations);

    auto chat_byok_inherit = DecideAIProvider("chat", "", "byok");
    CHECK(chat_byok_inherit.supported);
    CHECK(chat_byok_inherit.provider == AIProviderKind::OpenRouter);

    auto monitor_creality = DecideAIProvider("print_monitor", "creality", "");
    CHECK(!monitor_creality.supported);

    auto cloud_default = DecideAIProvider("cloud", "", "");
    CHECK(cloud_default.supported);
    CHECK(cloud_default.provider == AIProviderKind::Creality);

    auto disabled = DecideAIProvider("chat", "disabled", "openrouter");
    CHECK(!disabled.supported);
    CHECK(disabled.provider == AIProviderKind::Disabled);

    auto unknown = DecideAIProvider("chat", "carrier-pigeon", "");
    CHECK(!unknown.supported);
    CHECK(unknown.provider == AIProviderKind::Unknown);
}

TEST_CASE("Support and Z-seam recommendation validation", "[AIProvider]")
{
    using namespace Slic3r::OpenRouter;
    const std::map<std::string, std::string> known{{"object_index:0", "Bracket"}};
    std::string error;

    std::vector<SupportRecommendation> out;
    REQUIRE(ValidateSupportRecommendationsText(
        R"json({"recommendations":[{"object_id":"object_index:0","part_name":"Bracket","enable_support":1,"support_type":"tree(auto)"}]})json",
        known, out, error));
    REQUIRE(out.size() == 1);
    CHECK(out[0].enable_support == 1);

    // Unknown object, name mismatch, extra field, bad enum: all rejected whole.
    CHECK(!ValidateSupportRecommendationsText(
        R"json({"recommendations":[{"object_id":"evil","part_name":"Bracket","enable_support":1,"support_type":"tree"}]})json",
        known, out, error));
    CHECK(!ValidateSupportRecommendationsText(
        R"json({"recommendations":[{"object_id":"object_index:0","part_name":"Other","enable_support":1,"support_type":"tree"}]})json",
        known, out, error));
    CHECK(!ValidateSupportRecommendationsText(
        R"json({"recommendations":[{"object_id":"object_index:0","part_name":"Bracket","enable_support":1,"support_type":"tree","extra":1}]})json",
        known, out, error));
    CHECK(!ValidateSupportRecommendationsText(
        R"json({"recommendations":[{"object_id":"object_index:0","part_name":"Bracket","enable_support":1,"support_type":"banana"}]})json",
        known, out, error));

    std::map<std::string, std::string> sides;
    REQUIRE(ValidateZseamRecommendationsText(
        R"json({"recommendations":[{"object_id":"object_index:0","part_name":"Bracket","seam_side":"-y"}]})json",
        known, sides, error));
    CHECK(sides.at("object_index:0") == "-y");
    CHECK(!ValidateZseamRecommendationsText(
        R"json({"recommendations":[{"object_id":"object_index:0","part_name":"Bracket","seam_side":"diagonal"}]})json",
        known, sides, error));
}

TEST_CASE("Print monitor analysis validation", "[AIProvider]")
{
    using namespace Slic3r::OpenRouter;
    json analysis;
    std::string error;
    REQUIRE(ParsePrintMonitorAnalysisText(
        R"json({"failed":true,"confidence":0.9,"severity":"high","issue":"spaghetti","recommendation":"stop","requires_human_check":true})json",
        analysis, error));
    CHECK(analysis.at("failed").get<bool>());

    CHECK(!ParsePrintMonitorAnalysisText(
        R"json({"failed":true,"confidence":2.0,"severity":"high","issue":"x","recommendation":"y","requires_human_check":true})json",
        analysis, error));
    CHECK(!ParsePrintMonitorAnalysisText(
        R"json({"failed":true,"confidence":0.5,"severity":"bogus","issue":"x","recommendation":"y","requires_human_check":true})json",
        analysis, error));
    CHECK(!ParsePrintMonitorAnalysisText(R"json({"failed":true})json", analysis, error));
    CHECK(!ParsePrintMonitorAnalysisText("not json", analysis, error));
}

TEST_CASE("Streamed completion parsing and accumulation", "[AIProvider]")
{
    using namespace Slic3r::OpenRouter;
    StreamParser parser;
    parser.Feed("data: {\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\n");
    parser.Feed("data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"plan: \",\"content\":\"lo\",\"tool_calls\":[{\"index\":0,\"id\":\"c1\",\"function\":{\"name\":\"get_slicer_state\",\"arguments\":\"{}\"}}]},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n");
    StreamAccumulator acc;
    for (const json& event : parser.TakeEvents())
        ApplyStreamDelta(event, acc);
    CHECK(acc.content == "Hello");
    CHECK(acc.reasoning == "plan: ");
    CHECK(acc.finish_reason == "stop");
    REQUIRE(acc.tool_calls.size() == 1);
    CHECK(acc.tool_calls.at(0).name == "get_slicer_state");
    CHECK(parser.done());
}

TEST_CASE("Retry delay, HTTP error description and async URL extraction", "[AIProvider]")
{
    CHECK(Slic3r::AIHttp::RetryDelayMs(0, 1000, 30000) == 1000);
    CHECK(Slic3r::AIHttp::RetryDelayMs(3, 1000, 30000) == 8000);
    CHECK(Slic3r::AIHttp::RetryDelayMs(9, 1000, 30000) == 30000);
    CHECK(Slic3r::AIHttp::RetryDelayMs(0, 1000, 30000, 120) == 30000);
    CHECK(Slic3r::AIHttp::ParseRetryAfterSeconds(" 17 ") == 17);
    CHECK(Slic3r::AIHttp::ParseRetryAfterSeconds("Wed, 01 Jan 2026 00:00:00 GMT") == -1);
    CHECK(Slic3r::AIHttp::IsRetryableHttpStatus(429));
    CHECK(!Slic3r::AIHttp::IsRetryableHttpStatus(401));

    const std::string auth = Slic3r::AIHttp::DescribeHttpError(401, "bad key sk-secret", "sk-secret");
    CHECK(auth.find("Authentication failed") != std::string::npos);
    CHECK(auth.find("sk-secret") == std::string::npos);
    CHECK(Slic3r::AIHttp::DescribeHttpError(402, "", "").find("credits") != std::string::npos);
    CHECK(Slic3r::AIHttp::DescribeHttpError(404, "", "").find("not found") != std::string::npos);

    CHECK(Slic3r::AIHttp::ExtractAsyncOutputUrl(R"json({"output_url":"https://x/y.glb"})json", "", "") == "https://x/y.glb");
    CHECK(Slic3r::AIHttp::ExtractAsyncOutputUrl("", "https://hdr/y.glb", "") == "https://hdr/y.glb");
    CHECK(Slic3r::AIHttp::ExtractAsyncOutputUrl("https://bare/y.glb", "", "") == "https://bare/y.glb");
}

TEST_CASE("Model list parsing, usage totals and history trimming", "[AIProvider]")
{
    using namespace Slic3r::OpenRouter;
    const auto models = ParseModelList(" a, b ; a\n c ");
    REQUIRE(models.size() == 3);
    CHECK(models[0] == "a");

    const json totals = AddUsageTotals(json{{"total_tokens", 10}}, json{{"total_tokens", 5}, {"cost", 0.25}});
    CHECK(totals.at("total_tokens").get<int>() == 15);
    CHECK(UsageSummary(totals).find("total tokens 15") != std::string::npos);

    std::vector<json> hist;
    hist.push_back(json{{"role", "system"}, {"content", "s"}});
    hist.push_back(json{{"role", "user"}, {"content", "x"}});
    hist.push_back(json{{"role", "user"}, {"content", std::string(5000, 'y')}});
    TrimChatHistory(hist, 3, 100000);
    CHECK(hist.size() <= 3);
    CHECK(hist.front().value("role", std::string()) == "system");
}

namespace {
ChatCompletionResult fake_tool_result(const std::string& name, const std::string& args, int tokens)
{
    ChatCompletionResult r;
    r.success = true;
    r.finish_reason = "tool_calls";
    r.usage = json{{"total_tokens", tokens}};
    r.tool_calls.push_back(ToolCall{"call_1", name, args});
    return r;
}
ChatCompletionResult fake_text_result(const std::string& text, int tokens)
{
    ChatCompletionResult r;
    r.success = true;
    r.content = text;
    r.finish_reason = "stop";
    r.usage = json{{"total_tokens", tokens}};
    return r;
}
json agent_test_tools()
{
    return json::array({
        json{{"name", "get_slicer_state"}, {"description", "state"}, {"requires_confirm", false}, {"inputSchema", json{{"type", "object"}, {"properties", json::object()}}}},
        json{{"name", "apply_config"}, {"description", "apply"}, {"requires_confirm", true}, {"inputSchema", json{{"type", "object"}, {"properties", json::object()}}}},
        json{{"name", "generate_3d_model"}, {"description", "gen"}, {"inputSchema", json{{"type", "object"}, {"properties", json::object()}}}},
    });
}
} // namespace

TEST_CASE("ChatAgent RunTurn with injected fake completion", "[AIProvider]")
{
    Config cfg;
    cfg.api_key = "test-key";
    cfg.model = "test-model";
    const json tools = agent_test_tools();

    SECTION("tool conversion is idempotent") {
        const json once = Slic3r::OpenRouter::ConvertSlicerTools(tools);
        const json twice = Slic3r::OpenRouter::ConvertSlicerTools(once);
        CHECK(once.size() == 3);
        CHECK(twice.size() == 3);
        CHECK(twice.at(0).at("function").at("name") == "get_slicer_state");
        const auto required = Slic3r::OpenRouter::CollectToolsRequiringConfirmation(tools);
        CHECK(required.count("generate_3d_model") == 1);
        CHECK(required.count("get_slicer_state") == 0);
    }

    SECTION("read-only tool executes and usage accumulates") {
        std::deque<ChatCompletionResult> responses{fake_tool_result("get_slicer_state", "{}", 10), fake_text_result("done", 5)};
        ChatAgent agent;
        agent.tools = tools;
        agent.completion = [&responses](const Config&, const Slic3r::OpenRouter::ChatCompletionRequest&) {
            auto r = responses.front();
            responses.pop_front();
            return r;
        };
        int calls = 0;
        const auto result = agent.RunTurn(cfg, {}, json{{"role", "user"}, {"content", "hi"}},
                                          [&](const std::string& name, const json&) -> json {
                                              ++calls;
                                              CHECK(name == "get_slicer_state");
                                              return json{{"success", true}};
                                          });
        CHECK(result.success);
        CHECK(result.content == "done");
        CHECK(calls == 1);
        CHECK(result.usage.at("total_tokens").get<int>() == 15);
    }

    SECTION("rejected confirmation never executes a dangerous tool") {
        std::deque<ChatCompletionResult> responses{fake_tool_result("apply_config", R"json({"layer_height":0.2,"force":true})json", 3),
                                                   fake_text_result("understood", 2)};
        ChatAgent agent;
        agent.tools = tools;
        agent.completion = [&responses](const Config&, const Slic3r::OpenRouter::ChatCompletionRequest&) {
            auto r = responses.front();
            responses.pop_front();
            return r;
        };
        int calls = 0;
        const auto result = agent.RunTurn(cfg, {}, "go",
                                          [&](const std::string&, const json&) -> json {
                                              ++calls;
                                              return json{{"success", true}};
                                          },
                                          [&](const std::string& name, const json& args) -> bool {
                                              CHECK(name == "apply_config");
                                              CHECK(!args.contains("force"));
                                              return false;
                                          });
        CHECK(result.success);
        CHECK(calls == 0);
    }

    SECTION("pre-set cancellation fails before any completion") {
        ChatAgent agent;
        agent.tools = tools;
        agent.cancel_flag = std::make_shared<std::atomic<bool>>(true);
        agent.completion = [](const Config&, const Slic3r::OpenRouter::ChatCompletionRequest&) {
            return fake_text_result("never", 1);
        };
        const auto result = agent.RunTurn(cfg, {}, "go", [](const std::string&, const json&) -> json { return json{}; });
        CHECK(!result.success);
    }
}

TEST_CASE("SecretStore round-trip when a backend is available", "[AIProvider]")
{
    if (!Slic3r::SecretStore::available())
        return;
    const std::string key = "crealityprint_test_secret";
    REQUIRE(Slic3r::SecretStore::save(key, "test-value-123"));
    CHECK(Slic3r::SecretStore::load(key) == "test-value-123");
    CHECK(Slic3r::SecretStore::remove(key));
}
