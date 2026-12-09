#include <catch2/catch.hpp>

#include "slic3r/Utils/OpenRouterChatAgent.hpp"

using Slic3r::OpenRouter::CollectToolsRequiringConfirmation;
using Slic3r::OpenRouter::ConvertSlicerTools;
using Slic3r::OpenRouter::SanitizeToolArguments;
using json = nlohmann::json;

TEST_CASE("Creality tools convert to OpenRouter function tools without invented capabilities", "[OpenRouterAgent]")
{
    json tools = json::array({
        {{"name", "get_slicer_state"}, {"description", "state"}, {"requires_confirm", false}, {"inputSchema", {{"type","object"},{"properties",json::object()},{"x-original-type","none"}}}},
        {{"name", "apply_config"}, {"title", "Apply"}, {"description", "apply"}, {"requires_confirm", true}, {"inputSchema", {{"type","object"},{"properties",{{"<key>",{{"type","string"},{"default_text","x"}}}}}}}},
    });
    json converted = ConvertSlicerTools(tools);
    REQUIRE(converted.size() == 2);
    CHECK(converted[0].at("type") == "function");
    CHECK(converted[0].at("function").at("name") == "get_slicer_state");
    CHECK(converted[0].at("function").at("parameters").at("properties").is_object());
    CHECK(!converted[0].at("function").at("parameters").contains("x-original-type"));
    CHECK(converted[1].at("function").at("parameters").at("properties").at("<key>").contains("type"));
    CHECK(!converted[1].at("function").at("parameters").at("properties").at("<key>").contains("default_text"));
}

TEST_CASE("Model cannot set confirmation printing or safety bypass flags", "[OpenRouterAgent]")
{
    json args = {
        {"direct_start_print", true},
        {"skip_local_confirmation", true},
        {"safety_confirmed", true},
        {"dispatch_mode", "host_direct_start"},
        {"print_halt", true},
        {"force", true},
        {"layer_height", 0.2},
    };
    json safe = SanitizeToolArguments("send_to_printer", args, false);
    CHECK(!safe.at("direct_start_print").get<bool>());
    CHECK(!safe.at("safety_confirmed").get<bool>());
    CHECK(!safe.contains("skip_local_confirmation"));
    CHECK(!safe.contains("dispatch_mode"));
    CHECK(!safe.contains("print_halt"));
    CHECK(!safe.contains("force"));
    CHECK(safe.at("layer_height") == 0.2);

    safe = SanitizeToolArguments("send_to_printer", args, true);
    CHECK(!safe.at("direct_start_print").get<bool>());
    CHECK(safe.at("safety_confirmed").get<bool>());
    // Confirmation permits a send workflow, but never direct-start printing
    // unless a separate native route explicitly grants it; this agent does not.
    CHECK(!safe.at("direct_start_print").get<bool>());
}

TEST_CASE("Confirmation requirements come from native catalog not model arguments", "[OpenRouterAgent]")
{
    json tools = json::array({
        {{"name", "get_slicer_state"}, {"requires_confirm", false}},
        {{"name", "apply_config"}, {"requires_confirm", true}},
        {{"name", "auto_orient"}}, // hard-coded dangerous mutation remains protected
        {{"name", nullptr}},
        {{"name", "malformed"}, {"title", nullptr}, {"description", "ok"}},
    });
    const auto requires_confirmation = CollectToolsRequiringConfirmation(tools);
    CHECK(!requires_confirmation.count("get_slicer_state"));
    CHECK(requires_confirmation.count("apply_config"));
    CHECK(requires_confirmation.count("auto_orient"));
    CHECK(requires_confirmation.count("malformed") == 0); // no dangerous/read-only classification invented
    CHECK(!ConvertSlicerTools(tools).empty());
}
