#include "OpenRouterValidation.hpp"

#include "AIHttpUtils.hpp"

#include <algorithm>
#include <cctype>
#include <set>

namespace Slic3r {
namespace OpenRouter {
namespace {

bool is_object_with_only(const ValidationJson& value, const std::vector<std::string>& allowed)
{
    if (!value.is_object())
        return false;
    for (auto it = value.begin(); it != value.end(); ++it) {
        if (std::find(allowed.begin(), allowed.end(), it.key()) == allowed.end())
            return false;
    }
    return true;
}

bool require_fields(const ValidationJson& value, const std::vector<std::string>& required, std::string& error, const char* what)
{
    for (const std::string& key : required) {
        if (!value.contains(key)) {
            error = std::string(what) + " is missing required field '" + key + "'";
            return false;
        }
    }
    return true;
}

std::string json_string(const ValidationJson& object, const std::string& key)
{
    if (!object.is_object() || !object.contains(key) || !object.at(key).is_string())
        return {};
    return object.at(key).get<std::string>();
}

bool parse_text_json(const std::string& content, ValidationJson& parsed, std::string& error, const char* what)
{
    try {
        parsed = ValidationJson::parse(content);
    } catch (const std::exception& exc) {
        error = std::string(what) + " returned invalid JSON: " + exc.what();
        return false;
    } catch (...) {
        error = std::string(what) + " returned invalid JSON";
        return false;
    }
    return true;
}

bool description_for_feature(const std::string& feature, AIProviderKind provider, std::string& reason, bool& supported)
{
    const std::string f = AIHttp::LowerCopy(AIHttp::TrimCopy(feature));
    const bool is_chat = f == "chat" || f == "ai_chat" || f == "parameter_diff";
    const bool is_cloud = f == "cloud" || f == "ai_cloud" || f == "support" || f == "zseam";
    const bool is_monitor = f == "print_monitor" || f == "monitor";
    const bool is_creation = f == "creation" || f == "ai_creation" || f == "model_generation" || f == "prompt_enhancement";

    if (provider == AIProviderKind::Disabled) {
        reason = "AI provider is disabled for this feature";
        supported = false;
        return true;
    }
    if (provider == AIProviderKind::Unknown) {
        reason = "Unknown AI provider";
        supported = false;
        return true;
    }

    supported = true;
    if (is_chat) {
        if (provider == AIProviderKind::Pollinations) {
            reason = "Pollinations provides 3D generation, not chat. Choose OpenRouter or Creality cloud for chat.";
            supported = false;
        }
    } else if (is_monitor) {
        if (provider != AIProviderKind::OpenRouter) {
            reason = "Print monitoring requires OpenRouter. Choose OpenRouter for print monitoring.";
            supported = false;
        }
    } else if (is_creation) {
        if (provider == AIProviderKind::Creality) {
            reason = "Prompt enhancement via Creality cloud is not available; the original prompt is used unchanged.";
            supported = false;
        }
    } else if (is_cloud) {
        // Creality, OpenRouter and Pollinations (generation) are all handled
        // by their respective cloud/creation paths.
        supported = true;
    }
    return true;
}

size_t approx_message_chars(const ValidationJson& message)
{
    try {
        return message.dump().size();
    } catch (...) {
        return 0;
    }
}

ValidationJson add_usage_recursive(const ValidationJson& totals, const ValidationJson& add)
{
    if (totals.is_object() && add.is_object()) {
        ValidationJson out = totals;
        for (auto it = add.begin(); it != add.end(); ++it) {
            const std::string key = it.key();
            if (out.contains(key))
                out[key] = add_usage_recursive(out.at(key), it.value());
            else
                out[key] = it.value();
        }
        return out;
    }
    if (totals.is_number() && add.is_number()) {
        if (totals.is_number_float() || add.is_number_float())
            return totals.get<double>() + add.get<double>();
        return totals.get<long long>() + add.get<long long>();
    }
    return add;
}

std::string usage_number(const ValidationJson& usage, const char* key)
{
    if (!usage.is_object() || !usage.contains(key))
        return {};
    const ValidationJson& value = usage.at(key);
    if (value.is_number_unsigned())
        return std::to_string(value.get<unsigned long long>());
    if (value.is_number_integer())
        return std::to_string(value.get<long long>());
    if (value.is_number_float()) {
        const double number = value.get<double>();
        // Costs are fractional; token counts are integral floats from some providers.
        const bool integral = number == static_cast<double>(static_cast<long long>(number));
        return integral ? std::to_string(static_cast<long long>(number)) : value.dump();
    }
    return {};
}

} // namespace

AIProviderKind ParseAIProvider(const std::string& raw)
{
    const std::string value = AIHttp::LowerCopy(AIHttp::TrimCopy(raw));
    if (value.empty() || value == "creality" || value == "creality_cloud" || value == "cloud")
        return AIProviderKind::Creality;
    if (value == "openrouter" || value == "api_key" || value == "byok")
        return AIProviderKind::OpenRouter;
    if (value == "pollinations")
        return AIProviderKind::Pollinations;
    if (value == "disabled" || value == "none" || value == "off")
        return AIProviderKind::Disabled;
    return AIProviderKind::Unknown;
}

ProviderDecision DecideAIProvider(const std::string& feature, const std::string& specific, const std::string& general)
{
    ProviderDecision decision;
    const std::string specific_trimmed = AIHttp::TrimCopy(specific);
    const std::string general_trimmed = AIHttp::TrimCopy(general);
    decision.effective_raw = !specific_trimmed.empty() ? specific_trimmed : general_trimmed;
    decision.provider = ParseAIProvider(decision.effective_raw);
    description_for_feature(feature, decision.provider, decision.reason, decision.supported);
    return decision;
}

const std::vector<std::string>& SupportedSupportTypes()
{
    static const std::vector<std::string> types = {
        "tree", "normal", "tree(auto)", "tree(manual)", "normal(auto)", "normal(manual)"};
    return types;
}

bool ValidateSupportRecommendations(const ValidationJson& parsed,
                                    const std::map<std::string, std::string>& known_names,
                                    std::vector<SupportRecommendation>& out,
                                    std::string& error)
{
    out.clear();
    error.clear();
    if (!parsed.is_object() || !parsed.contains("recommendations") || !parsed.at("recommendations").is_array()) {
        error = "Output must contain a recommendations array; no changes were applied.";
        return false;
    }
    if (parsed.size() != 1) {
        error = "Output contains unknown top-level fields; no changes were applied.";
        return false;
    }

    static const std::vector<std::string> allowed_fields = {"object_id", "part_name", "enable_support", "support_type"};
    const std::vector<std::string>& allowed_types = SupportedSupportTypes();
    std::set<std::string> seen;

    for (const ValidationJson& recommendation : parsed.at("recommendations")) {
        if (!recommendation.is_object()) {
            error = "Returned a non-object recommendation; no changes were applied.";
            return false;
        }
        if (!is_object_with_only(recommendation, allowed_fields)) {
            error = "Returned a recommendation with unknown fields; no changes were applied.";
            return false;
        }
        if (!require_fields(recommendation, allowed_fields, error, "Recommendation"))
            return false;
        if (!recommendation.at("object_id").is_string() || !recommendation.at("part_name").is_string() ||
            !recommendation.at("support_type").is_string()) {
            error = "Returned a recommendation with invalid field types; no changes were applied.";
            return false;
        }
        const ValidationJson& enable = recommendation.at("enable_support");
        if (!enable.is_number_integer() && !enable.is_number_unsigned()) {
            error = "Returned invalid enable_support; no changes were applied.";
            return false;
        }

        SupportRecommendation rec;
        rec.object_id = recommendation.at("object_id").get<std::string>();
        rec.part_name = recommendation.at("part_name").get<std::string>();
        rec.support_type = recommendation.at("support_type").get<std::string>();
        if (enable.is_number_unsigned()) {
            const unsigned long long raw = enable.get<unsigned long long>();
            if (raw > 1) {
                error = "Returned invalid enable_support; no changes were applied.";
                return false;
            }
            rec.enable_support = static_cast<int>(raw);
        } else {
            rec.enable_support = enable.get<int>();
        }

        const auto known = known_names.find(rec.object_id);
        if (known == known_names.end()) {
            error = "Returned unknown object_id '" + rec.object_id + "'; no changes were applied.";
            return false;
        }
        if (known->second != rec.part_name) {
            error = "Returned a part_name that does not match object_id '" + rec.object_id + "'; no changes were applied.";
            return false;
        }
        if (!seen.insert(rec.object_id).second) {
            error = "Returned duplicate object_id '" + rec.object_id + "'; no changes were applied.";
            return false;
        }
        if (rec.enable_support != 0 && rec.enable_support != 1) {
            error = "Returned invalid enable_support; no changes were applied.";
            return false;
        }
        if (std::find(allowed_types.begin(), allowed_types.end(), rec.support_type) == allowed_types.end()) {
            error = "Returned invalid support_type; no changes were applied.";
            return false;
        }
        out.push_back(std::move(rec));
    }
    return true;
}

bool ValidateSupportRecommendationsText(const std::string& content,
                                        const std::map<std::string, std::string>& known_names,
                                        std::vector<SupportRecommendation>& out,
                                        std::string& error)
{
    ValidationJson parsed;
    if (!parse_text_json(content, parsed, error, "OpenRouter"))
        return false;
    return ValidateSupportRecommendations(parsed, known_names, out, error);
}

bool ValidateZseamRecommendations(const ValidationJson& parsed,
                                  const std::map<std::string, std::string>& known_names,
                                  std::map<std::string, std::string>& sides,
                                  std::string& error)
{
    sides.clear();
    error.clear();
    if (!parsed.is_object() || !parsed.contains("recommendations") || !parsed.at("recommendations").is_array() || parsed.size() != 1) {
        error = "Returned invalid Z-seam structure; no changes were applied.";
        return false;
    }
    static const std::vector<std::string> allowed_fields = {"object_id", "part_name", "seam_side"};
    static const std::set<std::string> allowed_sides = {"+x", "-x", "+y", "-y"};

    for (const ValidationJson& recommendation : parsed.at("recommendations")) {
        if (!recommendation.is_object()) {
            error = "Returned invalid Z-seam recommendation; no changes were applied.";
            return false;
        }
        if (!is_object_with_only(recommendation, allowed_fields)) {
            error = "Returned unknown Z-seam fields; no changes were applied.";
            return false;
        }
        if (!require_fields(recommendation, allowed_fields, error, "Z-seam recommendation"))
            return false;
        if (!recommendation.at("object_id").is_string() || !recommendation.at("part_name").is_string() ||
            !recommendation.at("seam_side").is_string()) {
            error = "Returned invalid Z-seam field types; no changes were applied.";
            return false;
        }
        const std::string object_id = recommendation.at("object_id").get<std::string>();
        const std::string part_name = recommendation.at("part_name").get<std::string>();
        const std::string side = recommendation.at("seam_side").get<std::string>();
        const auto known = known_names.find(object_id);
        if (known == known_names.end()) {
            error = "Returned unknown Z-seam object_id; no changes were applied.";
            return false;
        }
        if (known->second != part_name) {
            error = "Returned a Z-seam part_name mismatch; no changes were applied.";
            return false;
        }
        if (!allowed_sides.count(side)) {
            error = "Returned invalid Z-seam side; no changes were applied.";
            return false;
        }
        if (!sides.emplace(object_id, side).second) {
            error = "Returned duplicate Z-seam object_id; no changes were applied.";
            return false;
        }
    }
    return true;
}

bool ValidateZseamRecommendationsText(const std::string& content,
                                      const std::map<std::string, std::string>& known_names,
                                      std::map<std::string, std::string>& sides,
                                      std::string& error)
{
    ValidationJson parsed;
    if (!parse_text_json(content, parsed, error, "OpenRouter"))
        return false;
    return ValidateZseamRecommendations(parsed, known_names, sides, error);
}

bool ParsePrintMonitorAnalysis(const ValidationJson& parsed, ValidationJson& analysis, std::string& error)
{
    analysis = ValidationJson::object();
    error.clear();
    static const std::vector<std::string> required = {"failed", "confidence", "severity", "issue", "recommendation", "requires_human_check"};
    bool valid = parsed.is_object() && parsed.size() == required.size();
    for (const std::string& key : required)
        valid = valid && parsed.contains(key);
    if (valid) {
        valid = parsed.at("failed").is_boolean() && parsed.at("confidence").is_number() &&
                parsed.at("severity").is_string() && parsed.at("issue").is_string() &&
                parsed.at("recommendation").is_string() && parsed.at("requires_human_check").is_boolean();
    }
    if (valid) {
        const double confidence = parsed.at("confidence").get<double>();
        valid = confidence >= 0.0 && confidence <= 1.0;
    }
    if (valid) {
        static const std::set<std::string> severities = {"none", "low", "medium", "high", "critical"};
        valid = severities.count(parsed.at("severity").get<std::string>()) != 0;
    }
    if (!valid) {
        error = "Print monitor returned invalid analysis.";
        return false;
    }
    analysis = parsed;
    return true;
}

bool ParsePrintMonitorAnalysisText(const std::string& content, ValidationJson& analysis, std::string& error)
{
    ValidationJson parsed;
    if (!parse_text_json(content, parsed, error, "Print monitor")) {
        error = "Print monitor returned invalid JSON.";
        return false;
    }
    return ParsePrintMonitorAnalysis(parsed, analysis, error);
}

std::vector<std::string> ParseModelList(const std::string& text)
{
    std::vector<std::string> out;
    std::set<std::string> seen;
    std::string current;
    const auto flush = [&]() {
        const std::string value = AIHttp::TrimCopy(current);
        current.clear();
        if (!value.empty() && seen.insert(value).second)
            out.push_back(value);
    };
    for (char ch : text) {
        if (ch == ',' || ch == ';' || ch == '\n')
            flush();
        else
            current += ch;
    }
    flush();
    return out;
}

void TrimChatHistory(std::vector<ValidationJson>& messages, size_t max_messages, size_t max_approx_chars)
{
    if (messages.size() <= 1)
        return;
    const bool has_system = messages.front().is_object() && messages.front().value("role", std::string()) == "system";
    const size_t first_kept = has_system ? 1 : 0;

    size_t total_chars = 0;
    for (size_t i = first_kept; i < messages.size(); ++i)
        total_chars += approx_message_chars(messages[i]);

    size_t begin = first_kept;
    while (begin < messages.size()) {
        const size_t kept_messages = messages.size() - begin + first_kept;
        if (kept_messages <= std::max<size_t>(max_messages, first_kept) && total_chars <= max_approx_chars)
            break;
        total_chars -= approx_message_chars(messages[begin]);
        ++begin;
    }
    if (begin == first_kept)
        return;
    std::vector<ValidationJson> trimmed;
    trimmed.reserve(messages.size() - begin + first_kept);
    if (has_system)
        trimmed.push_back(messages.front());
    for (size_t i = begin; i < messages.size(); ++i)
        trimmed.push_back(messages[i]);
    messages = std::move(trimmed);
}

ValidationJson AddUsageTotals(const ValidationJson& totals, const ValidationJson& add)
{
    if (!add.is_object())
        return totals.is_object() ? totals : ValidationJson::object();
    if (!totals.is_object())
        return add;
    return add_usage_recursive(totals, add);
}

std::string UsageSummary(const ValidationJson& usage)
{
    if (!usage.is_object() || usage.empty())
        return {};
    std::string out;
    const auto append = [&](const std::string& part) {
        if (part.empty())
            return;
        if (!out.empty())
            out += ", ";
        out += part;
    };
    const std::string total = usage_number(usage, "total_tokens");
    const std::string prompt = usage_number(usage, "prompt_tokens");
    const std::string completion = usage_number(usage, "completion_tokens");
    if (!total.empty())
        append("total tokens " + total);
    else if (!prompt.empty() || !completion.empty())
        append("prompt tokens " + prompt + ", completion tokens " + completion);
    const std::string cost = usage_number(usage, "cost");
    if (!cost.empty())
        append("cost " + cost);
    return out.empty() ? std::string() : "Usage: " + out;
}

void StreamParser::Feed(const std::string& chunk)
{
    m_buffer += chunk;
    size_t line_start = 0;
    while (true) {
        const size_t newline = m_buffer.find('\n', line_start);
        if (newline == std::string::npos)
            break;
        std::string line = m_buffer.substr(line_start, newline - line_start);
        line_start = newline + 1;
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        const std::string trimmed = AIHttp::TrimCopy(line);
        if (trimmed.rfind("data:", 0) != 0)
            continue;
        const std::string payload = AIHttp::TrimCopy(trimmed.substr(5));
        if (payload.empty())
            continue;
        if (payload == "[DONE]") {
            m_done = true;
            continue;
        }
        try {
            m_events.push_back(ValidationJson::parse(payload));
        } catch (...) {
            // Partial/corrupt frame: the HTTP layer will surface a truncated
            // completion via finish_reason handling in the caller.
        }
    }
    m_buffer.erase(0, line_start);
}

std::vector<ValidationJson> StreamParser::TakeEvents()
{
    std::vector<ValidationJson> out;
    out.swap(m_events);
    return out;
}

void ApplyStreamDelta(const ValidationJson& event, StreamAccumulator& acc)
{
    if (!event.is_object() || !event.contains("choices") || !event.at("choices").is_array() || event.at("choices").empty())
        return;
    const ValidationJson& choice = event.at("choices").at(0);
    if (!choice.is_object())
        return;
    const std::string finish = json_string(choice, "finish_reason");
    if (!finish.empty())
        acc.finish_reason = finish;
    if (event.contains("usage") && event.at("usage").is_object())
        acc.usage = event.at("usage");
    if (!choice.contains("delta") || !choice.at("delta").is_object())
        return;
    const ValidationJson& delta = choice.at("delta");
    const std::string content = json_string(delta, "content");
    acc.content += content;
    // Reasoning models stream thinking separately from the answer text.
    acc.reasoning += json_string(delta, "reasoning_content");
    acc.reasoning += json_string(delta, "reasoning");
    if (!delta.contains("tool_calls") || !delta.at("tool_calls").is_array())
        return;
    for (const ValidationJson& call : delta.at("tool_calls")) {
        if (!call.is_object())
            continue;
        long index = 0;
        if (call.contains("index") && call.at("index").is_number())
            index = call.at("index").get<long>();
        StreamToolCall& slot = acc.tool_calls[index];
        const std::string id = json_string(call, "id");
        if (!id.empty())
            slot.id = id;
        if (call.contains("function") && call.at("function").is_object()) {
            const ValidationJson& fn = call.at("function");
            const std::string name = json_string(fn, "name");
            if (!name.empty())
                slot.name = name;
            slot.arguments += json_string(fn, "arguments");
        }
    }
}

} // namespace OpenRouter
} // namespace Slic3r
