#ifndef slic3r_OpenRouterValidation_hpp_
#define slic3r_OpenRouterValidation_hpp_

#include "nlohmann/json.hpp"

#include <map>
#include <string>
#include <vector>

namespace Slic3r {
namespace OpenRouter {

using ValidationJson = nlohmann::json;

// ---------------------------------------------------------------------------
// Provider routing (pure; no AppConfig/GUI dependency so it can be tested
// standalone). Feature-specific setting wins, then the general default,
// then Creality cloud.
// ---------------------------------------------------------------------------
enum class AIProviderKind { Creality, OpenRouter, Pollinations, Disabled, Unknown };

struct ProviderDecision
{
    AIProviderKind provider = AIProviderKind::Creality;
    // False when the provider cannot serve this feature at all, or the
    // feature is disabled. `reason` always explains a false value.
    bool supported = true;
    std::string reason;
    std::string effective_raw;
};

AIProviderKind ParseAIProvider(const std::string& raw);
ProviderDecision DecideAIProvider(const std::string& feature, const std::string& specific, const std::string& general);

// ---------------------------------------------------------------------------
// Structured-output validators. These were previously inline in
// AICloudServiceDialog / MCPToolCallsRegistration; extracted so the exact
// validation that gates model mutations is unit-testable.
// ---------------------------------------------------------------------------
struct SupportRecommendation
{
    std::string object_id;
    std::string part_name;
    int enable_support = -1;
    std::string support_type;
};

const std::vector<std::string>& SupportedSupportTypes();

// `known_names` maps the host-issued object_id to the part name captured in
// the scene snapshot. Any rule violation rejects the whole response.
bool ValidateSupportRecommendations(const ValidationJson& parsed,
                                    const std::map<std::string, std::string>& known_names,
                                    std::vector<SupportRecommendation>& out,
                                    std::string& error);
bool ValidateSupportRecommendationsText(const std::string& content,
                                        const std::map<std::string, std::string>& known_names,
                                        std::vector<SupportRecommendation>& out,
                                        std::string& error);

// Returns object_id -> seam side ("+x"/"-x"/"+y"/"-y").
bool ValidateZseamRecommendations(const ValidationJson& parsed,
                                  const std::map<std::string, std::string>& known_names,
                                  std::map<std::string, std::string>& sides,
                                  std::string& error);
bool ValidateZseamRecommendationsText(const std::string& content,
                                      const std::map<std::string, std::string>& known_names,
                                      std::map<std::string, std::string>& sides,
                                      std::string& error);

// Strict print-failure analysis shape shared by the monitor handler.
bool ParsePrintMonitorAnalysis(const ValidationJson& parsed, ValidationJson& analysis, std::string& error);
bool ParsePrintMonitorAnalysisText(const std::string& content, ValidationJson& analysis, std::string& error);

// ---------------------------------------------------------------------------
// Small config/chat helpers (pure).
// ---------------------------------------------------------------------------

// Splits a comma/semicolon-separated model list, trimming and deduplicating
// while preserving order.
std::vector<std::string> ParseModelList(const std::string& text);

// Keeps the leading system message plus the most recent tail that fits both
// limits. Applied to stored chat history so sessions cannot grow unbounded.
void TrimChatHistory(std::vector<ValidationJson>& messages, size_t max_messages, size_t max_approx_chars);

// Sums numeric leaves of two usage objects (recursively for nested objects).
ValidationJson AddUsageTotals(const ValidationJson& totals, const ValidationJson& add);
std::string UsageSummary(const ValidationJson& usage);

// ---------------------------------------------------------------------------
// Incremental SSE parsing for streamed chat completions (pure).
// ---------------------------------------------------------------------------
class StreamParser
{
public:
    void Feed(const std::string& chunk);
    std::vector<ValidationJson> TakeEvents();
    bool done() const { return m_done; }

private:
    std::string m_buffer;
    std::vector<ValidationJson> m_events;
    bool m_done = false;
};

struct StreamToolCall
{
    std::string id;
    std::string name;
    std::string arguments; // concatenated JSON fragments
};

struct StreamAccumulator
{
    std::string content;
    std::string reasoning;
    std::string finish_reason;
    ValidationJson usage = ValidationJson::object();
    std::map<long, StreamToolCall> tool_calls; // by stream index
};

// Applies one parsed SSE event (OpenAI/OpenRouter delta shape) in place.
void ApplyStreamDelta(const ValidationJson& event, StreamAccumulator& acc);

} // namespace OpenRouter
} // namespace Slic3r

#endif // slic3r_OpenRouterValidation_hpp_
