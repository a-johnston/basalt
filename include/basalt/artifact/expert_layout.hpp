#pragma once

#include <charconv>
#include <cstdint>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace basalt::artifact {

inline constexpr int kLayerExpertLayoutVersion = 7;

struct ExpertLayoutRow {
    int gu_type = 0, d_type = 0, up_type = -1;   ///< -1: up uses the gate's type
    uint64_t offset = 0, blob_bytes = 0;
};

/// One row per layer, with all its experts at a fixed stride. Offsets are relative to the experts section.
struct ExpertLayoutIndex {
    int version = 0;
    int64_t n_expert = 0;
    bool hadamard = false;
    std::vector<ExpertLayoutRow> rows;
};

/// Parse a complete index. The header may override the default expert count (e.g. a pruned pack). Callers validate
/// the section size, supported types and any model-specific layout constraints after parsing.
inline bool parse_expert_layout(const std::string& text, int64_t n_layers, int64_t n_expert,
                                ExpertLayoutIndex& out, std::string& err) {
    auto fail = [&](const std::string& why) {
        err = "experts.layout: " + why;
        return false;
    };
    if (n_layers <= 0 || n_expert <= 0) return fail("invalid layer or expert count");
    if (text.empty()) return fail("empty index");
    if ((uint64_t) n_layers > text.size()) return fail("missing expert rows");
    ExpertLayoutIndex index;
    index.n_expert = n_expert;
    index.rows.resize((size_t) n_layers);
    bool have_version = false, have_count = false;
    auto number = [](std::string_view s, auto& value, std::string_view delimiters) {
        const char* end = s.data() + s.size();
        const auto [ptr, ec] = std::from_chars(s.data(), end, value);
        return ec == std::errc{} && (ptr == end || delimiters.find(*ptr) != std::string_view::npos);
    };
    std::istringstream in(text);
    std::string line;
    size_t n = 0;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        if (line.front() == '#') {
            constexpr std::string_view version_key = "# experts v", count_key = "(n_expert ";
            const std::string_view comment(line);
            if (comment.starts_with(version_key)) {
                if (have_version || n || !number(comment.substr(version_key.size()), index.version, ": \t") || index.version < 0)
                    return fail("bad version header '" + line + "'");
                have_version = true;
                if (index.version > kLayerExpertLayoutVersion)
                    return fail("v" + std::to_string(index.version) + " is newer than this reader (v" +
                                std::to_string(kLayerExpertLayoutVersion) + ")");
            }
            if (const size_t at = comment.find(count_key); at != std::string_view::npos) {
                if (have_count || n || !number(comment.substr(at + count_key.size()), index.n_expert, ",) \t") || index.n_expert <= 0)
                    return fail("bad expert count in '" + line + "'");
                have_count = true;
                index.hadamard = comment.find(", hadamard", at) < comment.find(')', at);
            }
            continue;
        }
        std::istringstream fields(line);
        int64_t layer = -1;
        ExpertLayoutRow row;
        std::string offset, bytes;
        if (!(fields >> layer) || layer < 0 || layer >= n_layers ||
            !(fields >> row.gu_type >> row.d_type >> offset >> bytes) || !number(offset, row.offset, "") ||
            !number(bytes, row.blob_bytes, "") || row.blob_bytes == 0 ||
            (index.version == kLayerExpertLayoutVersion && !(fields >> row.up_type)))
            return fail("bad row '" + line + "'");

        if (index.rows[(size_t) layer].blob_bytes) return fail("duplicate row '" + line + "'");
        if (row.blob_bytes > (UINT64_MAX - row.offset) / (uint64_t) index.n_expert)
            return fail("byte range overflows in '" + line + "'");
        index.rows[(size_t) layer] = row;
        ++n;
    }
    if (n == 0 || n != index.rows.size()) return fail("missing expert rows");
    out = std::move(index);
    return true;
}

}  // namespace basalt::artifact
