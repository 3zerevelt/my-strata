// include/strata/core/gfx11_extra.hpp - Thin adapter delegating to white_defaults.hpp on white (gfx1101).
#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "strata/core/defaults_026.hpp"
#include "strata/core/white_defaults.hpp"

namespace strata::core {

inline bool gfx11_defaults_disabled(bool /*defaults026*/ = false) noexcept {
    return white_defaults_disabled();
}

inline bool gfx11_wmma_defaults_disabled(bool /*defaults026*/ = false) noexcept {
    return white_exact_ref();
}

inline std::vector<std::pair<std::string, std::string>> gfx11_discrete_exact_env(
    const char* /*gcn_arch*/, bool /*defaults026*/ = false, bool /*windows*/ = false) {
    return white_exact_env();
}

inline std::vector<std::pair<std::string, std::string>> gfx11_discrete_wmma_env(
    const char* /*gcn_arch*/, bool /*defaults026*/ = false) {
    return white_wmma_env();
}

inline std::vector<std::pair<std::string, std::string>> gfx11_discrete_parallel_env(
    const char* /*gcn_arch*/, int batch_slots, bool /*defaults026*/ = false) {
    return white_parallel_env(batch_slots);
}

inline bool gfx11_prefill_share_default(const char* /*gcn_arch*/, bool /*defaults026*/ = false) noexcept {
    return !white_exact_ref();
}

/// Bare `--prefill auto` prompt-chunk ceiling on white (default 32768; "16" -> 16384; "0" -> 0).
inline int64_t gfx11_chunk_ceiling(const char* env, bool /*defaults026*/ = false) noexcept {
    if (env == nullptr || env[0] == '\0') return 32768;
    if (std::strcmp(env, "16") == 0) return 16384;
    if (env[0] == '0') return 0;
    return 32768;
}

}  // namespace strata::core
