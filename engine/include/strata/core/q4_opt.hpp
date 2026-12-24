// include/strata/core/q4_opt.hpp - Qwen4-35B-A3B (q4_lite) decode / prefill optimizations on white (gfx1101).
//
// Unlocked for gfx1101 (removed upstream's RX 7900 XT / RX 6700 XT / Strix Halo card-name lockouts).
//   - STRATA_Q4_OPT is defined by cmake/strata_geometry.cmake for q4_lite only.
//   - STRATA_Q4_OPT=0 disables all q4_opt paths for A/B comparison.
//   - STRATA_EXACT_REF=1 disables lossy q4_opt paths (e.g. fused 256x8 router weights rounding) while keeping exact ones.
#pragma once

#include <cstdlib>

#include "strata/core/white_defaults.hpp"

namespace strata::core {

#if defined(STRATA_Q4_OPT)
inline bool q4_opt_enabled() {
    if (white_defaults_disabled()) return false;
    static const bool env_off = [] {
        const char* v = std::getenv("STRATA_Q4_OPT");
        return v != nullptr && v[0] == '0';
    }();
    return !env_off;
}
#else
constexpr bool q4_opt_enabled() noexcept { return false; }
#endif

inline bool q4_opt_lossy() { return q4_opt_enabled() && !white_exact_ref(); }

inline bool q4_router_fast(long long n_expert, long long k) {
    return q4_opt_lossy() && n_expert == 256 && k == 8;
}

}  // namespace strata::core
