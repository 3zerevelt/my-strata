// include/strata/core/defaults_026.hpp - Legacy STRATA_DEFAULTS=026 removed on white (HIP gfx1101).
#pragma once

namespace strata {

inline constexpr bool is_026_token(const char*) noexcept { return false; }
inline constexpr bool qwen_defaults_026() noexcept { return false; }

inline constexpr double pcie_start_frac(bool nvfp4_pack, bool native_pack, bool gfx12_default, bool pf_old, bool v026 = false) noexcept {
    if (nvfp4_pack) return 0.25;
    if (!native_pack) return 0.2;
    return gfx12_default && !pf_old && !v026 ? 0.15 : 0.55;
}

}  // namespace strata
