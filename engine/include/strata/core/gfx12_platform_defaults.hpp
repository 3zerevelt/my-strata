// include/strata/core/gfx12_platform_defaults.hpp - RDNA4 (gfx12) platform defaults removed on white (gfx1101).
#pragma once

namespace strata::core {

inline constexpr bool gfx12_prompt_defaults_on(bool) noexcept { return false; }
inline constexpr bool kGfx12PromptDefaultsOn = false;

}  // namespace strata::core
