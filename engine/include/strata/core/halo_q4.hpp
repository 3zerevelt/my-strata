// include/strata/core/halo_q4.hpp - Strix Halo (gfx1151) guard removed on white (gfx1101).
#pragma once

namespace strata::core {

inline constexpr bool halo_q4_env(const char*) noexcept { return false; }
inline constexpr bool halo_q4_requested() noexcept { return false; }
inline constexpr bool halo_q4_card(int) noexcept { return false; }
inline constexpr bool halo_q4_active() noexcept { return false; }
inline constexpr bool halo_q4_exact() noexcept { return false; }
inline constexpr bool halo_q4_fast() noexcept { return false; }
inline constexpr bool halo_q4_env_part(const char*) noexcept { return false; }

}  // namespace strata::core
