// include/strata/core/sm75_series.hpp - NVIDIA Turing (sm_75) guard removed on white (HIP gfx1101).
#pragma once

namespace strata {

inline constexpr bool sm75_series_from(const char*) noexcept { return false; }
inline constexpr bool sm75_series() noexcept { return false; }
inline constexpr bool is_sm75(int, int) noexcept { return false; }
inline constexpr bool sm75_default(int, int) noexcept { return false; }
inline constexpr bool sm75_switch(const char*, int, int) noexcept { return false; }

}  // namespace strata
