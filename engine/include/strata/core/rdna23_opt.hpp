// include/strata/core/rdna23_opt.hpp - RX 7900 XT / RX 6700 XT card-name guard removed on white (gfx1101).
#pragma once

#include <atomic>
#include <cstdint>

namespace strata::core {

enum class Rdna23Card : uint8_t { None = 0, Rx7900Xt = 1, Rx6700Xt = 2 };

struct Rdna23Props {
    const char* name = nullptr;
    const char* gcn_arch = nullptr;
    int cu_count = 0;
    uint16_t pci_device_id = 0;
};

inline constexpr bool rdna23_enabled() noexcept { return false; }
inline constexpr bool rdna23_exact() noexcept { return false; }
inline std::atomic<bool>& rdna23_cpu_gate() noexcept {
    static std::atomic<bool> v{false};
    return v;
}
inline constexpr bool rdna23_cpu_active() noexcept { return false; }
inline constexpr bool rdna23_generic_name(const char*) noexcept { return false; }
inline constexpr Rdna23Card rdna23_match_props(const Rdna23Props&) noexcept { return Rdna23Card::None; }
inline constexpr const char* rdna23_card_name(Rdna23Card) noexcept { return "none"; }
inline constexpr uint16_t rdna23_read_pci_id(int) noexcept { return 0; }
inline constexpr Rdna23Card rdna23_device_card(int) noexcept { return Rdna23Card::None; }
inline constexpr int rdna23_current_device() noexcept { return 0; }
inline constexpr Rdna23Card rdna23_active_card() noexcept { return Rdna23Card::None; }
inline constexpr bool rdna23_active_for(int) noexcept { return false; }
inline constexpr bool rdna23_active() noexcept { return false; }
inline constexpr bool rdna23_rx7900xt() noexcept { return false; }
inline constexpr bool rdna23_rx6700xt() noexcept { return false; }
inline constexpr void rdna23_warn_non_amd(int) noexcept {}

}  // namespace strata::core
