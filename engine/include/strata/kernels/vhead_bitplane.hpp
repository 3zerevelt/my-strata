// CUDA sm_80+ PTX bit-plane LM head: stubbed out on white (HIP gfx1101).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

struct BitplaneHeadHandle;

inline constexpr bool vhead_bitplane_supported() noexcept { return false; }
inline constexpr bool vhead_bitplane_enabled() noexcept { return false; }
inline BitplaneHeadHandle* vhead_bitplane_create(int, const void*, int, int) noexcept { return nullptr; }
inline void vhead_bitplane_destroy(BitplaneHeadHandle*) noexcept {}
inline constexpr size_t vhead_bitplane_bytes(const BitplaneHeadHandle*) noexcept { return 0; }
inline constexpr bool vhead_bitplane_argmax(BitplaneHeadHandle*, const void*, int, int32_t*, void*,
                                            uint32_t* = nullptr, int = 0) noexcept { return false; }

}  // namespace strata::kernels
