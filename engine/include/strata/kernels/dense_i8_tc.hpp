// CUDA sm_75+ PTX INT8 Tensor Core dense GEMM: stubbed out on white (HIP gfx1101).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

inline constexpr bool dense_i8_tc_supported() noexcept { return false; }
inline constexpr bool dense_i8_tc_type_ok(int) noexcept { return false; }
inline constexpr bool dense_i8_tc_decode_enabled() noexcept { return false; }
inline constexpr bool dense_i8_tc_prefill_enabled() noexcept { return false; }
inline constexpr bool dense_i8_tc_mmvq(int, const void*, const void*, float*, int, int, int, void*) noexcept { return false; }
inline constexpr size_t dense_i8_tc_prefill_scratch_bytes(int64_t, int64_t) noexcept { return 0; }
inline constexpr bool dense_i8_tc_prefill(const uint16_t*, int, const void*, float*, int64_t, int64_t, int64_t,
                                          int64_t, float, void*, size_t, void*) noexcept { return false; }

}  // namespace strata::kernels
