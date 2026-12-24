// engine/src/kernels/cuda/white_iq_q4.cuh
// Specialized gfx1101 (RDNA3 Wave32) decode MoE kernels for Qwen4-35B-A3B IQ packs (n_embd=2048, n_ff=512).
//
// Targets the exact bottlenecks found in ISA disassembly of native_gu_fused_kernel / native_down_lds_kernel:
//   1. address_space(1) + readfirstlane uniform SGPR base pointers -> 0 flat_load, eliminates 64-bit VGPR address pairs.
//   2. Compile-time 2048x512 geometry (xb=64, hb=16) -> 0 v_div in inner loops, 0 runtime k loop in down.
//   3. Staged LDS IQ codebooks (measured -2 to -6% faster than L0 vector-cache random gather on gfx1101).
//   4. Intra-row dual-fetch GU locked <= 144 VGPRs (amdgpu_waves_per_eu(10, 16) -> 5 blocks/WGP = 150 >= 128 at T1,
//      zero tail wave, 0 spills, bitwise exact to em=8) + software-pipelined DOWN with cn==1..4 register fast paths
//      (68-81 VGPRs <= 96 = 100% occupancy, 0 spills, adaptive DRB 128@T1 / 64@T2..8).
//   5. 9th-route Q8_0 shared expert fusion (SH9=true, blockIdx.y == 0 with early return for disjoint live ranges):
//      folds 40/40 Q8_0 shared experts into the routed IQ GU & DOWN launches (0-ULP bitwise exact to shared_expert_multi).
#pragma once

#if defined(STRATA_Q4_OPT) && defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)

namespace {

template<typename T>
using white_gptr = const T __attribute__((address_space(1)))*;

typedef uint16_t __attribute__((aligned(1))) white_u16_u1;
typedef uint32_t __attribute__((aligned(1))) white_u32_u1;
typedef uint64_t __attribute__((aligned(1))) white_u64_u1;

__device__ __forceinline__ white_gptr<uint8_t> white_uniform_gptr(unsigned long long addr) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t lo = (uint32_t) __builtin_amdgcn_readfirstlane((int) (uint32_t) addr);
    const uint32_t hi = (uint32_t) __builtin_amdgcn_readfirstlane((int) (uint32_t) (addr >> 32));
    const uintptr_t p = (uintptr_t) lo | ((uintptr_t) hi << 32);
    return reinterpret_cast<white_gptr<uint8_t>>(p);
#else
    return reinterpret_cast<white_gptr<uint8_t>>((uintptr_t) addr);
#endif
}

__device__ __forceinline__ uint16_t white_ld_u16(white_gptr<uint8_t> p) {
    return *reinterpret_cast<white_gptr<white_u16_u1>>(p);
}
__device__ __forceinline__ uint32_t white_ld_u32(white_gptr<uint8_t> p) {
    return *reinterpret_cast<white_gptr<white_u32_u1>>(p);
}
__device__ __forceinline__ uint64_t white_ld_u64(white_gptr<uint8_t> p) {
    return *reinterpret_cast<white_gptr<white_u64_u1>>(p);
}

template<int TY>
constexpr uint32_t white_iq_blk_bytes() {
    if constexpr (TY == 16) return 66u;
    else if constexpr (TY == 17) return 74u;
    else if constexpr (TY == 22) return 82u;
    else if constexpr (TY == 18) return 98u;
    else if constexpr (TY == 21) return 110u;
    else if constexpr (TY == 29) return 56u;
    else return 0u;
}

template<int TY, int NT>
__device__ __forceinline__ void white_copy_grid(uint32_t* __restrict__ s, int tid) {
    if constexpr (TY == 16) {
        const uint2* src = (const uint2*) iq2xxs_grid;
        for (int i = tid; i < 256; i += NT) { const uint2 v = src[i]; s[i] = v.x; s[256 + i] = v.y; }
    } else if constexpr (TY == 17) {
        const uint2* src = (const uint2*) iq2xs_grid;
        for (int i = tid; i < 512; i += NT) { const uint2 v = src[i]; s[i] = v.x; s[512 + i] = v.y; }
    } else if constexpr (TY == 22) {
        const uint2* src = (const uint2*) iq2s_grid;
        for (int i = tid; i < 1024; i += NT) { const uint2 v = src[i]; s[i] = v.x; s[1024 + i] = v.y; }
    } else if constexpr (TY == 18) {
        for (int i = tid; i < 256; i += NT) s[i] = iq3xxs_grid[i];
    } else if constexpr (TY == 21) {
        for (int i = tid; i < 512; i += NT) s[i] = iq3s_grid[i];
    }
}

// Q8_0 helper for 9th-route shared expert (matches native_mmvq.cu::small_q8_dot 0-ULP bit-for-bit)
struct WhiteQ8Raw { int v0, v1; float dw; };

__device__ __forceinline__ WhiteQ8Raw white_q8_0_load(white_gptr<uint8_t> row_g, int kbx, int iqs) {
    const white_gptr<uint8_t> blk = row_g + (uint32_t) kbx * 34u;
    const uint64_t v64 = white_ld_u64(blk + 2u + (uint32_t) iqs * 4u);
    const float dw = __half2float(__ushort_as_half(white_ld_u16(blk)));
    return { (int) (uint32_t) v64, (int) (uint32_t) (v64 >> 32), dw };
}

template<int XB>
__device__ __forceinline__ float white_q8_0_apply(const WhiteQ8Raw& w, const int4* __restrict__ s_u,
                                                  const float* __restrict__ s_ds, int c, int kbx, int iqs) {
    const int4 a = s_u[(c * 2 + (iqs >> 2)) * XB + kbx];
    const int u0 = (iqs & 2) ? a.z : a.x;
    const int u1 = (iqs & 2) ? a.w : a.y;
    int sumi = ggml_cuda_dp4a(w.v0, u0, 0);
    sumi = ggml_cuda_dp4a(w.v1, u1, sumi);
    return (w.dw * s_ds[c * XB + kbx]) * (float) sumi;
}

template<int TY>
struct WhiteIq;

template<> struct WhiteIq<16> {   // IQ2_XXS
    using W = Split<16>::W;
    struct Raw { uint64_t q64; uint16_t d16; };
    __device__ __forceinline__ static Raw fetch(white_gptr<uint8_t> row_g, int kbx, int iqs) {
        const white_gptr<uint8_t> blk = row_g + (uint32_t) kbx * 66u;
        return { white_ld_u64(blk + 2u + (uint32_t) iqs * 4u), white_ld_u16(blk) };
    }
    __device__ __forceinline__ static W decode(const Raw& raw, int /*iqs*/, const uint32_t* __restrict__ s_grid) {
        const uint32_t q2 = (uint32_t) raw.q64;
        const uint32_t aux32 = (uint32_t) (raw.q64 >> 32);
        W r;
#pragma unroll
        for (int k0 = 0; k0 < 8; k0 += 2) {
            const uint32_t idx = (q2 >> (4 * k0)) & 0xFFu;
            const uint32_t v = (aux32 >> (7 * k0 / 2)) & 0x7Fu;
            const uint32_t s = v | ((__popc(v) & 1u) << 7);
            r.g[k0 + 0] = iq_sign_negate4(s_grid[idx], s);
            r.g[k0 + 1] = iq_sign_negate4(s_grid[256 + idx], s >> 4);
        }
        r.ls = (int) (aux32 >> 27) | 1;
        r.dw = __half2float(__ushort_as_half(raw.d16));
        return r;
    }
    __device__ __forceinline__ static float apply_u(const W& r, const int (&u)[8], float d8) {
        return Split<16>::apply_u(r, u, d8);
    }
};

template<> struct WhiteIq<17> {   // IQ2_XS
    using W = Split<17>::W;
    struct Raw { uint64_t q64; uint32_t sc; uint16_t d16; };
    __device__ __forceinline__ static Raw fetch(white_gptr<uint8_t> row_g, int kbx, int iqs) {
        const white_gptr<uint8_t> blk = row_g + (uint32_t) kbx * 74u;
        return {
            white_ld_u64(blk + 2u + (uint32_t) iqs * 4u),
            (uint32_t) blk[66u + (uint32_t) (iqs >> 1)],
            white_ld_u16(blk)
        };
    }
    __device__ __forceinline__ static W decode(const Raw& raw, int /*iqs*/, const uint32_t* __restrict__ s_grid) {
        W r;
        r.ls0 = (int) (raw.sc & 0x0Fu);
        r.ls1 = (int) (raw.sc >> 4);
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t qv = (uint32_t) (raw.q64 >> (8 * l0)) & 0xFFFFu;
            const uint32_t idx = qv & 0x1FFu;
            const uint32_t v = (qv >> 9) & 0x7Fu;
            const uint32_t s = v | ((__popc(v) & 1u) << 7);
            r.g[l0 + 0] = iq_sign_negate4(s_grid[idx], s);
            r.g[l0 + 1] = iq_sign_negate4(s_grid[512 + idx], s >> 4);
        }
        r.dw = __half2float(__ushort_as_half(raw.d16));
        return r;
    }
    __device__ __forceinline__ static float apply_u(const W& r, const int (&u)[8], float d8) {
        return Split<17>::apply_u(r, u, d8);
    }
};

template<> struct WhiteIq<22> {   // IQ2_S
    using W = Split<22>::W;
    struct Raw { uint32_t qs32; uint32_t sg32; uint32_t qh; uint32_t sc; uint16_t d16; };
    __device__ __forceinline__ static Raw fetch(white_gptr<uint8_t> row_g, int kbx, int iqs) {
        const white_gptr<uint8_t> blk = row_g + (uint32_t) kbx * 82u;
        const uint32_t ib = (uint32_t) (iqs >> 1);
        return {
            white_ld_u32(blk + 2u + 4u * ib),
            white_ld_u32(blk + 34u + 4u * ib),
            (uint32_t) blk[66u + ib],
            (uint32_t) blk[74u + ib],
            white_ld_u16(blk)
        };
    }
    __device__ __forceinline__ static W decode(const Raw& raw, int /*iqs*/, const uint32_t* __restrict__ s_grid) {
        W r;
        r.ls0 = (int) (raw.sc & 0x0Fu);
        r.ls1 = (int) (raw.sc >> 4);
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t qb = (raw.qs32 >> (4 * l0)) & 0xFFu;
            const uint32_t idx = qb | ((raw.qh << (8 - l0)) & 0x300u);
            const uint32_t sb = (raw.sg32 >> (4 * l0)) & 0xFFu;
            r.g[l0 + 0] = iq_sign_negate4(s_grid[idx], sb);
            r.g[l0 + 1] = iq_sign_negate4(s_grid[1024 + idx], sb >> 4);
        }
        r.dw = __half2float(__ushort_as_half(raw.d16));
        return r;
    }
    __device__ __forceinline__ static float apply_u(const W& r, const int (&u)[8], float d8) {
        return Split<22>::apply_u(r, u, d8);
    }
};

template<> struct WhiteIq<18> {   // IQ3_XXS
    using W = Split<18>::W;
    struct Raw { uint64_t q64; uint32_t aux32; uint16_t d16; };
    __device__ __forceinline__ static Raw fetch(white_gptr<uint8_t> row_g, int kbx, int iqs) {
        const white_gptr<uint8_t> blk = row_g + (uint32_t) kbx * 98u;
        return {
            white_ld_u64(blk + 2u + (uint32_t) iqs * 4u),
            white_ld_u32(blk + 66u + 4u * (uint32_t) (iqs >> 1)),
            white_ld_u16(blk)
        };
    }
    __device__ __forceinline__ static W decode(const Raw& raw, int /*iqs*/, const uint32_t* __restrict__ s_grid) {
        W r;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t i0 = (uint32_t) (raw.q64 >> (8 * l0)) & 0xFFu;
            const uint32_t i1 = (uint32_t) (raw.q64 >> (8 * (l0 + 1))) & 0xFFu;
            const uint32_t s8 = iq_ksigns8(raw.aux32 >> (7 * l0 / 2));
            r.g[l0 + 0] = iq_sign_negate4(s_grid[i0], s8);
            r.g[l0 + 1] = iq_sign_negate4(s_grid[i1], s8 >> 4);
        }
        r.ls = (int) (raw.aux32 >> 28);
        r.dw = __half2float(__ushort_as_half(raw.d16));
        return r;
    }
    __device__ __forceinline__ static float apply_u(const W& r, const int (&u)[8], float d8) {
        return Split<18>::apply_u(r, u, d8);
    }
};

template<> struct WhiteIq<21> {   // IQ3_S
    using W = Split<21>::W;
    struct Raw { uint64_t q64; uint32_t sg32; uint32_t qh; uint32_t sc; uint16_t d16; };
    __device__ __forceinline__ static Raw fetch(white_gptr<uint8_t> row_g, int kbx, int iqs) {
        const white_gptr<uint8_t> blk = row_g + (uint32_t) kbx * 110u;
        const uint32_t ib = (uint32_t) (iqs >> 1);
        return {
            white_ld_u64(blk + 2u + (uint32_t) iqs * 4u),
            white_ld_u32(blk + 74u + 4u * ib),
            (uint32_t) blk[66u + ib],
            (uint32_t) blk[106u + (ib >> 1)],
            white_ld_u16(blk)
        };
    }
    __device__ __forceinline__ static W decode(const Raw& raw, int iqs, const uint32_t* __restrict__ s_grid) {
        const uint32_t ib_odd = ((uint32_t) (iqs >> 1) & 1u) << 2;
        W r;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t b0 = (uint32_t) (raw.q64 >> (8 * l0)) & 0xFFu;
            const uint32_t b1 = (uint32_t) (raw.q64 >> (8 * (l0 + 1))) & 0xFFu;
            const uint32_t g0 = s_grid[b0 | ((raw.qh << (8 - l0)) & 0x100u)];
            const uint32_t g1 = s_grid[b1 | ((raw.qh << (7 - l0)) & 0x100u)];
            const uint32_t sb = (raw.sg32 >> (4 * l0)) & 0xFFu;
            r.g[l0 + 0] = iq_sign_negate4(g0, sb);
            r.g[l0 + 1] = iq_sign_negate4(g1, sb >> 4);
        }
        r.ls = 1 + 2 * (int) ((raw.sc >> ib_odd) & 0x0Fu);
        r.dw = __half2float(__ushort_as_half(raw.d16));
        return r;
    }
    __device__ __forceinline__ static float apply_u(const W& r, const int (&u)[8], float d8) {
        return Split<21>::apply_u(r, u, d8);
    }
};

template<> struct WhiteIq<29> {   // IQ1_M (step=1, iqs=0..7)
    using W = Split<29>::W;
    struct Raw { uint32_t qs32; uint32_t qh16; uint64_t sc64; };
    __device__ __forceinline__ static Raw fetch(white_gptr<uint8_t> row_g, int kbx, int iqs) {
        const white_gptr<uint8_t> blk = row_g + (uint32_t) kbx * 56u;
        return {
            white_ld_u32(blk + 4u * (uint32_t) iqs),
            (uint32_t) white_ld_u16(blk + 32u + 2u * (uint32_t) iqs),
            white_ld_u64(blk + 48u)
        };
    }
    __device__ __forceinline__ static W decode(const Raw& raw, int iqs, const uint32_t* __restrict__ /*unused*/) {
        const uint16_t sc0 = (uint16_t) (raw.sc64 >> 0);
        const uint16_t sc1 = (uint16_t) (raw.sc64 >> 16);
        const uint16_t sc2 = (uint16_t) (raw.sc64 >> 32);
        const uint16_t sc3 = (uint16_t) (raw.sc64 >> 48);
        W r;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t qhl = (raw.qh16 >> (2 * l0)) & 0x0Fu;
            const uint32_t qb = (raw.qs32 >> (4 * l0)) & 0xFFu;
            const uint32_t grid = iq1s_grid_gpu[qb | ((qhl & 0x07u) << 8)];
            r.g[l0 + 0] = (int) ((grid >> 0) & 0x0F0F0F0Fu);
            r.g[l0 + 1] = (int) ((grid >> 4) & 0x0F0F0F0Fu);
            r.delta[l0 / 2] = -1.0f + IQ1M_DELTA - (float) (qhl & 0x08u) * (2.0f * IQ1M_DELTA / 0x08);
        }
        iq1m_scale_t scale;
        scale.u16 = (uint16_t) ((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
        r.dw = __half2float(scale.f16);
        const uint16_t sc_sel = (uint16_t) (raw.sc64 >> (16 * (iqs >> 1)));
        const int tmp = (int) (sc_sel >> (6 * (iqs & 1)));
        r.sc0 = 2 * ((tmp >> 0) & 0x07) + 1;
        r.sc1 = 2 * ((tmp >> 3) & 0x07) + 1;
        return r;
    }
    __device__ __forceinline__ static float apply_u(const W& r, const int (&u)[8], float d8) {
        int sumi[2] = {0, 0};
        float sumf[2] = {0.0f, 0.0f};
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            sumi[l0 / 4] = ggml_cuda_dp4a(r.g[l0 + 0], u[l0 + 0], sumi[l0 / 4]);
            sumi[l0 / 4] = ggml_cuda_dp4a(r.g[l0 + 1], u[l0 + 1], sumi[l0 / 4]);
            int sumy = 0;
            sumy = ggml_cuda_dp4a(u[l0 + 0], 0x01010101, sumy);
            sumy = ggml_cuda_dp4a(u[l0 + 1], 0x01010101, sumy);
            sumf[l0 / 4] += r.delta[l0 / 2] * (float) sumy;
        }
        const float d = r.dw * d8;
        return d * ((sumi[0] + sumf[0]) * r.sc0 + (sumi[1] + sumf[1]) * r.sc1);
    }
};

// Load one q8_1 block (36 B) directly from global L1 into registers u[8] + d8
__device__ __forceinline__ void white_load_q8_1_reg(const block_q8_1* __restrict__ src, int (&u)[8], float& d8) {
    const int* w = reinterpret_cast<const int*>(src);
    const int v0 = w[0];
    const half2 h2 = *reinterpret_cast<const half2*>(&v0);
    d8 = __low2float(h2);
#pragma unroll
    for (int i = 0; i < 8; ++i) u[i] = w[1 + i];
}

// ============================================================================
// 1. White gfx1101 Wave32 Fused Gate/Up + SwiGLU + q8_1 (2048 -> 512)
//    - Optional SH9=true folds the Q8_0 shared expert at blockIdx.y == 0 (early return -> disjoint live ranges!)
//    - MIN_W=10 for TG!=29 locks <= 144 VGPRs (5 blocks/WGP = 150 >= 128 at T1, 0 spills); MIN_W=1 for TG==29.
// ============================================================================
template<int TG, bool SH9, int MIN_W>
__global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(MIN_W, 16)))
white_q4_gu_fused_kernel(
    const unsigned long long* __restrict__ grp_ptr,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups,
    const int32_t* __restrict__ ent_tok,
    const block_q8_1* __restrict__ xq,
    NativeExpertLayout L,
    block_q8_1* __restrict__ hq,
    const uint8_t* __restrict__ sh_gate,
    const uint8_t* __restrict__ sh_up,
    block_q8_1* __restrict__ sh_hq,
    int sh_ntok) {
    constexpr int XB = 64;
    constexpr int HB = 16;
    constexpr int kWarps = 8;
    constexpr int kRowsPerWarp = 8;
    constexpr int NT_MAX = 4;
    constexpr uint32_t kRowBytes = 8u * white_iq_blk_bytes<TG>();
    constexpr bool kHasGrid = (TG == 16 || TG == 17 || TG == 18 || TG == 21 || TG == 22);
    constexpr int kGridWords = kHasGrid ? EdGrid<TG>::words : 1;
    constexpr int kStep = (TG == 29) ? 1 : 2;

    STRATA_SHARED_ALIGN16(int4, s_u, NT_MAX * 2 * XB);       // 8,192 B
    __shared__ float s_ds[NT_MAX * XB];                      // 1,024 B
    __shared__ float res[NT_MAX][64];                        // 1,024 B
    STRATA_SHARED_ALIGN16_U32(s_grid, kGridWords);           // 4 B..8,192 B

    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int r0 = (int) blockIdx.x * 32;

    if constexpr (SH9) {
        if (blockIdx.y == 0) {
            // 9th-route Q8_0 shared expert (Wave 1, early return keeps Q8_0 and IQ live ranges 100% disjoint!)
            // Exact 4-warp FP32 tree of native_small_mmvq_kernel<Q80Block, 8, false> / native_mmvq_multi_kernel.
            constexpr uint32_t kRowBytes8 = 64u * 34u;
            const white_gptr<uint8_t> wg = white_uniform_gptr((unsigned long long) (uintptr_t) sh_gate);
            const white_gptr<uint8_t> wu = white_uniform_gptr((unsigned long long) (uintptr_t) sh_up);
            const int kbx_base = lane >> 2;   // 0..7
            const int iqs8 = 2 * (lane & 3);  // 0, 2, 4, 6
            for (int c0 = 0; c0 < sh_ntok; c0 += NT_MAX) {
                const int cn = min(NT_MAX, sh_ntok - c0);
                if (c0 > 0) iq_sync_lds();
                const int t128 = tid & 127;
                for (int c = tid >> 7; c < cn; c += 2) {
                    ed_stage_entry<XB, true>(s_u, s_ds, c, xq + (size_t) (c0 + c) * XB, t128);
                }
                iq_sync_lds();
                auto sh_chunk = [&](auto nc_tag) {
                    constexpr int NC = decltype(nc_tag)::value;
#pragma unroll 1
                    for (int p = 0; p < kRowsPerWarp; ++p) {
                        const int row_in_blk = p * kWarps + warp;
                        const uint32_t r_idx = (uint32_t) (r0 + (row_in_blk & 31));
                        const white_gptr<uint8_t> wr = ((row_in_blk < 32) ? wg : wu) + r_idx * kRowBytes8;
                        float s[NC];
#pragma unroll
                        for (int c = 0; c < NC; ++c) s[c] = 0.0f;
#pragma unroll 1
                        for (int w = 0; w < 4; ++w) {
                            const int kbx0 = 8 * w + kbx_base;
                            const int kbx1 = kbx0 + 32;
                            float t[NC];
                            const auto rw0 = white_q8_0_load(wr, kbx0, iqs8);
#pragma unroll
                            for (int c = 0; c < NC; ++c)
                                t[c] = __fadd_rn(0.0f, white_q8_0_apply<XB>(rw0, s_u, s_ds, c, kbx0, iqs8));
                            const auto rw1 = white_q8_0_load(wr, kbx1, iqs8);
#pragma unroll
                            for (int c = 0; c < NC; ++c) {
                                t[c] += white_q8_0_apply<XB>(rw1, s_u, s_ds, c, kbx1, iqs8);
                                s[c] = (w == 0) ? t[c] : __fadd_rn(s[c], t[c]);
                            }
                        }
#pragma unroll
                        for (int c = 0; c < NC; ++c) {
                            const float val = warp_sum(s[c]);
                            if (lane == 0) res[c][row_in_blk] = val;
                        }
                    }
                };
                switch (cn) {
                    case 1: sh_chunk(std::integral_constant<int, 1>{}); break;
                    case 2: sh_chunk(std::integral_constant<int, 2>{}); break;
                    case 3: sh_chunk(std::integral_constant<int, 3>{}); break;
                    default: sh_chunk(std::integral_constant<int, 4>{}); break;
                }
                iq_sync_lds();
                if (warp < cn) {
                    // Exact native_swiglu_quantize_q8_1_kernel arithmetic on HIP: 0-ULP bitwise identical.
                    const float gg = res[warp][lane];
                    const float uu = res[warp][32 + lane];
                    const float xi = __fmul_rn(__fdividef(gg, __fadd_rn(1.0f, __expf(-gg))), uu);
                    const float amax = warp_max(fabsf(xi));
                    const float sum = warp_sum(xi);
                    const float d = q8_1_finite(amax / 127.0f);
                    const int8_t q = q8_1_quant(xi, d, amax);
                    block_q8_1* y = sh_hq + (size_t) (c0 + warp) * HB + blockIdx.x;
                    y->qs[lane] = q;
                    if (lane == 0) y->ds = q8_1_ds(d, sum);
                }
            }
            return;
        }
    }

    const int g = SH9 ? ((int) blockIdx.y - 1) : (int) blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    if (e0 >= e1) return;

    if constexpr (kHasGrid) {
        white_copy_grid<TG, 256>(s_grid, tid);
        iq_sync_lds();
    }

    const white_gptr<uint8_t> blob_g = white_uniform_gptr(grp_ptr[g]);
    const uint32_t up_off = (uint32_t) L.up_off;
    const int kbx0 = lane >> 3;          // 0..3
    const int kbx1 = kbx0 + 4;           // 4..7
    const int iqs = (lane & 7) * kStep;  // 0,2,4,6,8,10,12,14 (or 0..7 for IQ1_M)
    const int n_ent = e1 - e0;

    auto row_ptr = [&](int p) -> white_gptr<uint8_t> {
        const int row_in_blk = p * kWarps + warp;
        const uint32_t r_idx = (uint32_t) (r0 + (row_in_blk & 31));
        return blob_g + ((row_in_blk >= 32) ? up_off : 0u) + r_idx * kRowBytes;
    };

    // Fast path: cn == 1 (100% of groups at T1, ~50% at T6) — activation stays in 18 VGPRs, 0 LDS staging!
    if (n_ent == 1) {
        const block_q8_1* x_tok = xq + (size_t) ent_tok[e0] * XB;
        int u0[8], u1[8];
        float d8_0, d8_1;
        white_load_q8_1_reg(x_tok + lane, u0, d8_0);
        white_load_q8_1_reg(x_tok + lane + 32, u1, d8_1);

#pragma unroll 1
        for (int p = 0; p < kRowsPerWarp; ++p) {
            const white_gptr<uint8_t> rg = row_ptr(p);
            if constexpr (TG == 29) {
                const auto w0 = WhiteIq<TG>::decode(WhiteIq<TG>::fetch(rg, kbx0, iqs), iqs, s_grid);
                float sum = 0.0f + WhiteIq<TG>::apply_u(w0, u0, d8_0);
                const auto w1 = WhiteIq<TG>::decode(WhiteIq<TG>::fetch(rg, kbx1, iqs), iqs, s_grid);
                sum += WhiteIq<TG>::apply_u(w1, u1, d8_1);
                const float val = warp_sum(sum);
                if (lane == 0) res[0][p * kWarps + warp] = val;
            } else {
                const auto raw0 = WhiteIq<TG>::fetch(rg, kbx0, iqs);
                const auto raw1 = WhiteIq<TG>::fetch(rg, kbx1, iqs);
                const auto w0 = WhiteIq<TG>::decode(raw0, iqs, s_grid);
                float sum = 0.0f + WhiteIq<TG>::apply_u(w0, u0, d8_0);
                const auto w1 = WhiteIq<TG>::decode(raw1, iqs, s_grid);
                sum += WhiteIq<TG>::apply_u(w1, u1, d8_1);
                const float val = warp_sum(sum);
                if (lane == 0) res[0][p * kWarps + warp] = val;
            }
        }
        iq_sync_lds();
        if (warp == 0) {
            const float gg = res[0][lane];
            const float uu = res[0][32 + lane];
            const float xi = rdna23_swiglu_prod(gg, uu);
            const float amax = warp_max(fabsf(xi));
            const float sum = warp_sum(xi);
            const float d = q8_1_finite(amax / 127.0f);
            const int8_t q = q8_1_quant(xi, d, amax);
            block_q8_1* y = hq + (size_t) e0 * HB + blockIdx.x;
            y->qs[lane] = q;
            if (lane == 0) y->ds = q8_1_ds(d, sum);
        }
        return;
    }

    for (int c0 = e0; c0 < e1; c0 += NT_MAX) {
        const int cn = min(NT_MAX, e1 - c0);
        if (c0 > e0) iq_sync_lds();
        const int t128 = tid & 127;
        for (int c = tid >> 7; c < cn; c += 2) {
            ed_stage_entry<XB, true>(s_u, s_ds, c, xq + (size_t) ent_tok[c0 + c] * XB, t128);
        }
        iq_sync_lds();

        auto run_chunk = [&](auto nc_tag) {
            constexpr int NC = decltype(nc_tag)::value;
#pragma unroll 1
            for (int p = 0; p < kRowsPerWarp; ++p) {
                const white_gptr<uint8_t> rg = row_ptr(p);
                float s[NC];
                if constexpr (TG == 29) {
                    const auto w0 = WhiteIq<TG>::decode(WhiteIq<TG>::fetch(rg, kbx0, iqs), iqs, s_grid);
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        int u[8];
                        ed_load_u<XB>(s_u, c, lane, u);
                        s[c] = 0.0f + WhiteIq<TG>::apply_u(w0, u, s_ds[c * XB + lane]);
                    }
                    const auto w1 = WhiteIq<TG>::decode(WhiteIq<TG>::fetch(rg, kbx1, iqs), iqs, s_grid);
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        int u[8];
                        ed_load_u<XB>(s_u, c, lane + 32, u);
                        s[c] += WhiteIq<TG>::apply_u(w1, u, s_ds[c * XB + lane + 32]);
                    }
                } else {
                    const auto raw0 = WhiteIq<TG>::fetch(rg, kbx0, iqs);
                    const auto raw1 = WhiteIq<TG>::fetch(rg, kbx1, iqs);
                    const auto w0 = WhiteIq<TG>::decode(raw0, iqs, s_grid);
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        int u[8];
                        ed_load_u<XB>(s_u, c, lane, u);
                        s[c] = 0.0f + WhiteIq<TG>::apply_u(w0, u, s_ds[c * XB + lane]);
                    }
                    const auto w1 = WhiteIq<TG>::decode(raw1, iqs, s_grid);
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        int u[8];
                        ed_load_u<XB>(s_u, c, lane + 32, u);
                        s[c] += WhiteIq<TG>::apply_u(w1, u, s_ds[c * XB + lane + 32]);
                    }
                }
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const float val = warp_sum(s[c]);
                    if (lane == 0) res[c][p * kWarps + warp] = val;
                }
            }
        };

        switch (cn) {
            case 1: run_chunk(std::integral_constant<int, 1>{}); break;
            case 2: run_chunk(std::integral_constant<int, 2>{}); break;
            case 3: run_chunk(std::integral_constant<int, 3>{}); break;
            default: run_chunk(std::integral_constant<int, 4>{}); break;
        }

        iq_sync_lds();
        if (warp < cn) {
            const float gg = res[warp][lane];
            const float uu = res[warp][32 + lane];
            const float xi = rdna23_swiglu_prod(gg, uu);
            const float amax = warp_max(fabsf(xi));
            const float sum = warp_sum(xi);
            const float d = q8_1_finite(amax / 127.0f);
            const int8_t q = q8_1_quant(xi, d, amax);
            block_q8_1* y = hq + (size_t) (c0 + warp) * HB + blockIdx.x;
            y->qs[lane] = q;
            if (lane == 0) y->ds = q8_1_ds(d, sum);
        }
    }
}

// ============================================================================
// 2. White gfx1101 Wave32 IQ Down (512 -> 2048)
//    - Optional SH9=true folds the Q8_0 shared down projection at blockIdx.y == 0 (single-pass for sh_ntok <= 8!)
//    - Routed: 16-lane sub-warp, software-pipelined fetch(p+1), cn==1..4 register fast paths (<= 81 VGPRs, 0 spills!)
// ============================================================================
template<int TD, int RB, bool SH9>
__global__ void __launch_bounds__(256) white_q4_down_kernel(
    const unsigned long long* __restrict__ grp_ptr,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups,
    const int32_t* __restrict__ ent_dst,
    const block_q8_1* __restrict__ hq,
    NativeExpertLayout L,
    float* __restrict__ out,
    const uint8_t* __restrict__ sh_down,
    const block_q8_1* __restrict__ sh_hq,
    float* __restrict__ sh_out,
    int sh_ntok) {
    constexpr int HB = 16;
    constexpr int MAX_NT = 8;
    constexpr int PASSES = RB / 16;
    constexpr uint32_t kRowBytes = 2u * white_iq_blk_bytes<TD>();

    STRATA_SHARED_ALIGN16(int4, s_u, MAX_NT * 2 * HB);       // 4,096 B
    __shared__ float s_ds[MAX_NT * HB];                      //   512 B
    __shared__ int32_t s_dst[MAX_NT];                        //    32 B
    STRATA_SHARED_ALIGN16_U32(s_grid, EdGrid<TD>::words);    // 1..8 KB

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if constexpr (SH9) {
        if (blockIdx.y == 0) {
            // 9th-route Q8_0 shared expert down (single weight pass for ALL sh_ntok <= 8!)
            // Exact 2-warp tree of native_small_mmvq_kernel<Q80Block, 8, true> / native_mmvq_multi_kernel.
            constexpr uint32_t kRowBytes8 = 16u * 34u;
            const white_gptr<uint8_t> wd = white_uniform_gptr((unsigned long long) (uintptr_t) sh_down);
            if (warp < sh_ntok) {
                ed_stage_entry<HB, true>(s_u, s_ds, warp, sh_hq + (size_t) warp * HB, lane);
            }
            iq_sync_lds();
            const int kbx0 = lane >> 2;       // 0..7
            const int kbx1 = kbx0 + 8;        // 8..15
            const int iqs8 = 2 * (lane & 3);  // 0, 2, 4, 6
            constexpr int kShPasses = RB / 8; // 8 (RB=64) or 16 (RB=128)
            const int r_base = (int) blockIdx.x * RB + warp;
#pragma unroll 1
            for (int p = 0; p < kShPasses; ++p) {
                const int r = r_base + p * 8;
                const white_gptr<uint8_t> wr = wd + (uint32_t) r * kRowBytes8;
                const auto rw0 = white_q8_0_load(wr, kbx0, iqs8);
                const auto rw1 = white_q8_0_load(wr, kbx1, iqs8);
                for (int c = 0; c < sh_ntok; ++c) {
                    const float p0 = __fadd_rn(0.0f, white_q8_0_apply<HB>(rw0, s_u, s_ds, c, kbx0, iqs8));
                    const float p1 = __fadd_rn(0.0f, white_q8_0_apply<HB>(rw1, s_u, s_ds, c, kbx1, iqs8));
                    const float val = warp_sum(__fadd_rn(p0, p1));
                    if (lane == 0) sh_out[(size_t) c * 2048u + (size_t) r] = val;
                }
            }
            return;
        }
    }

    const int g = SH9 ? ((int) blockIdx.y - 1) : (int) blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    if (e0 >= e1) return;

    const int sw = tid >> 4;
    const int t16 = tid & 15;
    white_copy_grid<TD, 256>(s_grid, tid);
    iq_sync_lds();

    const white_gptr<uint8_t> blob_g = white_uniform_gptr(grp_ptr[g] + (unsigned long long) L.down_off);
    const int kbx = t16 >> 3;          // 0 or 1
    const int iqs = (t16 & 7) << 1;    // 0,2,4,6,8,10,12,14
    const int row_base = (int) blockIdx.x * RB + sw;
    const int n_ent = e1 - e0;

    if (n_ent == 1) {
        int u0[8];
        float d8_0;
        white_load_q8_1_reg(hq + (size_t) e0 * HB + t16, u0, d8_0);
        const size_t dst0 = (size_t) ent_dst[e0] * 2048u;
        auto raw_cur = WhiteIq<TD>::fetch(blob_g + (uint32_t) row_base * kRowBytes, kbx, iqs);
#pragma unroll 1
        for (int p = 0; p < PASSES; ++p) {
            const int r = row_base + p * 16;
            typename WhiteIq<TD>::Raw raw_nxt;
            if (p + 1 < PASSES) {
                raw_nxt = WhiteIq<TD>::fetch(blob_g + (uint32_t) (r + 16) * kRowBytes, kbx, iqs);
            }
            const auto w = WhiteIq<TD>::decode(raw_cur, iqs, s_grid);
            const float v = subwarp_sum<16>(0.0f + WhiteIq<TD>::apply_u(w, u0, d8_0));
            if (t16 == 0) out[dst0 + (size_t) r] = v;
            if (p + 1 < PASSES) raw_cur = raw_nxt;
        }
        return;
    }

    if (n_ent == 2) {
        int u0[8], u1[8];
        float d8_0, d8_1;
        white_load_q8_1_reg(hq + (size_t) (e0 + 0) * HB + t16, u0, d8_0);
        white_load_q8_1_reg(hq + (size_t) (e0 + 1) * HB + t16, u1, d8_1);
        const size_t dst0 = (size_t) ent_dst[e0 + 0] * 2048u;
        const size_t dst1 = (size_t) ent_dst[e0 + 1] * 2048u;
        auto raw_cur = WhiteIq<TD>::fetch(blob_g + (uint32_t) row_base * kRowBytes, kbx, iqs);
#pragma unroll 1
        for (int p = 0; p < PASSES; ++p) {
            const int r = row_base + p * 16;
            typename WhiteIq<TD>::Raw raw_nxt;
            if (p + 1 < PASSES) {
                raw_nxt = WhiteIq<TD>::fetch(blob_g + (uint32_t) (r + 16) * kRowBytes, kbx, iqs);
            }
            const auto w = WhiteIq<TD>::decode(raw_cur, iqs, s_grid);
            const float v0 = subwarp_sum<16>(0.0f + WhiteIq<TD>::apply_u(w, u0, d8_0));
            const float v1 = subwarp_sum<16>(0.0f + WhiteIq<TD>::apply_u(w, u1, d8_1));
            if (t16 == 0) {
                out[dst0 + (size_t) r] = v0;
                out[dst1 + (size_t) r] = v1;
            }
            if (p + 1 < PASSES) raw_cur = raw_nxt;
        }
        return;
    }

    if (n_ent == 3) {
        int u0[8], u1[8], u2[8];
        float d8_0, d8_1, d8_2;
        white_load_q8_1_reg(hq + (size_t) (e0 + 0) * HB + t16, u0, d8_0);
        white_load_q8_1_reg(hq + (size_t) (e0 + 1) * HB + t16, u1, d8_1);
        white_load_q8_1_reg(hq + (size_t) (e0 + 2) * HB + t16, u2, d8_2);
        const size_t dst0 = (size_t) ent_dst[e0 + 0] * 2048u;
        const size_t dst1 = (size_t) ent_dst[e0 + 1] * 2048u;
        const size_t dst2 = (size_t) ent_dst[e0 + 2] * 2048u;
        auto raw_cur = WhiteIq<TD>::fetch(blob_g + (uint32_t) row_base * kRowBytes, kbx, iqs);
#pragma unroll 1
        for (int p = 0; p < PASSES; ++p) {
            const int r = row_base + p * 16;
            typename WhiteIq<TD>::Raw raw_nxt;
            if (p + 1 < PASSES) {
                raw_nxt = WhiteIq<TD>::fetch(blob_g + (uint32_t) (r + 16) * kRowBytes, kbx, iqs);
            }
            const auto w = WhiteIq<TD>::decode(raw_cur, iqs, s_grid);
            const float v0 = subwarp_sum<16>(0.0f + WhiteIq<TD>::apply_u(w, u0, d8_0));
            const float v1 = subwarp_sum<16>(0.0f + WhiteIq<TD>::apply_u(w, u1, d8_1));
            const float v2 = subwarp_sum<16>(0.0f + WhiteIq<TD>::apply_u(w, u2, d8_2));
            if (t16 == 0) {
                out[dst0 + (size_t) r] = v0;
                out[dst1 + (size_t) r] = v1;
                out[dst2 + (size_t) r] = v2;
            }
            if (p + 1 < PASSES) raw_cur = raw_nxt;
        }
        return;
    }

    if (n_ent == 4) {
        int u0[8], u1[8], u2[8], u3[8];
        float d8_0, d8_1, d8_2, d8_3;
        white_load_q8_1_reg(hq + (size_t) (e0 + 0) * HB + t16, u0, d8_0);
        white_load_q8_1_reg(hq + (size_t) (e0 + 1) * HB + t16, u1, d8_1);
        white_load_q8_1_reg(hq + (size_t) (e0 + 2) * HB + t16, u2, d8_2);
        white_load_q8_1_reg(hq + (size_t) (e0 + 3) * HB + t16, u3, d8_3);
        const size_t dst0 = (size_t) ent_dst[e0 + 0] * 2048u;
        const size_t dst1 = (size_t) ent_dst[e0 + 1] * 2048u;
        const size_t dst2 = (size_t) ent_dst[e0 + 2] * 2048u;
        const size_t dst3 = (size_t) ent_dst[e0 + 3] * 2048u;
        auto raw_cur = WhiteIq<TD>::fetch(blob_g + (uint32_t) row_base * kRowBytes, kbx, iqs);
#pragma unroll 1
        for (int p = 0; p < PASSES; ++p) {
            const int r = row_base + p * 16;
            typename WhiteIq<TD>::Raw raw_nxt;
            if (p + 1 < PASSES) {
                raw_nxt = WhiteIq<TD>::fetch(blob_g + (uint32_t) (r + 16) * kRowBytes, kbx, iqs);
            }
            const auto w = WhiteIq<TD>::decode(raw_cur, iqs, s_grid);
            const float v0 = subwarp_sum<16>(0.0f + WhiteIq<TD>::apply_u(w, u0, d8_0));
            const float v1 = subwarp_sum<16>(0.0f + WhiteIq<TD>::apply_u(w, u1, d8_1));
            const float v2 = subwarp_sum<16>(0.0f + WhiteIq<TD>::apply_u(w, u2, d8_2));
            const float v3 = subwarp_sum<16>(0.0f + WhiteIq<TD>::apply_u(w, u3, d8_3));
            if (t16 == 0) {
                out[dst0 + (size_t) r] = v0;
                out[dst1 + (size_t) r] = v1;
                out[dst2 + (size_t) r] = v2;
                out[dst3 + (size_t) r] = v3;
            }
            if (p + 1 < PASSES) raw_cur = raw_nxt;
        }
        return;
    }

    for (int c0 = e0; c0 < e1; c0 += MAX_NT) {
        const int cn = min(MAX_NT, e1 - c0);
        if (c0 > e0) iq_sync_lds();
        if (warp < cn) {
            ed_stage_entry<HB, true>(s_u, s_ds, warp, hq + (size_t) (c0 + warp) * HB, lane);
        }
        if (tid < cn) s_dst[tid] = ent_dst[c0 + tid];
        iq_sync_lds();

        auto raw_cur = WhiteIq<TD>::fetch(blob_g + (uint32_t) row_base * kRowBytes, kbx, iqs);
#pragma unroll 1
        for (int p = 0; p < PASSES; ++p) {
            const int r = row_base + p * 16;
            typename WhiteIq<TD>::Raw raw_nxt;
            if (p + 1 < PASSES) {
                raw_nxt = WhiteIq<TD>::fetch(blob_g + (uint32_t) (r + 16) * kRowBytes, kbx, iqs);
            }
            const auto w = WhiteIq<TD>::decode(raw_cur, iqs, s_grid);
            for (int c = 0; c < cn; ++c) {
                int u[8];
                ed_load_u<HB>(s_u, c, t16, u);
                const float v = subwarp_sum<16>(0.0f + WhiteIq<TD>::apply_u(w, u, s_ds[c * HB + t16]));
                if (t16 == 0) out[(size_t) s_dst[c] * 2048u + (size_t) r] = v;
            }
            if (p + 1 < PASSES) raw_cur = raw_nxt;
        }
    }
}

inline int white_iq_mode() {
    const char* v = std::getenv("STRATA_WHITE_IQ");
    return (v != nullptr && v[0] != '\0') ? std::atoi(v) : 0;
}
inline int white_iq_drb(int64_t cap_groups) {
    const char* v = std::getenv("STRATA_WHITE_IQ_DRB");
    if (v && v[0]) {
        const int d = std::atoi(v);
        if (d == 64 || d == 128) return d;
    }
    return (cap_groups <= 8) ? 128 : 64;
}

inline bool white_iq_gu_ok(const NativeExpertLayout& L) {
    // IQ1_M (29) is 1/40 layers and hits 166 VGPRs (> 144 WGP tail cliff at T1); standalone lets em=8 handle type 29.
    return L.n_embd == 2048 && L.n_ff == 512 && L.had_block == 0 && L.tail_off == 0 &&
           (L.gu_type == 16 || L.gu_type == 17 || L.gu_type == 18 || L.gu_type == 21 || L.gu_type == 22);
}
inline bool white_iq_down_ok(const NativeExpertLayout& L) {
    return L.n_embd == 2048 && L.n_ff == 512 && L.had_block == 0 && L.tail_off == 0 &&
           (L.d_type == 16 || L.d_type == 17 || L.d_type == 18 || L.d_type == 21 || L.d_type == 22);
}
inline bool white_iq_sh9_ok(int gu_type, int d_type) {
    const bool gu_ok = (gu_type == 16 || gu_type == 17 || gu_type == 18 || gu_type == 21 || gu_type == 22 || gu_type == 29);
    const bool dn_ok = (d_type == 16 || d_type == 17 || d_type == 18 || d_type == 21 || d_type == 22);
    return gu_ok && dn_ok;
}

inline bool white_iq_launch_gu(const NativeExpertLayout& L, int64_t cap_groups, cudaStream_t s,
                               const unsigned long long* grp_ptr, const int32_t* grp_start,
                               const int32_t* n_groups, const int32_t* ent_tok,
                               const block_q8_1* X, block_q8_1* hq) {
    if (white_iq_mode() <= 0 || !white_iq_gu_ok(L)) return false;
    const dim3 gl(16u, (unsigned) cap_groups);
    switch (L.gu_type) {
        case 16: white_q4_gu_fused_kernel<16, false, 10><<<gl, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, nullptr, nullptr, nullptr, 0); return true;
        case 17: white_q4_gu_fused_kernel<17, false, 10><<<gl, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, nullptr, nullptr, nullptr, 0); return true;
        case 18: white_q4_gu_fused_kernel<18, false, 10><<<gl, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, nullptr, nullptr, nullptr, 0); return true;
        case 21: white_q4_gu_fused_kernel<21, false, 10><<<gl, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, nullptr, nullptr, nullptr, 0); return true;
        case 22: white_q4_gu_fused_kernel<22, false, 10><<<gl, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, nullptr, nullptr, nullptr, 0); return true;
        default: return false;
    }
}

template<int RB>
inline bool white_iq_launch_down_rb(const NativeExpertLayout& L, int64_t cap_groups, cudaStream_t s,
                                    const unsigned long long* grp_ptr, const int32_t* grp_start,
                                    const int32_t* n_groups, const int32_t* ent_dst,
                                    const block_q8_1* hq, float* out) {
    const dim3 gl((unsigned) (2048 / RB), (unsigned) cap_groups);
    switch (L.d_type) {
        case 16: white_q4_down_kernel<16, RB, false><<<gl, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, nullptr, nullptr, nullptr, 0); return true;
        case 17: white_q4_down_kernel<17, RB, false><<<gl, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, nullptr, nullptr, nullptr, 0); return true;
        case 18: white_q4_down_kernel<18, RB, false><<<gl, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, nullptr, nullptr, nullptr, 0); return true;
        case 21: white_q4_down_kernel<21, RB, false><<<gl, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, nullptr, nullptr, nullptr, 0); return true;
        case 22: white_q4_down_kernel<22, RB, false><<<gl, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, nullptr, nullptr, nullptr, 0); return true;
        default: return false;
    }
}

inline bool white_iq_launch_down(const NativeExpertLayout& L, int64_t cap_groups, cudaStream_t s,
                                 const unsigned long long* grp_ptr, const int32_t* grp_start,
                                 const int32_t* n_groups, const int32_t* ent_dst,
                                 const block_q8_1* hq, float* out) {
    if (white_iq_mode() <= 0 || !white_iq_down_ok(L)) return false;
    if (white_iq_drb(cap_groups) == 128)
        return white_iq_launch_down_rb<128>(L, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, hq, out);
    return white_iq_launch_down_rb<64>(L, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, hq, out);
}

inline bool white_iq_launch_sh9(const NativeExpertLayout& L, int64_t cap_groups, cudaStream_t s,
                                const unsigned long long* grp_ptr, const int32_t* grp_start,
                                const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok,
                                const block_q8_1* X, block_q8_1* hq, float* out,
                                const uint8_t* sh_g, const uint8_t* sh_u, const uint8_t* sh_d,
                                block_q8_1* sh_hq, float* sh_out, int sh_ntok) {
    if (!white_iq_sh9_ok(L.gu_type, L.d_type)) return false;
    const dim3 gl_gu(16u, (unsigned) (cap_groups + 1));
    switch (L.gu_type) {
        case 16: white_q4_gu_fused_kernel<16, true, 10><<<gl_gu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, sh_g, sh_u, sh_hq, sh_ntok); break;
        case 17: white_q4_gu_fused_kernel<17, true, 10><<<gl_gu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, sh_g, sh_u, sh_hq, sh_ntok); break;
        case 18: white_q4_gu_fused_kernel<18, true, 10><<<gl_gu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, sh_g, sh_u, sh_hq, sh_ntok); break;
        case 21: white_q4_gu_fused_kernel<21, true, 10><<<gl_gu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, sh_g, sh_u, sh_hq, sh_ntok); break;
        case 22: white_q4_gu_fused_kernel<22, true, 10><<<gl_gu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, sh_g, sh_u, sh_hq, sh_ntok); break;
        case 29: white_q4_gu_fused_kernel<29, true, 1><<<gl_gu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, sh_g, sh_u, sh_hq, sh_ntok); break;
        default: return false;
    }
    if (white_iq_drb(cap_groups) == 128) {
        const dim3 gl_dn(16u, (unsigned) (cap_groups + 1));
        switch (L.d_type) {
            case 16: white_q4_down_kernel<16, 128, true><<<gl_dn, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, sh_d, sh_hq, sh_out, sh_ntok); break;
            case 17: white_q4_down_kernel<17, 128, true><<<gl_dn, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, sh_d, sh_hq, sh_out, sh_ntok); break;
            case 18: white_q4_down_kernel<18, 128, true><<<gl_dn, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, sh_d, sh_hq, sh_out, sh_ntok); break;
            case 21: white_q4_down_kernel<21, 128, true><<<gl_dn, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, sh_d, sh_hq, sh_out, sh_ntok); break;
            case 22: white_q4_down_kernel<22, 128, true><<<gl_dn, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, sh_d, sh_hq, sh_out, sh_ntok); break;
            default: return false;
        }
    } else {
        const dim3 gl_dn(32u, (unsigned) (cap_groups + 1));
        switch (L.d_type) {
            case 16: white_q4_down_kernel<16, 64, true><<<gl_dn, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, sh_d, sh_hq, sh_out, sh_ntok); break;
            case 17: white_q4_down_kernel<17, 64, true><<<gl_dn, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, sh_d, sh_hq, sh_out, sh_ntok); break;
            case 18: white_q4_down_kernel<18, 64, true><<<gl_dn, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, sh_d, sh_hq, sh_out, sh_ntok); break;
            case 21: white_q4_down_kernel<21, 64, true><<<gl_dn, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, sh_d, sh_hq, sh_out, sh_ntok); break;
            case 22: white_q4_down_kernel<22, 64, true><<<gl_dn, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, sh_d, sh_hq, sh_out, sh_ntok); break;
            default: return false;
        }
    }
    return true;
}

}  // namespace

#endif
