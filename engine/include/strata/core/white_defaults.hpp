// include/strata/core/white_defaults.hpp - Single source of truth for white (RX 7800 XT, gfx1101, ROCm 7.14.1).
//
// Replaces upstream's multi-vendor default sprawl (arch_defaults.cpp, gfx11_extra.hpp, gfx12_extra.hpp,
// nv_defaults.cpp, rdna23_opt.hpp, halo_q4.hpp, defaults_026.hpp) with explicit, per-geometry tables:
//   - flash_next (Qwen3.8-Flash-Next): verified opt 0.1.77 + Phases F1-F5 winners baked in
//                                      (Q8_PACKED=0, Q8_INPLACE=0 [1 on ud], LFUSE=1, FETCH_BLOCKS=16, DQ_FAST=1, GDN_FUSE=1).
//   - q4_lite    (Qwen4-35B-A3B):      verified C1-C5 + Item 1 + F3 winners baked in
//                                      (q4_opt unlocked, Q8_INPLACE=1, WHITE_IQ=1, LFUSE=1, MOE_SH9=1, FUSE_HITS_PLAN=1, PLE_AUTO_RAM=1).
//
// Escape hatches (explicit env vars always win via setenv(..., overwrite=0)):
//   - STRATA_EXACT_REF=1       disables rounding-changing WMMA / chunked-GDN / lossy q4_opt paths for parity/KLD checks.
//   - STRATA_WHITE_DEFAULTS=0  disables all white default tables (raw baseline).
//   - Legacy aliases STRATA_GFX11_DEFAULTS=0 and STRATA_GFX11_WMMA_DEFAULTS=0 remain honored.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace strata::core {

inline bool white_defaults_disabled() noexcept {
    if (const char* v = std::getenv("STRATA_WHITE_DEFAULTS"); v != nullptr && v[0] == '0') return true;
    if (const char* v = std::getenv("STRATA_GFX11_DEFAULTS"); v != nullptr && v[0] == '0') return true;
    return false;
}

inline bool white_exact_ref() noexcept {
    if (white_defaults_disabled()) return true;
    if (const char* v = std::getenv("STRATA_EXACT_REF"); v != nullptr && v[0] != '\0' && v[0] != '0') return true;
    if (const char* v = std::getenv("STRATA_GFX11_WMMA_DEFAULTS"); v != nullptr && v[0] == '0') return true;
    return false;
}

inline constexpr const char* white_geometry_name() noexcept {
#if defined(STRATA_Q4_OPT)
    return "q4_lite";
#else
    return "flash_next";
#endif
}

/// Bitwise-exact prompt & decode defaults for white (gfx1101, Linux, ROCm 7.14.1, 64 GB RAM no-swap).
inline std::vector<std::pair<std::string, std::string>> white_exact_env() {
    if (white_defaults_disabled()) return {};
    std::vector<std::pair<std::string, std::string>> t = {
        // Hard machine safety (no-swap 62.7 GiB ceiling: never auto-claim 40% RAM for conversation cache)
        {"STRATA_NO_AUTO_CONVERSATION_CACHE", "1"},

        // Shared RDNA3 gfx1101 bitwise-exact prompt switches
        {"STRATA_GDN_HEAD", "1"},
        {"STRATA_GDN_PP", "2"},
        {"STRATA_GDN_CONVL2", "1"},
        {"STRATA_GDN_NOY", "1"},
        {"STRATA_CVEC_FUSE", "1"},
        {"STRATA_PF_PAD", "1"},
        {"STRATA_DQ_FAST", "1"},
        {"STRATA_TOPK_REG_MIN_BLOCKS", "4096"},

        // Shared Zen 3 (Ryzen 7 5700X, AVX2) 0-ULP bit-exact CPU expert defaults (#9956, #9959):
        // low-spill Q4_K / Q6_K / Q5_1 multi-token dots (+0.3-1.0% on qwen4-ap-q4kxl & flash-ud-iq4xs; no-op on IQ/TQ).
        {"STRATA_KQ256", "1"},
        {"STRATA_KQ256_ZEN3", "1"},

        // Shared RDNA3 gfx1101 bitwise-exact decode switches
        {"STRATA_Q6_PACKED", "0"},
        {"STRATA_ATTN_LANECELL", "1"},
        {"STRATA_ATTN_MERGE_V2", "1"},
        {"STRATA_EXPERT_V2", "1"},
        {"STRATA_EXPERT_V2K", "1"},
        {"STRATA_EXPDEC", "1"},
        {"STRATA_TSUM", "1"},
        {"STRATA_GDN_SPLIT", "1"},
        {"STRATA_QFUSE", "1"},
        {"STRATA_PLE_BATCH", "1"},
        {"STRATA_HEAD_MIX_MULTI", "1"},
        {"STRATA_SMALL_UNR", "3"},
        {"STRATA_GR_Q32_G", "2"},
        {"STRATA_GR_Q8_PFS", "1"},
        {"STRATA_LOOKAHEAD", "0"},
        {"STRATA_GFX11_CHUNK", "32"},
    };

#if defined(STRATA_Q4_OPT)
    // Qwen4-35B-A3B (q4_lite) verified C1-C5 + Item 1 + F3 gfx1101 winners on white:
    // - Q8_INPLACE=1 (0 MiB extra VRAM) replaces Q8_PACKED=1; keep SIDE_MIXER=0, SH_STREAM=0.
    // - WHITE_IQ=1 (gfx1101 Wave32 IQ GU/DOWN kernels), LFUSE=1 + MOE_SH9=1 (40/40 9th-route Q8_0 shared
    //   expert fusion), MMVF_ROWS=0 (unlocks multi-aux router+shared-gate), FUSE_HITS_PLAN=1 (fused top-8 +
    //   device hits plan + posted doorbell). All 5 are 0-ULP bitwise exact (+16.5% Desktop qwen4-iq3xxs).
    // - PLE_AUTO_RAM=1 keeps Q8_0 PLE in RAM (+11-38% prefill); EXPDEC_DOWN=1 covers IQ3/IQ2_S down;
    //   FUSE_DENSE_MMVQ=1 pairs QSA k+v; ATTN_V3=1 & SELECT_LONG=1 accelerate Wave32 INT8 QSA & 1M ctx.
    t.push_back({"STRATA_Q8_PACKED", "0"});
    t.push_back({"STRATA_Q8_INPLACE", "1"});
    t.push_back({"STRATA_MMVF_ROWS", "0"});
    t.push_back({"STRATA_WHITE_IQ", "1"});
    t.push_back({"STRATA_LFUSE", "1"});
    t.push_back({"STRATA_MOE_SH9", "1"});
    t.push_back({"STRATA_FUSE_HITS_PLAN", "1"});
    t.push_back({"STRATA_SIDE_MIXER", "0"});
    t.push_back({"STRATA_SH_STREAM", "0"});
    t.push_back({"STRATA_PLE_AUTO_RAM", "1"});
    t.push_back({"STRATA_EXPDEC_DOWN", "1"});
    t.push_back({"STRATA_FUSE_DENSE_MMVQ", "1"});
    t.push_back({"STRATA_QSA_ROWS", "1"});
    t.push_back({"STRATA_VERIFY_QDEDUP", "1"});
    t.push_back({"STRATA_GR_RDNA_Q8", "1"});
    t.push_back({"STRATA_GR_FUSED", "1"});
    t.push_back({"STRATA_RDNA_IQ4NL", "1"});
    t.push_back({"STRATA_SPEC_COST", "1"});
    t.push_back({"STRATA_ATTN_V3", "1"});
    t.push_back({"STRATA_SELECT_LONG", "1"});
    t.push_back({"STRATA_VERIFY_DEVICE_HITS", "1"});
    t.push_back({"STRATA_FUSE_WAIT", "1"});
    t.push_back({"STRATA_FUSE_HITS", "1"});
    t.push_back({"STRATA_ONE_TOKEN_COMMIT", "1"});
    t.push_back({"STRATA_DEQUANT_SIDE", "1"});
#else
    // Qwen3.8-Flash-Next (flash_next) verified gfx1101 winners on white (opt 0.1.77 + Phases F1-F5):
    // - Q8_PACKED=0 + Q8_INPLACE=0 default (avoids the -17% Q8_INPLACE regression on Gyro-L's 84 Q8_0 matrices;
    //   profiles/flash-ud-iq4xs*.toml selectively sets STRATA_Q8_INPLACE=1 for its 2 large Q8_0 matrices).
    // - ATTN_V3, SELECT_LONG, FUSE_DENSE_MMVQ, FUSE_WAIT/HITS, ONE_TOKEN_COMMIT, DEQUANT_SIDE, partial LFUSE, FETCH_BLOCKS=16.
    // - DF2_HEAD_Q4, DF2_GEMM_WMMA, and TQP_AVX2_FAST stay OFF (measured regressions on flash_next).
    // - UD-IQ4_XS overrides SHARE_MAX=10240 / SHARE_NT=64.
    t.push_back({"STRATA_MMVF_ROWS", "1"});
    t.push_back({"STRATA_Q8_PACKED", "0"});
    t.push_back({"STRATA_Q8_INPLACE", "0"});
    t.push_back({"STRATA_LFUSE", "1"});
    t.push_back({"STRATA_GR_RDNA_Q8", "1"});
    t.push_back({"STRATA_RDNA_IQ4NL", "1"});
    t.push_back({"STRATA_SIDE_MIXER", "2"});
    t.push_back({"STRATA_GR_FUSED", "1"});
    t.push_back({"STRATA_QSA_ROWS", "1"});
    t.push_back({"STRATA_VERIFY_QDEDUP", "1"});
    t.push_back({"STRATA_ATTN_V3", "1"});
    t.push_back({"STRATA_SELECT_LONG", "1"});
    t.push_back({"STRATA_FUSE_DENSE_MMVQ", "1"});
    t.push_back({"STRATA_FUSE_WAIT", "1"});
    t.push_back({"STRATA_FUSE_HITS", "1"});
    t.push_back({"STRATA_ONE_TOKEN_COMMIT", "1"});
    t.push_back({"STRATA_DEQUANT_SIDE", "1"});
    t.push_back({"STRATA_ADAPT_FETCH", "2"});
    t.push_back({"STRATA_ADAPT_FETCH_RESIDENT", "1"});
    t.push_back({"STRATA_ADAPT_ZERO_STALL", "0"});
    t.push_back({"STRATA_ADAPT_PROMPT_WARM", "0"});
    t.push_back({"STRATA_FETCH_BLOCKS", "16"});
    t.push_back({"STRATA_PLE_BONUS_EARLY", "1"});
    t.push_back({"STRATA_PREFILL_CPU_SHARE_MAX", "8192"});
    t.push_back({"STRATA_PREFILL_CPU_SHARE_NT", "32"});
#endif
    if (white_exact_ref()) {
        t.push_back({"STRATA_WMMA_GEMM", "0"});
        t.push_back({"STRATA_SELECT_F16", "0"});
        t.push_back({"STRATA_PF_DIRECT_Q", "0"});
    }
    return t;
}

/// KL-validated matrix-core / rounding-changing defaults for white (disabled by STRATA_EXACT_REF=1).
inline std::vector<std::pair<std::string, std::string>> white_wmma_env() {
    if (white_exact_ref()) return {};
    std::vector<std::pair<std::string, std::string>> t = {
        {"STRATA_HIP_WMMA", "1"},
        {"STRATA_PA_FAST", "1"},
        {"STRATA_SELECT_WMMA", "1"},
        {"STRATA_PF_GEMM", "1"},
        {"STRATA_HC_UPMIX", "1"},
        {"STRATA_PF_FUSED", "1"},
        {"STRATA_PF_F16", "2"},
        {"STRATA_PF_DM16", "1"},
        {"STRATA_PF_P1A", "1"},
        {"STRATA_PF_P1A_L2", "1"},
        {"STRATA_DFLASH_WMMA", "1"},
        {"STRATA_DF2_ATTN_V5_F16KV", "1"},
        {"STRATA_DF2_CTX_FUSE", "1"},
        {"STRATA_HIP_FAST_DEC", "1"},
        {"STRATA_GR_RDNA_Q8_MODE", "3"},
        {"STRATA_GDN_CHUNKED", "1"},
        {"STRATA_GDN_FUSE", "1"},
    };
#if defined(STRATA_Q4_OPT)
    // #8854 verified DFlash2 stack on q4_lite (2.142 -> 1.648 ms/rd, -23.1%, -9 MiB VRAM; replaces slower DF2_GEMM_WMMA):
    t.push_back({"STRATA_DF2_HEAD_Q4", "1"});
    t.push_back({"STRATA_DF2_HEAD_FUSED_TOPK", "1"});
    t.push_back({"STRATA_DF2_Q8_HIP_AUTO", "1"});
    t.push_back({"STRATA_DF2_Q4_REPACK", "1"});
#else
    // #8854 verified DFlash2 stack on flash_next (2.470 -> 2.296 ms/rd, -7.0%, -24 MiB VRAM -> +10 expert cache slots):
    t.push_back({"STRATA_DF2_Q4_FAST", "1"});
#endif
    return t;
}

/// Exact parallel-slot stack when batch_slots >= 2.
inline std::vector<std::pair<std::string, std::string>> white_parallel_env(int batch_slots) {
    if (batch_slots < 2 || white_defaults_disabled()) return {};
    return {
        {"STRATA_CKPT_POOL", "1"},
        {"STRATA_CKPT_POOL_READY", "4"},
        {"STRATA_SLOT_CKPT_MOVE", "1"},
        {"STRATA_SLOT_COPY_DIRECT", "1"},
        {"STRATA_SLOT_COPY_BATCHSYNC", "1"},
        {"STRATA_BATCH_GDN_GROUPS", "1"},
        {"STRATA_BATCH_ATTN_ROWS", "1"},
        {"STRATA_BATCH_SELF_COMMIT", "1"},
        {"STRATA_QSA_SLOTS", "1"},
    };
}

/// Apply white defaults into the process environment without clobbering any explicit user/profile override.
inline std::vector<std::string> apply_white_defaults(int batch_slots = 0) {
    std::vector<std::string> applied;
    auto apply_table = [&](const std::vector<std::pair<std::string, std::string>>& tbl) -> size_t {
        size_t n = 0;
        for (const auto& kv : tbl) {
            if (std::getenv(kv.first.c_str()) != nullptr) continue;
            setenv(kv.first.c_str(), kv.second.c_str(), 0);
            applied.push_back(kv.first);
            ++n;
        }
        return n;
    };
    const size_t n_exact = apply_table(white_exact_env());
    const size_t n_wmma = apply_table(white_wmma_env());
    const size_t n_par = apply_table(white_parallel_env(batch_slots));
    if (n_exact > 0 || n_wmma > 0 || n_par > 0) {
        std::fprintf(stderr,
                     "strata: white(gfx1101, %s): %zu exact + %zu wmma%s defaults active "
                     "(STRATA_EXACT_REF=1 for exact-only, STRATA_WHITE_DEFAULTS=0 for raw; explicit env overrides win)\n",
                     white_geometry_name(), n_exact, n_wmma,
                     n_par > 0 ? " + parallel" : "");
    }
    return applied;
}

}  // namespace strata::core
