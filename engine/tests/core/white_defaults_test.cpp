// tests/core/white_defaults_test.cpp - Verify white (gfx1101) baked defaults, q4_opt unlock, and override rules.
#include "strata/core/white_defaults.hpp"
#include "strata/core/q4_opt.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

static std::string find_kv(const std::vector<std::pair<std::string, std::string>>& tbl, const char* key) {
    for (const auto& kv : tbl) {
        if (kv.first == key) return kv.second;
    }
    return {};
}

int main() {
    unsetenv("STRATA_WHITE_DEFAULTS");
    unsetenv("STRATA_GFX11_DEFAULTS");
    unsetenv("STRATA_EXACT_REF");
    unsetenv("STRATA_GFX11_WMMA_DEFAULTS");
    unsetenv("STRATA_Q4_OPT");

    const auto ex = strata::core::white_exact_env();
    const auto wm = strata::core::white_wmma_env();

    if (find_kv(ex, "STRATA_NO_AUTO_CONVERSATION_CACHE") != "1") {
        std::fprintf(stderr, "FAIL: STRATA_NO_AUTO_CONVERSATION_CACHE not 1\n");
        return 1;
    }
    if (find_kv(ex, "STRATA_Q6_PACKED") != "0" || find_kv(ex, "STRATA_DQ_FAST") != "1" ||
        find_kv(ex, "STRATA_KQ256") != "1" || find_kv(ex, "STRATA_KQ256_ZEN3") != "1") {
        std::fprintf(stderr, "FAIL: shared exact defaults wrong\n");
        return 1;
    }
    if (find_kv(wm, "STRATA_HIP_WMMA") != "1" || find_kv(wm, "STRATA_GDN_FUSE") != "1" ||
        find_kv(wm, "STRATA_GDN_CHUNKED") != "1" || find_kv(wm, "STRATA_HIP_FAST_DEC") != "1" ||
        find_kv(wm, "STRATA_GR_RDNA_Q8_MODE") != "3" ||
        find_kv(wm, "STRATA_DF2_ATTN_V5_F16KV") != "1" || find_kv(wm, "STRATA_DF2_CTX_FUSE") != "1") {
        std::fprintf(stderr, "FAIL: shared WMMA defaults wrong\n");
        return 1;
    }

#if defined(STRATA_Q4_OPT)
    if (!strata::core::q4_opt_enabled() || !strata::core::q4_opt_lossy()) {
        std::fprintf(stderr, "FAIL: q4_opt not unlocked on white q4_lite\n");
        return 1;
    }
    if (!strata::core::q4_router_fast(256, 8)) {
        std::fprintf(stderr, "FAIL: q4_router_fast(256, 8) not enabled on q4_lite\n");
        return 1;
    }
    if (find_kv(ex, "STRATA_Q8_PACKED") != "0" || find_kv(ex, "STRATA_Q8_INPLACE") != "1" ||
        find_kv(ex, "STRATA_SIDE_MIXER") != "0" || find_kv(ex, "STRATA_SH_STREAM") != "0" ||
        find_kv(ex, "STRATA_PLE_AUTO_RAM") != "1" || find_kv(ex, "STRATA_EXPDEC_DOWN") != "1" ||
        find_kv(ex, "STRATA_MMVF_ROWS") != "0" || find_kv(ex, "STRATA_WHITE_IQ") != "1" ||
        find_kv(ex, "STRATA_LFUSE") != "1" || find_kv(ex, "STRATA_MOE_SH9") != "1" ||
        find_kv(ex, "STRATA_FUSE_HITS_PLAN") != "1" || find_kv(ex, "STRATA_FUSE_DENSE_MMVQ") != "1" ||
        find_kv(ex, "STRATA_ATTN_V3") != "1" || find_kv(ex, "STRATA_SELECT_LONG") != "1" ||
        find_kv(ex, "STRATA_VERIFY_DEVICE_HITS") != "1" || find_kv(ex, "STRATA_FUSE_WAIT") != "1" ||
        find_kv(ex, "STRATA_FUSE_HITS") != "1" || find_kv(ex, "STRATA_ONE_TOKEN_COMMIT") != "1" ||
        find_kv(ex, "STRATA_DEQUANT_SIDE") != "1" || !find_kv(ex, "STRATA_PLE_BONUS_EARLY").empty() ||
        find_kv(wm, "STRATA_DF2_HEAD_Q4") != "1" || find_kv(wm, "STRATA_DF2_HEAD_FUSED_TOPK") != "1" ||
        find_kv(wm, "STRATA_DF2_Q8_HIP_AUTO") != "1" || find_kv(wm, "STRATA_DF2_Q4_REPACK") != "1" ||
        !find_kv(wm, "STRATA_DF2_GEMM_WMMA").empty()) {
        std::fprintf(stderr, "FAIL: q4_lite defaults wrong\n");
        return 1;
    }
#else
    if (strata::core::q4_opt_enabled()) {
        std::fprintf(stderr, "FAIL: q4_opt unexpectedly enabled on flash_next\n");
        return 1;
    }
    if (find_kv(ex, "STRATA_GR_RDNA_Q8") != "1" || find_kv(ex, "STRATA_RDNA_IQ4NL") != "1" ||
        find_kv(ex, "STRATA_MMVF_ROWS") != "1" || find_kv(ex, "STRATA_Q8_PACKED") != "0" ||
        find_kv(ex, "STRATA_Q8_INPLACE") != "0" || find_kv(ex, "STRATA_LFUSE") != "1" ||
        find_kv(ex, "STRATA_ATTN_V3") != "1" ||
        find_kv(ex, "STRATA_SELECT_LONG") != "1" || find_kv(ex, "STRATA_FUSE_DENSE_MMVQ") != "1" ||
        find_kv(ex, "STRATA_FUSE_WAIT") != "1" || find_kv(ex, "STRATA_FUSE_HITS") != "1" ||
        find_kv(ex, "STRATA_ONE_TOKEN_COMMIT") != "1" || find_kv(ex, "STRATA_DEQUANT_SIDE") != "1" ||
        find_kv(ex, "STRATA_SIDE_MIXER") != "2" || find_kv(ex, "STRATA_ADAPT_FETCH_RESIDENT") != "1" ||
        find_kv(ex, "STRATA_ADAPT_ZERO_STALL") != "0" || find_kv(ex, "STRATA_ADAPT_PROMPT_WARM") != "0" ||
        find_kv(ex, "STRATA_FETCH_BLOCKS") != "16" || find_kv(ex, "STRATA_PLE_BONUS_EARLY") != "1" ||
        find_kv(ex, "STRATA_QSA_ROWS") != "1" || find_kv(ex, "STRATA_VERIFY_QDEDUP") != "1" ||
        find_kv(wm, "STRATA_DF2_Q4_FAST") != "1" ||
        !find_kv(wm, "STRATA_DF2_HEAD_Q4").empty() || !find_kv(wm, "STRATA_DF2_GEMM_WMMA").empty()) {
        std::fprintf(stderr, "FAIL: flash_next baked defaults missing or regressed\n");
        return 1;
    }
#endif

    // Verify explicit overrides (both 0->1 and 1->0) win over apply_white_defaults
    setenv("STRATA_Q8_PACKED", "1", 1);
    setenv("STRATA_DQ_FAST", "0", 1);
    strata::core::apply_white_defaults(0);
    if (std::string(std::getenv("STRATA_Q8_PACKED")) != "1" ||
        std::string(std::getenv("STRATA_DQ_FAST")) != "0") {
        std::fprintf(stderr, "FAIL: explicit env override was clobbered\n");
        return 1;
    }

    // Verify STRATA_EXACT_REF=1 disables WMMA, lossy q4_opt, and forces exact ref overrides
    setenv("STRATA_EXACT_REF", "1", 1);
    const auto ex_ref = strata::core::white_exact_env();
    if (!strata::core::white_wmma_env().empty()) {
        std::fprintf(stderr, "FAIL: STRATA_EXACT_REF=1 did not clear white_wmma_env\n");
        return 1;
    }
    if (find_kv(ex_ref, "STRATA_WMMA_GEMM") != "0" || find_kv(ex_ref, "STRATA_SELECT_F16") != "0" ||
        find_kv(ex_ref, "STRATA_PF_DIRECT_Q") != "0") {
        std::fprintf(stderr, "FAIL: STRATA_EXACT_REF=1 did not disable WMMA/F16/PF_DIRECT_Q\n");
        return 1;
    }
    if (strata::core::q4_opt_lossy()) {
        std::fprintf(stderr, "FAIL: STRATA_EXACT_REF=1 did not disable q4_opt_lossy\n");
        return 1;
    }

    // Verify STRATA_WHITE_DEFAULTS=0 disables all default tables
    setenv("STRATA_WHITE_DEFAULTS", "0", 1);
    if (!strata::core::white_exact_env().empty()) {
        std::fprintf(stderr, "FAIL: STRATA_WHITE_DEFAULTS=0 did not clear white_exact_env\n");
        return 1;
    }

    std::printf("white_defaults_test (%s): PASS\n", strata::core::white_geometry_name());
    return 0;
}
