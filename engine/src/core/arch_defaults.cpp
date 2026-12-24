// src/core/arch_defaults.cpp - white (gfx1101, Linux, discrete RX 7800 XT) architecture defaults.
// All non-gfx1101 tables (gfx12, gfx1151, gfx1103 iGPU, Windows, WSL2, CUDA) are removed.
#include "strata/core/arch_defaults.hpp"
#include "strata/core/white_defaults.hpp"

namespace strata::core {

std::vector<std::pair<std::string, std::string>> arch_default_env(const char*) { return {}; }
std::vector<std::pair<std::string, std::string>> arch_default_env(const char*, bool) { return {}; }
std::vector<std::pair<std::string, std::string>> arch_default_env(const char*, bool, bool) { return {}; }

bool gfx12_prefill_share_default(const char*, bool) { return false; }
bool gfx12_prefill_share_default(const char*) { return false; }

bool igpu_prompt_defaults_arch(const char*) { return false; }
bool igpu_prompt_set_enabled(const char*, bool) { return false; }
bool igpu_uma_arena_default(const char*, bool, bool, bool) { return false; }
bool igpu_arena_no_thp_default(const char*, bool, bool) { return false; }
bool igpu_kfd_settle_default(const char*, bool, bool) { return false; }
bool igpu_cache_drop_default(const char*, bool, bool) { return false; }
bool igpu_fused_prompt_default(const char*, bool, bool) { return false; }

std::vector<std::pair<std::string, std::string>> igpu_default_env(const char*, bool) { return {}; }
std::vector<std::pair<std::string, std::string>> parallel_default_env(const char*, bool, int) { return {}; }
std::vector<std::pair<std::string, std::string>> parallel_default_env_cuda(bool, int) { return {}; }
std::vector<std::string> apply_parallel_defaults_cuda(bool, int) { return {}; }
std::vector<std::pair<std::string, std::string>> gdn_default_env_cuda(bool) { return {}; }
std::vector<std::string> apply_gdn_defaults_cuda(bool) { return {}; }
std::vector<std::pair<std::string, std::string>> gdn_chunked_default_env(bool, bool) { return {}; }
std::vector<std::string> apply_gdn_chunked_default(bool, bool) { return {}; }
std::vector<std::pair<std::string, std::string>> launch_default_env(const char*, bool) { return {}; }

std::vector<std::string> apply_arch_defaults(const char* /*gcn_arch*/, bool /*integrated*/, int batch_slots, bool /*mmq_built*/) {
    return apply_white_defaults(batch_slots);
}

}  // namespace strata::core
