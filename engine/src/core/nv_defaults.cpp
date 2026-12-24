// src/core/nv_defaults.cpp - NVIDIA CUDA default tables removed on white (HIP gfx1101 only).
#include "strata/core/nv_defaults.hpp"

namespace strata::core {

bool adapt_fetch_default_card(int, int, uint64_t) { return false; }
std::vector<std::pair<std::string, std::string>> nv_default_env(int, int) { return {}; }
std::vector<std::pair<std::string, std::string>> nv_default_env(int, int, bool) { return {}; }
std::vector<std::pair<std::string, std::string>> nv_default_env(int, int, bool, uint64_t) { return {}; }
std::vector<std::pair<std::string, std::string>> nv_default_env(int, int, bool, uint64_t, int) { return {}; }
std::vector<std::string> apply_nv_defaults(int, int, uint64_t, int) { return {}; }

std::vector<std::pair<std::string, std::string>> nv_kq_default_env(int, int, bool) { return {}; }
std::vector<std::pair<std::string, std::string>> nv_kq_default_env(int, int) { return {}; }
std::vector<std::string> apply_nv_kq_default(int, int, bool, bool) { return {}; }
bool nv_kq_expert_type(int) { return false; }
bool nv_kq_line_wanted(const std::vector<std::pair<int, int>>&) { return false; }
bool nv_kq_fused_here(int, int, int) { return false; }
std::string nv_kq_default_line(bool) { return {}; }
std::string nv_kq_default_line(bool, bool) { return {}; }
void apply_spec_adapt_default(int, int) {}

}  // namespace strata::core
