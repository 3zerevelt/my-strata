#!/usr/bin/env bash
# Build & parity-test helper for white (gfx1101, ROCm 7.14.1, Ryzen 7 5700X).
# Caps build priority and concurrency (nice -n 10, max -j 6) to keep the desktop responsive and avoid thermal/memory spikes.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
_SAVED_ROCM_PATH="${ROCM_PATH:-}"
for _env in "$HOME/.config/wllm/env" "$REPO_ROOT/.wllm-local.env"; do
  if [ -f "$_env" ]; then
    set -a
    # shellcheck disable=SC1090
    source "$_env"
    set +a
  fi
done
export ROCM_PATH="${_SAVED_ROCM_PATH:-${ROCM_PATH:-/opt/rocm}}"
VENV_BIN="$REPO_ROOT/.venv/bin"
export PATH="$VENV_BIN:$PATH"
CMAKE_BIN="${CMAKE_BIN:-$(command -v cmake)}"

CORE_PARITY_TARGETS=(
  white_defaults_test
  repeated_edit_test
  pp_pool_tracker_test
  async_promo_test
  cpu_moe_pool_test
  dot_x4_policy_test
  gr_parity
  native_dense_types_parity
  iq_multi_parity
  native_grouped_parity
  verify_parity
  hip_dpp_shfl_parity
  resident_plan_parity
  rope_parity
  sampler_greedy_rule_test
  ple_reader_test
  tqp_cpu_test
  iq_avx2_parity
  elementwise_parity
  dflash2_q4_parity
)

usage() {
  cat <<'EOF'
Usage: scripts/build.sh <preset|vision|all> [--parity] [--q4-parity] [--clean] [--targets t1 t2...]
  presets: white-flash-next | white-qwen4 | vision | all
EOF
}

if [ $# -lt 1 ]; then
  usage >&2
  exit 2
fi

WHAT="$1"
shift
RUN_PARITY=0
RUN_Q4_PARITY=0
DO_CLEAN=0
EXTRA_TARGETS=()

while [ $# -gt 0 ]; do
  case "$1" in
    --parity) RUN_PARITY=1 ;;
    --q4-parity) RUN_Q4_PARITY=1 ;;
    --clean) DO_CLEAN=1 ;;
    --targets)
      shift
      while [ $# -gt 0 ] && [[ "$1" != --* ]]; do
        EXTRA_TARGETS+=("$1")
        shift
      done
      continue
      ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

build_engine() {
  local preset="$1"
  local bdir="$REPO_ROOT/build/$preset"
  if [ "$DO_CLEAN" = 1 ]; then
    rm -rf "$bdir"
  fi
  "$CMAKE_BIN" -S "$REPO_ROOT/engine" --preset "$preset"
  local targets=()
  if [ "${#EXTRA_TARGETS[@]}" -gt 0 ]; then
    targets=("${EXTRA_TARGETS[@]}")
  else
    targets=(strata tune_hipblaslt)
    if [ "$RUN_PARITY" = 1 ]; then
      targets+=("${CORE_PARITY_TARGETS[@]}")
      if [ "$preset" = "white-flash-next" ]; then
        targets+=(file_expert_source_test)
      fi
    fi
    if [ "$RUN_Q4_PARITY" = 1 ]; then
      targets+=(native_expert_parity)
    fi
  fi
  nice -n 10 "$CMAKE_BIN" --build "$bdir" -j 6 --target "${targets[@]}"

  if [ "$RUN_PARITY" = 1 ]; then
    echo "=== Running core parity suite ($preset) ==="
    "$bdir/white_defaults_test"
    "$bdir/repeated_edit_test"
    "$bdir/pp_pool_tracker_test"
    "$bdir/async_promo_test"
    "$bdir/cpu_moe_pool_test"
    if [ "$preset" = "white-flash-next" ]; then
      "$bdir/file_expert_source_test"
    fi
    "$bdir/tqp_cpu_test"
    "$bdir/iq_avx2_parity"
    "$bdir/dot_x4_policy_test"
    "$bdir/sampler_greedy_rule_test"
    "$bdir/ple_reader_test" --selftest
    "$bdir/hip_dpp_shfl_parity"
    "$bdir/resident_plan_parity"
    "$bdir/rope_parity"
    "$bdir/gr_parity" --selftest
    "$bdir/native_dense_types_parity"
    STRATA_KQ_SPLIT=1 "$bdir/iq_multi_parity"
    STRATA_EXP_MODE=0 "$bdir/native_grouped_parity"
    "$bdir/verify_parity" --selftest
    "$bdir/elementwise_parity"
    "$bdir/dflash2_q4_parity"
    echo "=== Core parity PASS ($preset) ==="
  fi

  if [ "$RUN_Q4_PARITY" = 1 ]; then
    echo "=== Running Qwen4 synthetic parity ($preset) ==="
    for pair in iq3_xxs/iq3_s iq3_s/iq3_s iq2_s/iq3_s iq2_xxs/iq3_s iq3_xxs/iq2_s iq3_xxs/iq3_xxs q4_k/q5_k; do
      Q4KQ_PARITY_EMBD=2048 Q4KQ_PARITY_FF=512 "$bdir/native_expert_parity" --synthetic "$pair"
    done
    echo "=== Qwen4 synthetic parity PASS ($preset) ==="
  fi
}

build_vision() {
  local vsrc="$REPO_ROOT/terminal/tools/vision"
  [ -d "$vsrc" ] || vsrc="$REPO_ROOT/tools/vision"
  local bdir="$REPO_ROOT/build/white-vision"
  if [ "$DO_CLEAN" = 1 ]; then
    rm -rf "$bdir"
  fi
  "$CMAKE_BIN" -S "$vsrc" -B "$bdir" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DSTRATA_PORTABLE=OFF \
    -DSTRATA_VISION_CUDA=OFF \
    -DSTRATA_VISION_HIP=OFF \
    -DSTRATA_VISION_SYCL=OFF
  nice -n 10 "$CMAKE_BIN" --build "$bdir" -j 6 --target strata-vision
}

case "$WHAT" in
  white-flash-next|white-qwen4)
    build_engine "$WHAT"
    ;;
  vision)
    build_vision
    ;;
  all)
    build_engine white-flash-next
    build_engine white-qwen4
    build_vision
    ;;
  *)
    echo "Unknown target: $WHAT" >&2
    usage >&2
    exit 2
    ;;
esac
