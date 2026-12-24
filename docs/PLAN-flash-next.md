# `PLAN-flash-next.md` — Phased `white-flash-next` (`Qwen3.8-Flash-Next`) Optimization Plan

*Completed engineering optimization plan and commit ledger for `Qwen3.8-Flash-Next`. Looking to run a model instead? Start with [README.md](../README.md) or [REFERENCE.md](REFERENCE.md).*

Date: 2026-12-12 (updated 2026-12-15, `e9feb9b26`)  
Target binary: `build/white-flash-next/strata-flash-next` (`flash_next` geometry on `white`: RX 7800 XT `gfx1101`, ROCm `7.14.1`, Ryzen 7 5700X `znver3`, 64 GB RAM no-swap).  
Empirical basis: [THEORY-flash-next.md](THEORY-flash-next.md) (live logged-out stage profiles + 15 diagnostic probes on `flash-ud-iq4xs`, `flash-iq3s`, and `flash-gyro-l`).

**Protocol (same discipline as Qwen4 C1–C5 + Item 1):**
- One coherent lever per commit, parity-gated via `./scripts/build.sh white-flash-next --parity` (plus `white-qwen4 --parity` whenever shared engine code changes).
- Interleaved `bench/bench_wllm.py` evaluation (6-prompt code + prose panel + cold prefill + deep-context 3-needle gate), `0` HSACO spills on custom kernels, `0` `hipBLASLt` fallbacks, `0` decode file reads, `0` GPU pauses, and bounded `journalctl -p err` check after every live run.
- Keep `flash-ud-iq4xs` (`Max`, `min_ram >= 3.0 GiB` @ 104K peak / `>= 4.5 GiB` ready), `flash-iq3s` (`Desktop` + `Max`), and `flash-gyro-l` (`Desktop`, `min_ram >= 9.5 GiB`) all verified with zero regressions.

---

## Phase F1 — Zero-Risk Baked Defaults, Partial `LFUSE` Unlock, `hipBLASLt` Calibration & Config Sweep *(DONE 2026-12-12, `3b8e681ce`)*

**Implemented changes (`3b8e681ce`):**
1. **`engine/include/strata/core/white_defaults.hpp` + `white_defaults_test.cpp`:** Baked `STRATA_Q8_PACKED=0`, `STRATA_Q8_INPLACE=0` (with `=1` kept per-profile in `profiles/flash-ud-iq4xs*.toml` after catching a `-17%` regression on `flash-gyro-l`'s `84` `Q8_0` matrices), `STRATA_ATTN_V3=1`, `STRATA_SELECT_LONG=1`, `STRATA_FUSE_DENSE_MMVQ=1`, `STRATA_FUSE_WAIT=1`, `STRATA_FUSE_HITS=1`, `STRATA_ONE_TOKEN_COMMIT=1`, and `STRATA_DEQUANT_SIDE=1`. Kept `STRATA_DF2_HEAD_Q4`, `STRATA_DF2_GEMM_WMMA`, and `STRATA_TQP_AVX2_FAST` OFF.
2. **`engine/src/core/verify.cpp`:** Unlocked partial-residency `STRATA_LFUSE=1` + gated `hits_in_combine` (`native_moe_combine_multi_hits_added_gated`) for single-GPU `flash_next` (`!batch_rec_ && !peer_autonomous_ && !remote_opt_`), verified 0-ULP bitwise exact (`memcmp == 0` under `STRATA_EXACT_REF=1`).
3. **`tuning/gfx1101-flash-next-hipblaslt-100401.txt`:** Calibrated the 2 missing warmup rows (`f16 64 320 64 64 2650`, `bf16 64 320 64 64 1955`) → **`0` `hipBLASLt` fallbacks**.
4. **`profiles/flash-*.toml` + `bench/bench_wllm.py`:** Tuned `draft_conf = 0.5` on `flash-ud-iq4xs*` & `flash-iq3s*` (kept `0.7` on `flash-gyro-l` where `0.7` beat `0.5`: `41.95 vs 41.45`), and added case-insensitive needle matching (`tok.lower() in r["content"].lower()`).

**Verified F1 Results (`0` fallbacks, `0/0 ms` pauses, `0` journal errors, `0`-ULP `LFUSE` parity, dual-geometry core parity PASS):**
- **`flash-ud-iq4xs` (Max, `104K`):** `59.2 → 60.9` med (`+2.9%`, `Q8_INPLACE=1` + `dc=0.7`), code `69.8 → 71.65`, `13K` prefill `1,221 → 1,259 ppts`, `104K` `1,583 → 1,604 ppts / 34.4 tps` (`3/3`), GPU pauses `2/351 ms → 0/0 ms`; isolated `dc=0.5` beat `dc=0.7` (`+1.35` med / `+0.7` code / `+0.45` prose) — baked `STRATA_Q8_INPLACE="1"` + `draft_conf=0.5` in `profiles/flash-ud-iq4xs*.toml`.
- **`flash-iq3s` (Max):** `74.8 → 76.35` med (`dc=0.7`) → **`77.35` med (`+3.4%`) / `91.2` code (pk `93.9`) / `75.95` prose (`+8.0%`)** with `draft_conf=0.5`; prefill `5K` `1,505 → 1,610 ppts` (`+7.0%`), `13K` `1,734 → 1,777 ppts`, `26K` `1,854 ppts` (`3/3`) — baked `draft_conf=0.5` in `profiles/flash-iq3s*.toml`.
- **`flash-gyro-l` (Desk-sim `r=3072`):** Caught `-17%` `Q8_INPLACE=1` regression (`40.6 → 33.7`); with `STRATA_Q8_INPLACE=0` + `Q8_PACKED=0` default, lifted `flash-gyro-l` to **`41.95` med (`+3.3%`) / `47.35` code (`+2.3%`) / `40.95` prose (`+2.1%`)**, `5K` `986 → 1,080 ppts` (`+9.5%`), `26K` `1,390 ppts` (`3/3`, `fb=0`).

---

## Phase F2 — `fetch_blobs` Grid Throttling & Side-Stream Overlap Verdict *(DONE 2026-12-12, `e67d64b57`)*

**Key Empirical Finding (HIP `gfx1101` graph cross-stream overhead vs PCIe CTA throttling):**
- Tested both `STRATA_FETCH_OVERLAP=2` (early fork + concurrent `wait_flag_ge` spinloop on `fetch_cs_`) and `STRATA_FETCH_OVERLAP=1` (wait `m_flagB_` on `cs`, then fork `fetch_blobs` + `rebase_ptrs` on `fetch_cs_` concurrently with `VRAM hits` on `cs`). Both passed **0-ULP logits parity (`memcmp == 0`)**, but HIP cross-stream graph fork/join events hurt `flash-iq3s` (`77.35 → 65.2` med, `1/109 ms` pause) and `flash-ud-iq4xs` (`59.5 → 59.0`) — the exact same `gfx1101` HIP graph sync cost seen earlier with `STRATA_SH_STREAM`.
- Rewriting `fetch_blobs_kernel` with a per-blob `for (k=0..nb)` outer loop caused PCIe burst thrashing at `b=384` on non-swap-back `flash-iq3s` (`93.9 → 65.1 tok/s`); restoring the original `total = nb * per` loop with an early `if (nb <= 0) return;` guard + configurable `STRATA_FETCH_BLOCKS` (default `384`) isolated the true win:
- **`STRATA_FETCH_OVERLAP=0` + `STRATA_FETCH_BLOCKS=16` on `flash-gyro-l` (Desk-sim `r=3072`):** **`41.95 → 42.95` med (`+2.4%`, `+5.8%` vs baseline `40.6`), `47.3` code / `41.55` prose, `0/0 ms` pauses, `fb=0`, `min_ram=11,853 MiB`** — beating `ov=1` (`42.2`) and matching `ov=2` (`42.9`, which had a `214 ms` pause) with **zero cross-stream events**. Throttling from `384 → 16` blocks stops `fetch_blobs` from starving Ryzen's `10.1 GB/s` CPU TQP pool on PCIe/DDR4.
- **Kept change:** Reverted all `fetch_cs_` / `STRATA_FETCH_OVERLAP` code; kept only `STRATA_FETCH_BLOCKS` + `if (nb <= 0) return;` in `engine/src/kernels/cuda/verify_kernels.cu` and set `STRATA_FETCH_BLOCKS = "16"` in `profiles/flash-gyro-l.toml` (`f2c-ud-ov0-b32` on `flash-ud-iq4xs` was `+0.4` med, `59.9` vs `59.5`, within noise).

---

## Phase F3 — Shared-Engine Upstream `gfx11` Cherry-Picks *(DONE 2026-12-12, `a68b75d3b`, `36246e866`)*

**Verified F3 Results (wins on BOTH `flash_next` and `q4_lite`, dual-geometry parity + `hip_dpp_shfl_parity` PASS, `0` failures):**
- **F3.1 (`a68b75d3b`) — `#9518` (`STRATA_GDN_FUSE=1`) + `#9532` (`STRATA_DQ_FAST=1`) + `#9516` (`GR_DOWN_PF`/`GR_UP_HIP`/`GR_DOWN_HIP`, kept opt-in) + stability fixes (`#9582` `iq_embed_rows`, `#9485` NaN/tiny temp greedy, `#9486` `ConversationCache::put`, `#9493` `PleReader::close()`, `5173db096` HIP `--kv-grow` map-before-zero; `#9583` Wave32 HIP `SELECT_LONG` was already in tree):**
  - Baked `STRATA_DQ_FAST=1` into `white_exact_env()` (0-ULP exact) and `STRATA_GDN_FUSE=1` into `white_wmma_env()`:
    - `qwen4-iq3xxs` (`5K/13K/26K` prefill): `3,568 → 3,658 (+2.5%)`, `4,023 → 4,109 (+2.2%)`, `4,094 → 4,188 ppts (+2.3%)`.
    - `flash-ud-iq4xs` (`5K/13K` prefill): `900 → 938 (+4.2%)`, `1,335 → 1,367 ppts (+2.5%)`.
  - `#9516` `GR_UP_HIP`/`GR_DOWN_HIP` A/B: existing `STRATA_GR_RDNA_Q8=1` (`rdna_gr_up_q8_multi` + `gr_down_q8_q4`/`gr_down_q8_fast`) remained faster on both `qwen4-iq3xxs` (`T6 15.86 vs 16.24 ms`) and `flash-iq3s` (`77.25 vs 76.9` med); kept `#9516` opt-in (`0` default).
- **F3.2 (`36246e866`) — PR `#9520` (`-DSTRATA_HIP_DPP_SHFL=ON` in `engine/CMakePresets.json` `white-base`, `intrinsics.hpp`, `dpp_shfl_parity.cpp`):**
  - `hip_dpp_shfl_parity`: `2,432/2,432` lane values & reductions bit-exact on `gfx1101`.
  - Every `qwen4-iq3xxs` window (`T1..T8`) faster (`T6 15.86 → 15.73 ms`, `T8 25.12 → 24.98 ms`, 0-ULP bit-exact `sha=cccd39c262`); HTTP `bench_wllm.py` hit new records across the board:
    - `qwen4-iq3xxs` Max `256K`: **`191.8` med (`+2.15`) / `234.9` code (pk `259.2`)**, `5K/13K/26K`: `3,621 / 4,098 / 4,185 ppts` (`0/0 ms` pauses).
    - `flash-iq3s` Max: **`77.4` med / `91.35` code (pk `94.5`) / `75.85` prose**, `5K/13K` prefill **`1,696 (+5.4%) / 1,789 ppts`** (0-ULP bit-exact across all 6 prompts).
    - `flash-gyro-l` Desk-sim (`r=3072`): **`43.15` med (`+6.3%` vs baseline `40.6`) / `47.3` code / `41.65` prose**, `0/0 ms` pauses (0-ULP bit-exact across all 6 prompts).
    - `flash-ud-iq4xs` Max: `71.25` code (`+0.55`), `59.2` med / `57.35` prose, `0/0 ms` pauses.

---

## Phase F4 — Custom `gfx1101` Wave32 & `znver3` AVX2 `flash_next` Kernels *(DONE 2026-12-12)*

**Verified F4 Results (0 HSACO spills, 0-ULP bitwise exact parity, dual-geometry core parity PASS):**
- **F4.1 (`22e4e76b0`) — 8 KiB L1d `tq_pair_table()` AVX2 (`TQP5/6/7`) + `flash-gyro-l` `pcie_frac = 0.65 → 0.48`:**
  - Replaced `16 × 16 KB` L2-thrashing LUT lookups in `tq_avx2.cpp` with an 8 KiB L1d-resident pair table (`tq_pair_table()`), lifting Ryzen 7 5700X `flash-gyro-l` CPU pool throughput **`10.5 → 14.3 GB/s` (`+36.2%`)**.
  - Rebalanced `profiles/flash-gyro-l.toml` `pcie_frac` `0.65 → 0.48`, jumping `flash-gyro-l` Desk-sim **`43.15 → 47.4` med (`+9.8%`) / `47.3 → 57.35` code (`+21.2%`)** (`0/0 ms` pauses).
- **F4.2 (`87b2f35f6`) — Fused `swiglu_hadamard128_q8_1` + `Q5_0` & `TQP5/6/7` LDS/sub8 DOWN kernels (`0` spills):**
  - Added `swiglu_hadamard128_q8_1_entries_kernel` (`14` VGPRs, `0` spills, 3→1 launch, eliminates 4 HBM passes/call for `had_block=128`).
  - Extended `native_down_lds_kernel` (`row_dot_40_sub8`, `STRATA_DOWN_LDS_EXT=1`) to `Q5_0 (6)` (`163` VGPRs, `0` spills) and `TQP5/6/7 (147/148/149)` (`144–148` VGPRs, `0` spills), plus `native_down_multi_kernel` 8-lane sub8 (`s_hq_buf` LDS) to `TQP5/6/7` (`129–135` VGPRs, `0` spills, covering strided PCIe calls).
  - Added 0-ULP `TQP5/6/7 had_block=128 + d_signs` parity suite in `native_grouped_parity.cpp`. Lifted `flash-gyro-l` Desk-sim to **`48.3` med (`+19.0%` vs `40.6` baseline) / `58.45` code (pk `60.4`, `+26.2%`) / `46.85–47.5` prose**, `0/0 ms` pauses, `fb=0`, `min_ram=11,809 MiB`.
  - Rejected & reverted: `white_tqp_gu_had128_kernel` (`5` x-blocks/group starved CUs: `48.3 → 45.6`), `native_gu_multi_kernel<147..149>` `row_dot_160_sub8` (`256` VGPRs + `52–60 B` spills: `48.25 → 46.8`), and `flash-gyro-l` `pcie_frac > 0.48`.
- **F4.3a (`ca9dda3cf`) — 0-ULP Multi-Token AVX2 `q50_256_down_rows` (`Q5_0`, `33/48` `ud` layers) + `iq4nl_rows` `nt=5,6`:**
  - Single weight pass for `K=1..6` tokens + per-row prefetch (`STRATA_Q50_256_MIN=2` default + `q50_256_ok()` self-test vs `dot_q5_0_q8_0`); `native_expert_parity` & `iq_avx2_parity`: `0` rows differ.
  - `flash-ud-iq4xs` Max A/B: code **`70.25 → 71.5 (+1.25)`**, prose **`57.15 → 57.6 (+0.45)`**, faster TTFT on all 6 prompts.
- **F4.3b — `white_iq_flash` + `moe_sh9_flash` + `ADAPT_OVERLAP` + `MMVF_ROWS=0` Verdict *(PROVED NEGATIVE & REVERTED)*:**
  - Built and 0-ULP parity-verified `white_iq_flash.cuh` (32/32 exact, v2 `46–61` VGPRs, `0` spills), then ran full `STRATA_VERIFY_PROFILE=1 STRATA_DECODE_TIMING=1` and end-to-end A/B on `flash-iq3s` & `flash-ud-iq4xs`:
    1. **GGUF `shexp` quant audit:** `ffn_*_shexp.weight` is `0/48` `Q8_0` in `flash-iq3s` (`Q4_K/IQ4_XS/Q6_K/Q5_K` gate/up + `47/48` `IQ4_NL` down) and `1/48` `Q8_0` in `flash-ud-iq4xs` (`47/48` `Q6_K` gate/up + `48/48` `Q8_0` down), so `Q8_0`-only `MOE_SH9` cannot activate on either IQ model.
    2. **Roofline proof:** On `flash-iq3s` Max (`48.83 ms/win`), `VRAM hits = 5.58 ms` sits **100% hidden** inside the DDR4-bound CPU+PCIe wall (`CPU pool 26.85 ms`, `waitB 17.26 ms + PCIe grp 1.42 ms + waitCPU 3.65 ms`). End-to-end `STRATA_WHITE_IQ=1` regressed `77.65 → 77.3` med (`91.85 → 90.5` code). Cleanly reverted (zero dead code).
    3. **`STRATA_ADAPT_OVERLAP=1`** severely regressed `flash-ud-iq4xs` (`60.0 → 45.3` med, hit rate `78% → 65%`), and **`STRATA_MMVF_ROWS=0`** regressed `ud` (`code 72.45 → 71.9`, `prose 58.2 → 57.65`) — both rejected.
    4. **`STRATA_FETCH_BLOCKS=16`** won on **all three** models (`flash-ud-iq4xs` `58.95 → 60.0` med / `71.5 → 72.45` code / `57.6 → 58.2` prose, `flash-iq3s` `+0.25` med & `0/0 ms` pauses, `flash-gyro-l` `+1.0` med), and **`flash-iq3s` Max `kv_resident = 20480`** beat `65536` on both short decode (`+344` VRAM slots `4,879 → 5,223`) and `76.5K` decode (`46.1 vs 45.3` tps, `3/3` needles).

---

## Phase F5 — Bake-In, Full Max-Mode Gates & Documentation *(DONE 2026-12-12, `319dbe053`)*

1. **Baked into code & profiles (zero `--ab-env` flags required):**
   - `engine/include/strata/core/white_defaults.hpp` (`flash_next`): added `STRATA_FETCH_BLOCKS = "16"` (removed redundant per-profile override from `profiles/flash-gyro-l.toml`); asserted in `engine/tests/core/white_defaults_test.cpp`.
   - `profiles/flash-iq3s.toml` & `profiles/flash-iq3s-abliterated.toml` (`[max]`): `kv_resident = 20480`.
2. **Dual-geometry parity & HSACO spill verification:**
   - `./bin/wllm test` (`white-flash-next` + `white-qwen4` core parity + Qwen4 ISTA synthetic parity): **PASS (`0` failures)**.
   - HSACO `.hip_fatbin` spill audit across all custom F4 & `white_iq` kernels on both binaries: **`0` spills**.
3. **Full zero-flag Max-mode `bench/bench_wllm.py` gates (display manager stopped, `VRAM0=188 MiB`, `0` fallbacks, `0` decode file reads, `0/0 ms` GPU pauses, `journalctl -p err`: `-- No entries --`):**
   - **`flash-ud-iq4xs` Max (`104.1K`):** **`60.45` med / `71.85` code (pk `72.7`) / `58.05` prose**; prefill `5K=883.9`, `13K=1,321.8`, `104.1K=1,671.4 ppts / 34.5 tps` (`3/3` needles, `min_ram=3,055 MiB` @ 104K peak / `4,564 MiB` ready, `fb=0` over `6,160` launches).
   - **`flash-iq3s` Max (`76.6K`):** **`77.8` med / `91.2` code (pk `94.1`) / `74.95` prose**; prefill `5K=1,698.7`, `13K=1,818.3`, `76.6K=2,161.8 ppts / 48.0 tps` (`3/3` needles, `min_ram=5,124 MiB`, `fb=0` over `2,316` launches).
   - **`flash-gyro-l` Desk-sim (`r=3072`, `26.1K`):** **`47.45` med / `57.45` code (pk `58.5`) / `46.2` prose**; prefill `5K=1,089.3`, `13K=944.7`, `26.5K=1,412.7`, `26.1K=1,391.9 ppts / 37.6 tps` (`3/3` needles, `min_ram=10,266 MiB`, `fb=0` over `113,255` launches).
   - **`qwen4-iq3xxs` Max `256K` (`ar_on()` regression gate):** **`192.15` med / `235.1` code (pk `259.3`) / `168.7` prose**; prefill `5K=3,645.8`, `13K=4,119.0`, `26.5K=4,208.2`, `26.1K=4,154.7 ppts / 218.4 tps` (`3/3` needles, `min_ram=42,301 MiB`, `fb=0` over `4,806` launches).
4. **Post-F5 Audit Fixes & Live Hyprland Desktop Gate *(DONE 2026-12-13, `b71cb95be`)*:**
   - Landed sweeping audit fixes (`strata-flash-ne` 15-char `comm` truncation in `wllm-memguard`/`wllm`/`bench_wllm.py`, multi-shard `cache_drop.py`, Flash-Next `reasoning_loop_recovery="recover"`, MTP override defaults, `bench_wllm.py --mode desktop` inside `systemd-run --user --scope`, expanded `./bin/wllm test` `+6` parity targets — `0` failures).
   - Live `:8095` Hyprland `0.57.2` Desktop smoke (`flash-gyro-l`, `flash-iq3s`, `qwen4-iq3xxs`): **ALL 3 PASS** (`oom_score_adj=1000` in `app.slice`, `wllm-memguard` + `/health`/`/metrics` active, `401/200/200`, OpenAI + Anthropic, clean `wllm down` releasing `14`/`13`/`17` files, `0` `systemd-oomd` entries).
   - Live Hyprland Desktop zero-flag benchmarks (`app.slice`, `0` fallbacks, `0/0 ms` pauses, `0` `systemd-oomd` entries):
     - **`flash-gyro-l` (`desk-live-gyro-l`):** **`47.3` med / `57.95` code (pk `59.5`) / `45.65` prose**, `5K/13K/26.1K`: `1,111.2 / 931.4 / 1,399.9 ppts` (`38.0 tps`, `3/3`, `min_ram=10,808 MiB`, `0` kernel entries).
     - **`flash-iq3s` (`desk-live-iq3s-v2`):** **`64.15` med / `73.4` code (pk `76.8`) / `60.3` prose**, `5K/13K/26.1K`: `928.4 / 1,599.6 / 1,787.4 ppts` (`42.5 tps`, `3/3`, `min_ram=10,875 MiB`; `STRATA_GFX11_CHUNK=0` tested & rejected: `1,393/1,384 ppts`).
     - **`qwen4-iq3xxs` (`desk-live-qwen4`):** **New Live Desktop record `186.2` med / `226.9` code (pk `251.3`) / `166.2` prose**, `5K/13K/26.1K`: `3,602.8 / 4,044.1 / 4,115.9 ppts` (`195.8 tps`, `3/3`, `min_ram=42,551 MiB`, `0` kernel entries).
5. **Post-F5 Upstream `#9686` (`STRATA_HIP_MMVQ_IL=1`) A/B *(DONE 2026-12-15, `e9feb9b26` — KEPT OPT-IN OFF)*:**
   - Ported `#9686` + unlocked `mmvq_il_parity` on HIP (`0/104` non-PF HSACO spills; bitwise-exact `T=1..8`). Desktop A/B with stock `sm_80` table regressed `flash-iq3s` **`-5.13%` med / `-7.28%` code / `-7.20%` prose** (`64.30 → 61.00`) because `STRATA_HIP_FAST_DEC=1` (`rdna_q6k_mmvq`/`rdna_kq_mmvq`) already beats `native_mmvq_il` on `40/40` `Q6_K` cells and `Q4_K`/`Q5_K` `T>=4`, while `flash-gyro-l` has `0` eligible matrices (`100% Q8_0`). Added measured `gfx1101` table (`kIlRows_1101`: `IQ4_XS`+`Q3_K` only) and kept `STRATA_HIP_MMVQ_IL` opt-in OFF (see [THEORY-flash-next.md](THEORY-flash-next.md) §6.3).
6. **Docs updated:** `README.md`, `docs/PROGRESS.md`, `docs/THEORY-flash-next.md`, `docs/PLAN-flash-next.md`, `docs/THEORY-q4lite.md`, `docs/BACKLOG.md`.

---

## Execution Ledger Summary (`1a83554c8` → `319dbe053`)

| Phase | Commit(s) | Key Files / Symbols | Verified Impact (`flash_next`) | Parity / Spill Gate | Also Helped `q4_lite`? |
|---|---|---|---|---|:---:|
| **F1** *(DONE)* | `3b8e681ce` | `white_defaults.hpp`, `verify.cpp`, `gfx1101-flash-next-hipblaslt-100401.txt`, `profiles/flash-*.toml`, `bench_wllm.py` | **`+2.9%..+3.4%` decode**, `+7%..+9.5%` prefill, **`0` fallbacks** | 0-ULP `LFUSE` (`memcmp==0`), dual-geom PASS | No (already baked) |
| **F2** *(DONE)* | `e67d64b57` | `verify_kernels.cu` (`STRATA_FETCH_BLOCKS`, `if (nb<=0) return;`), `flash-gyro-l.toml` | **`+1.0` med `gyro-l`, `+1.05` `ud`, `+0.25` `iq3s`, `0/0 ms` pauses** | 0-ULP exact | No |
| **F3.1–F3.2** *(DONE)* | `a68b75d3b`, `36246e866` | `CMakePresets.json`, `intrinsics.hpp`, `dpp_shfl_parity.cpp`, `prefill/kernels.cu`, `dequant_bf16.cu`, `fused_gr.cu`, `sampler.cu`, `conversation_cache.hpp`, `ple_reader.cpp`, `layer.cpp` | **`+2.5%..+5.4%` prefill**, `+0.2..+2.15` med decode | `2,432/2,432` DPP + `28/28` sampler + `gdn`/`gr` PASS | **Yes** (`qwen4` **`192.15` med / `4,208` ppts**) |
| **F4.1–F4.3** *(DONE)* | `22e4e76b0`, `87b2f35f6`, `ca9dda3cf` | `tq_avx2.cpp`/`tq_states.hpp` (`tq_pair_table()`), `iq_kernels.cu` (`swiglu_hadamard128_q8_1_entries_kernel`, `native_down_lds_kernel<6/147..149>`, `native_down_multi_kernel<147..149>`), `kq_dots_avx2.cpp`/`kq_avx2.cpp` (`q50_256_down_rows`), `iq_avx2_rows.inl` (`nt=5,6`) | **`gyro-l` `+17%..+24%` (`47.45–48.3` med / `58.5` code)**, `ud` `+1.25` code | **`0` HSACO spills**, 0-ULP GPU + CPU parity PASS | Shared `Q5_0`/`IQ4_NL` CPU helpers |
| **F5** *(DONE)* | `319dbe053` | `white_defaults.hpp` (`FETCH_BLOCKS=16`), `white_defaults_test.cpp`, `flash-iq3s*.toml` (`kvr=20480`), `flash-gyro-l.toml`, all repo docs | All 4 zero-flag gates **PASS** (`0` fallbacks, `0` file reads, `0/0 ms` pauses, `0` journal err) | `./bin/wllm test` dual-geom PASS, `0` spills | **`qwen4` new record (`192.15` med)** |
