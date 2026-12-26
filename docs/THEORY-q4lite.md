# `THEORY-q4lite.md` — Roofline & Stage Breakdown for `Qwen4-35B-A3B` on `white` (`gfx1101`)

*Deep hardware roofline, VRAM accounting, and GPU kernel profiling for contributors. Looking to run a model instead? Start with [README.md](../README.md) or [REFERENCE.md](REFERENCE.md).*

Date: 2026-12-09 (updated post-Option C `#10787`/`#8854`/`#11215`, 2026-12-24, `2bcf7ab42`)  
Model: `Qwen4-35B-A3B` (`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`, `trunk40` + `Q8_0` PLE + `agentionai DFlash2-Agent hybrid-selq4`)  
Geometry (`q4_lite.hpp`): `40` layers (`10 × (3 GDN + 1 QSA)`), `n_embd=2048`, `hc=4`, `hc_lr=256`, `256` experts (`8` routed + `1` shared, `n_ff=512`, `10,240` total), `16Q/2KV` (`hd=256`, QSA budget `2048`), **`1,048,576` native context** (`config.json` `rope_type: "default"`, GGUF `qwen4exp.context_length = 1048576`; fixed 2026-12-15 via `#8873` + `trained_context = 1048576` in `profiles/qwen4-*.toml` — `1M` runs natively without YaRN).

---

## 1. Measured Hardware Ceilings on `white`

| Subsystem | Metric | Measured |
|---|---|---:|
| RX 7800 XT (`gfx1101`, 60 CUs / 30 WGPs, wave32) | Sustained GDDR6 read BW (256 MB) | **602 GB/s** (`685` L3-assisted) |
| RX 7800 XT (`gfx1101`) | Tuned FP16 / BF16 GEMM (`hipBLASLt 1.4.1`) | **43.85 / 44.27 TFLOPS** |
| Ryzen 7 5700X (`znver3`, 7w + host) | AVX2 CPU expert pool | **21.8–32.7 GB/s** |
| NVMe (`/`) | Sequential arena load | **3.14 GiB/s** |

---

## 2. Exact Pack Byte Accounting (`qwen4-iq3xxs`)

| Component | Size | Placement (Desktop `r=2048`) | Placement (Max `r=256`) |
|---|---:|---|---|
| Dense weights (`dense.bin` + `Q8_0` HC `0.33 GiB`, `Q8_INPLACE=1`) | **~1.74 GiB** | 100% VRAM | 100% VRAM |
| Routed experts (`40 × 256 = 10,240` blobs) | **11.28 GiB** (`~1.13 MB`/blob avg) | `8,910` slots (`9.80 GiB`, **87.0% slots → 99.1%–99.8% hit rate** w/ `DFlash2-Agent` hybrid; `8,944` w/ RadixArk) + RAM complement | **100% VRAM `ar_on()` at `256K` default** (`~790 MiB` free w/ `DFlash2-Agent` hybrid; `828 MiB` w/ RadixArk); `~9,463`–`9,497` slots (`99.8%` hit) at `1M` (`--context 1048576`, native `1M`, no YaRN) |
| `Q8_0` PLE table (`ngram-Q8_0.gguf`, `STRATA_PLE_AUTO_RAM=1`) | **20.27 GiB** | 100% RAM faulted-in, **unlocked** (`0` VRAM, `2.5 ms` short prefill; `mlock` A/B closed null 2026-12-15) | 100% RAM faulted-in, unlocked (`0` VRAM) |
| `agentionai` DFlash2-Agent (`hybrid-selq4.pack`, `STRATA_DF2_HEAD_Q4=1`) | **393 MiB** (`116.8 MiB` Q4 head; `+37 MiB` vs RadixArk `356 MiB`) | 100% VRAM (`8,910` expert slots) | 100% VRAM (`100%` `ar_on()`, `~790 MiB` free) |
| KV cache (`--kv int8`, `10,560 B/tok`, `--kv-resident 20480`) | **0.20 GiB** VRAM + `2.6 GiB` (`256K`) / `10.3 GiB` (`1M`) RAM | Streamed VRAM + RAM | Streamed VRAM + RAM |
| `alesha-pro` `cvec` (`L1..39`, F32 `[2048]`) | **314 KiB** | 100% VRAM | 100% VRAM |

### Quant Composition (`packs/qwen4-35b-a3b-iq3xxs/native_experts.txt`)
- **Gate/Up (`40` layers):** `18× IQ3_S (21)`, `9× IQ2_S (22)`, `5× IQ2_XXS (16)`, `4× IQ2_XS (17)`, `3× IQ3_XXS (18)`, `1× IQ1_M (29)`. (`39/40` layers hit `expdec_gu_kernel`.)
- **Down (`40` layers):** **`30× IQ3_S (21)`**, `4× IQ2_S (22)`, `4× IQ3_XXS (18)`, `1× IQ2_XXS (16)`, `1× IQ2_XS (17)`. (`38/40` layers hit `expdec_down_kernel`.)

---

## 3. DFlash2 Draft Pass Breakdown (`STRATA_DF2_PROFILE=1` / `STRATA_DF2_TIMING=1`)

Measured on `qwen4-iq3xxs` (`STRATA_DF2_HEAD_Q4=1`, `STRATA_DF2_GEMM_WMMA=1`, `spec=6`, `draft-conf=0.35`, stock RadixArk `q4_0-selq4` `356 MiB` baseline):
- **Graphed GPU draft time:** **`1.50–1.54 ms/round`** (wall `1.92–2.08 ms/round`).
- **Per-stage ungraphed breakdown (`2.034 ms` total across 57 rounds):**
  - `native_mmvq` (Q4_0 `116.8 MiB` draft head): **`0.322 ms`** (`~363 GB/s`)
  - `gemm:gp`: `0.283 ms` | `gemm:mlp.down_proj`: `0.209 ms` | `df2_attention`: `0.185 ms`
  - `gemm:qp`: `0.113 ms` | `df2_conv_rms_quant`: `0.111 ms` | `gemm:o_proj`: `0.107 ms` | `gemm:kp`/`df2_conv_quant`: `0.088 ms` each | `df2_topk`: `0.065 ms`
- **Takeaway:** DFlash2 is only `~6.5–8.0%` of a decode round (`0.32 ms` head logits, well below the `2.0 ms` threshold). Inkling's `sdot4` head (`<0.15 ms` ceiling) is not a top priority.
- **`DFlash2-Agent` quantization A/B (`STRATA_DF2_PROFILE=1`, `2026-12-15`, `qwen4-iq3xxs`):**
  - `agent-q4` (`356 MiB` VRAM, all `Q4_0` mats): **`2.169 ms/round`** (`fc 0.075`, `qp 0.125`, `o_proj 0.114`, `gp 0.273`, `down 0.212`, `head 0.321 ms`)
  - **`agent-hyb` (`393 MiB` VRAM, `+37 MiB`, native `Q8_0` attn/`fc`/conv/`selector_hidden` + `Q4_0` MLP):** **`2.221 ms/round`** (**`+0.052 ms` / `+2.4%`**; `fc 0.099`, `qp 0.142`, `o_proj 0.127`, while `gp 0.272` & `down 0.210` stay at `Q4_0` speed) — **best overall on both Qwen4 models** (beats both `q4` and `q8` on standard & agent panels).
  - `agent-q8` (`483 MiB` VRAM, `+127 MiB`, all `Q8_0` mats): **`2.377 ms/round`** (**`+0.208 ms` / `+9.6%`**; `gp` jumps `0.272 → 0.381 ms`, `down` `0.210 → 0.239 ms` + `-80`/`-50` expert slots for already-`Q4_K` MLP weights).
- **Option C `#8854` HIP DFlash2 fast kernels + native `gfx1101` `v_dot2_f32_f16` (`2026-12-24`, `f0d2379cf` — BAKED):**
  - Adding `__gfx1100__..__gfx1201__` to `df2_fdot2` + baking `STRATA_DF2_ATTN_V5_F16KV=1`, `STRATA_DF2_CTX_FUSE=1`, `STRATA_DF2_HEAD_FUSED_TOPK=1`, `STRATA_DF2_Q8_HIP_AUTO=1`, and `STRATA_DF2_Q4_REPACK=1` (**replacing slower `STRATA_DF2_GEMM_WMMA=1`**, which lost across every single DFlash2 GEMM to exact INT8 `v_dot4_i32_i8`) cut `qwen4-iq3xxs` `agent-hyb` profiled DFlash2 from **`2.142 → 1.648 ms/round` (`-23.1%`, `-9 MiB` VRAM → `387 MiB`)**, lifting unprofiled HIP-graph Max decode **`+4.46%` med / `+5.31%` code (pk `279.2`) / `+4.54%` mean6** (`6/6` faster, `0` HSACO spills on all active kernels, `96/96` GEMM + `560/560` `df2_topk` parity PASS). `STRATA_DF2_CONV_FAST=1` regressed `+0.021 ms/rd` (kept OFF).

---

## 4. Verify GPU Stage Breakdown (`STRATA_VERIFY_PROFILE=1`, `T6` Window, Desktop)

Active routed distinct experts per layer (`STRATA_ROUTE_STATS=1`): `T1: 8.00`, `T2: 12.64`, `T3: 17.23`, `T4: 20.49`, `T5: 24.46`, **`T6: 26.65`** (`1,066` distinct experts / `~1.20 GB` per T6 verify round).

| Stage Bucket (`30 GDN + 10 QSA`, ms at `T6`) | C4 Baked (`d070771ca`) | After C5 (`8ec9172c6`: `dev_hits` + `q4_lite` HC) | After Item 1 (`white_iq` + `moe_sh9` + `MMVF0` + `fuse_hits_plan`) | Total Delta (C4 → Item 1) | Share of New `T6` |
|---|---:|---:|---:|---:|---:|
| **`VRAM hits` (+ fused `Q8_0` shared in Item 1)** | `3.614` *(routed only)* | `3.648` *(routed only)* | **`3.353`** *(routed + shared fused!)* | **`-1.579` vs `4.932` sep (`-32.0%`)** | **20.5%** |
| **`GDN` dense (`qkv+conv+ab+z+rec+out`)** | `3.912` | `3.907` | **`3.910`** | `-0.002` | **23.9%** |
| **`hc0/hc1` down + up + norm** | `4.590` (`1.953 dn / 2.127 up`) | `2.860` (`1.369 dn / 1.491 up`) | **`2.905`** (`1.357 dn / 1.487 up`) | **`-1.685` (`-36.7%`)** | **17.8%** |
| **`QSA` dense (`q+attn+out+kv+select+gate`)** | `2.382` | `2.370` | **`2.312`** | `-0.070` | **14.1%** |
| **`router` + `router+plan`** | `1.871` | `1.472` | **`1.053`** (`0.948 + 0.105` stamp) | **`-0.818` (`-43.7%`)** | **6.4%** |
| **`shared+quant`** | `1.318` | `1.309` | **`0.105`** *(empty stamp; folded into hits)* | **`-1.213` (`-92.0%`)** | **0.6%** |
| **`head` (LM head)** | `0.856` | `0.857` | **`0.853`** | `-0.003` | **5.2%** |
| **`copy+combine`** | `0.625` | `0.635` | **`0.658`** *(includes gated shared add)* | `+0.033` | **4.0%** |
| **`waitA` + `waitB` + `PCIe grp` + `waitCPU` + `(gap)`** | `2.075` (`1.021` empty PCIe) | `0.795` (`0.000` PCIe) | **`0.827`** (`0.105` stamp + `0.285` waitCPU + `0.437` gap) | **`-1.248` (`-60.1%`)** | **5.1%** |
| **Total GPU verify (`T1` / `T6` / `T8`, profiled)** | `— / 21.24 / — ms` | `12.57 / 18.26 / 25.5+ ms` | **`11.32 / 16.34 / 21.83 ms`** | **`-4.90 ms` @ `T6` (`-23.1%`)** | **100%** |
| **CLI Greedy `code512` (`strata-qwen4`)** | `234.2 tok/s` | `264.68 tok/s` | **`297.18 tok/s`** | **`+63.0 tok/s` (`+26.9%`)** | — |
| **Desktop HTTP `bench_wllm.py` (`med` / `code` / `prose`)** | `142.3 / 178.5 / 124.9` | `158.7 / 202.1 / 143.2` | **`184.8 / 224.9 (pk 248.8) / 164.9`** | **`+42.5 / +46.4 / +40.0 tok/s` (`+29.9%`)** | — |

### Why C5 + Item 1 Worked (Root Causes)
1. **Empty PCIe staging + host plan spins (`-1.41 ms/round`):** `pcie_frac = 0.25` forced `waitA`, `waitB`, and an empty `PCIe grp` launch on all 40 layers despite `99.2%` VRAM hits (`0.00` PCIe experts). Switching to `pcie_frac = 0` + `STRATA_VERIFY_DEVICE_HITS=1` + `STRATA_FUSE_WAIT=1` + `STRATA_FUSE_HITS=1` + `STRATA_ONE_TOKEN_COMMIT=1` eliminated `waitB` + `PCIe grp` and cut `waitA` (`-73%`) and `router+plan` (`-38%`) bit-identically.
2. **Locked-out `rdna_gr_up_q8_multi` + `Q8_SPB=8` VGPR spill (`-1.22 ms/round`):** On `q4_lite` (`N=2048, LR=256`), `Q8_KC=1024`, `Q8_CPS=2`, `Q8_SPB=8` (vs Flash-Next `Q8_CPS=4, Q8_SPB=5`). Upstream `fused_gr.cu` (dispatch now at `fused_gr.cu:5162`) hardcoded `N==2560 && Q8_CPS==4`, locking `q4_lite` out of our Wave32 `v_dot2_f32_f16` `rdna_gr_up_q8_multi` and running `gr_down_q8_fast_kernel` with 64 weight VGPRs (causing a `T>=5` VGPR spill cliff). Unlocking `rdna_gr_up_q8_multi` (`CPS=2`) and `gr_down_q8_q4_kernel` (`RPW=2, STREAM_W=true`, `<=4`-token chunked staging) cut `hc0/1` by `-37.7%`.
3. **Custom `gfx1101` Wave32 IQ Decode (`STRATA_WHITE_IQ=1`, `white_iq_q4.cuh`, `-14%` to `-44.6%` microbench):** RX 7800 XT (`30` WGPs, `4` SIMD32/WGP, `1536` VGPRs/SIMD) hits an exact WGP occupancy cliff at `144` VGPRs for `NT=256` (`5` blocks/WGP = `150 >= 128` at `T1`, zero tail wave; `>=145` VGPRs drops to `4` blocks/WGP = `120 < 128`). Locking `amdgpu_waves_per_eu(10, 16)` on GU (`127–142` VGPRs, `0` spills) with `readfirstlane` uniform SGPR base pointers, staged LDS IQ codebooks, intra-row dual-fetch `raw0+raw1`, and `cn==1` register fast path — plus 16-lane sub-warp pipelined DOWN (`68–83` VGPRs, `0` spills, `cn==1..4` register fast paths) — cut `IQ3_S/IQ3_S T6` `97.58 → 83.38 µs` (`-14.5%`) and `IQ1_M/IQ2_XXS T6` `87.16 → 69.35 µs` (`-20.4%`), 0-ULP exact across all 14 `--bench-q4` cases.
4. **9th-Route `Q8_0` Shared Expert Fusion (`STRATA_LFUSE=1` + `STRATA_MOE_SH9=1`, `-1.57 ms/round`):** Folding `ffn_{gate,up,down}_shexp` (`40/40` `Q8_0`) into `blockIdx.y == 0` of `white_q4_gu_fused_kernel<TG, true>` and `white_q4_down_kernel<TD, RB, true>` (plus `moe_sh9_q4.cuh` with `amdgpu_waves_per_eu(8, 16)` locking `177 <= 192` VGPRs for `Q4_K/Q5_K/Q6_K/Q8_0`, and `combine_k10_vec4_hits<GATED>`) eliminated `160` shared-expert launches/round (`IQ3_S T6: 116.76 → 82.28 µs/L`, `-29.5%`; `Q4_K/Q5_K T6: 162.69 → 145.67 µs/L`, `-10.5%`; 52/52 checks 0-ULP exact, `0` spills). `native_dense.cpp` skips `do_inplace` repacking on `ffn_*_shexp` so `down_shexp` stays standard `block_q8_0`.
5. **Multi-Aux Router (`STRATA_MMVF_ROWS=0`) + Fused Router/Hits-Plan/Doorbell (`STRATA_FUSE_HITS_PLAN=1`, `-0.61 ms/round` combined):** `STRATA_MMVF_ROWS=0` unlocks `bf16_f32_mmvf_multi_aux_cta_kernel` on `q4_lite` (fusing the shared-expert gate row into the router GEMV, helping both `iq3xxs` and `ap-q4kxl`). `route_and_hits_plan_publish_256x8_kernel` (`44` VGPRs, `0` spills) fuses `native_router_topk_logits` + `resident_hits_plan` + `doorbell_publish_res` into one launch using 2×32-bit LDS bitmasks (`O(1)` ascending order) and a direct posted `m_seq = ring_val` store from Warp 7 in parallel with plan build (eliminating `80` launches + `40` PCIe RMW stalls/round).

---

## 5. Prefill Roofline & Remaining Headroom (`3c46b15cf` → `cbb2c5f66`)

Active prefill FLOPs/token: `~6.4 GFLOP/tok` (half of Flash-Next). Practical ceiling on `white` (`44.3 TFLOPS` peak, `50–70%` MFU): **`3,460–4,840 ppts`**.
Current `cbb2c5f66` (`DFlash2-Agent hybrid-selq4`, `--prefill 8192`, PR `#8433` + `STRATA_DEQUANT_SIDE=1` + F3 `GDN_FUSE=1` + `DQ_FAST=1` + `-DSTRATA_HIP_DPP_SHFL=ON`) Live Hyprland Desktop (`linux-cachyos 7.3.9-1`, `app.slice`, `r=2048`):
- **`qwen4-iq3xxs`:** prefill **`3,596`** (`5.0K`), **`4,036`** (`13.2K`), **`4,101`** (`26.1K` long, **`241.2 tok/s`**, `3/3`, `+22.6%` vs RadixArk `196.7`); short **`235.9` code (new Desktop peak `261.0`) / `182.45` std med / `158.85` prose**, coding-agent panel **`253.5` med / `248.6` mean (`+24.3%`, tool calls `+69%`)**, `min_ram=42,206 MiB` (`76.6K` prior baseline: `4,030.7 ppts / 182.0 tok/s`; Max `256K` RadixArk baseline: `3,646 / 4,119 / 4,208 ppts`, `192.15` med / `235.1` code / `218.4` @ `26.1K`).
- **`qwen4-ap-q4kxl`:** prefill **`3,338`** (`5.0K`), **`3,830`** (`13.2K`), **`3,878`** (`26.1K` long, **`144.1 tok/s`**, `3/3`, `+11.6%` vs RadixArk `129.2`); short **`144.1` med (`+8.6%`) / `162.4` code (pk `171.5`) / `128.0` prose**, coding-agent panel **`168.2` med / `170.0` mean (`+18.9%`, tool calls `+61–63%`)**, `min_ram=35,363 MiB`.

**Completed levers:**
- **PR `#8433` + `--prefill 8192` + `STRATA_DEQUANT_SIDE=1`** (`c0a908a05` / `a173d0fdb`): lifted `76.6K` to `4,021–4,121 ppts` and cut VRAM cache borrow churn `3×`.
- **Item 1 (`3c46b15cf`):** custom `gfx1101` Wave32 IQ decode + 9th-route `Q8_0` shared expert fusion + `MMVF_ROWS=0` + `route_and_hits_plan_publish_256x8` (`T6` `18.26 → 16.34 ms`, Desktop HTTP `158.7 → 184.8` med / `202.1 → 224.9` code / pk `248.8`).
- **Phase F3 shared-engine ports (`a68b75d3b`, `36246e866`):** `-DSTRATA_HIP_DPP_SHFL=ON` (`#9520`) + `STRATA_GDN_FUSE=1` (`#9518`) + `STRATA_DQ_FAST=1` (`#9532`) + 5 stability fixes cut `T6` `16.34 → 15.73 ms` (`T8 25.12 → 24.98 ms`), lifted prefill `+2.3%..+2.5%`, and pushed zero-flag Max `256K` `ar_on()` to **`192.15` med / `235.1` code (pk `259.3`) / `168.7` prose** (`26.5K` **`4,208` ppts**, `26.1K` **`218.4` tps**, `3/3`).
- *(Evaluated & closed)* PR `#8397` (`STRATA_PATTN_SM60`): RDNA2-only non-WMMA fallback, bypassed on `gfx1101` by `STRATA_PA_FAST=1` gated WMMA prompt attention (`prefill.cpp:6038-6051`).
- *(Evaluated & kept opt-in)* PR `#9516` (`STRATA_GR_UP_HIP` / `STRATA_GR_DOWN_HIP`): `T6` `16.24 ms` vs existing `STRATA_GR_RDNA_Q8=1` `15.86 ms`; remains opt-in (`0`).

**Completed & remaining headroom (`ea0102443` → `cbb2c5f66`):**
1. **Max-mode (`r=256`) live verification (DONE `ea0102443`, 2026-12-12):** Confirmed `ar_on() + WHITE_IQ + MOE_SH9 + combine_multi_hits_gated` live (`0` fallbacks, `0/0 ms` pauses, `0` journal entries): `qwen4-iq3xxs` Max `256K` (`10,240/10,240` `100%` VRAM, `828 MiB` VRAM & `42.5 GiB` RAM free) hit **`189.65` med / `232.2` code (pk `256.3`) / `166.45` prose**, `26.1K` `4,028.7 ppts / 197.3 tok/s`, `76.6K` `4,060.2 ppts / 195.6 tok/s`; Max `1M` YaRN *(pre-`#8873` bench; `1M` now runs natively without YaRN via `a470d6db8`, `9,497` slots)* hit **`185.9` med / `235.1` code (pk `270.0`)**, `261.3K` `3,470.4 ppts / 115.8 tok/s` (`3/3` exact lowercase); `qwen4-ap-q4kxl` Max `256K` (partial-residency `MOE_SH9`) hit **`145.75` med / `168.05` code (pk `184.7`) / `128.75` prose**, `26.1K` `3,975.6 ppts / 147.4 tok/s`.
2. **Remaining dense decode buckets (`GDN` `3.91 ms` / `23.9%`, `hc0/1` `2.91 ms` / `17.8%`, `QSA` `2.31 ms` / `14.1%`):** now larger than fused `VRAM hits + shared` (`3.35 ms` / `20.5%`). Phase F3 (`a68b75d3b`, `36246e866`) trimmed `T6` `16.34 → 15.73 ms` via `-DSTRATA_HIP_DPP_SHFL=ON` (`#9520`) + `STRATA_GDN_FUSE=1` (`#9518`) + `STRATA_DQ_FAST=1` (`#9532`). **Option C (`2026-12-24`, `071d787bf`..`2bcf7ab42`) then attacked `hc0/1`, DFlash2, and repeated edits directly:**
   - **`#10787` (`STRATA_GR_RDNA_Q8_MODE=3`, `071d787bf`):** raw `Q8_0` `RW=4`/`UC=32` atomic-free `rdna_gr` (`0` HSACO spills across 80 kernels) cut `80L` `gr_parity --bench` `T1 -20.8%` / `T8 -54.0%` (`4.833 → 2.221 ms`), `--spec-follow` `T6 -0.41 ms` / `T8 -0.94 ms` (`256.5 → 263.4 tok/s`, `+2.7%`), and `qwen4-iq3xxs` Max `mean6 +2.47%` (`-35 MiB` VRAM).
   - **`#8854` (`f0d2379cf`):** cut `q4_lite` DFlash2 **`2.142 → 1.648 ms/rd` (`-23.1%`)** and lifted `qwen4-iq3xxs` Max `mean6 +4.54%` (`qwen4-ap-q4kxl` Max `med +2.93%`).
   - **`#11215` (`2bcf7ab42`):** `--lookup-edit` cut full-file repeated edits **`-11.46%` wall (`259.3 → 292.9 tok/s`, `+13.0%`, `98.6%` accept, `22/22` byte-exact, `-0.34%` on non-edit controls)**.
   - **Combined Option C zero-flag Max `256K` records (`final-20261224-*`):** `qwen4-iq3xxs` **`194.5` med / `256.8` code (pk `280.9`) / `182.05` prose**, `26.1K` `4,175 ppts / 221.5 tps` (`3/3`); `qwen4-ap-q4kxl` **`147.9` med / `134.45` prose**, `26.1K` `4,071 ppts / 146.7 tps` (`3/3`). Remaining untouched dense buckets are `GDN` (`3.91 ms`) and `QSA` (`2.31 ms`).
3. **`RLIMIT_MEMLOCK` `20.3 GiB` PLE Locking A/B (CLOSED NULL 2026-12-15, `121e95e46`):** Interleaved 8-arm Live Desktop A/B on `linux-cachyos 7.3.9-1` (`qwen4-iq3xxs` `U→L→L→U`, `qwen4-ap-q4kxl` `L→U→U→L`) verified full `VmLck=20.27 GiB` lock vs stock `8 MiB` unlocked and measured **`-0.21%`** (`187.35 → 186.95` med, `6/6` prompts `-0.16%..-0.27%`, paired `t=-15.06`) on `qwen4-iq3xxs` and **`+0.06%`** (`132.68 → 132.75` med, `t=+0.56`) on `qwen4-ap-q4kxl`, with `0` serving major faults unlocked (`RssFile` flat at `21.49 GB`) while costing `-20.7 GiB` of Desktop `MemAvailable` (`42.0 → 21.3 GiB` / `35.8 → 15.2 GiB`). Stock `8 MiB` `RLIMIT_MEMLOCK` stays untouched.
4. **Upstream `v0.2.32` candidates (`2026-12-15` sweep, all resolved — see [BACKLOG.md](BACKLOG.md)):** `#9531` (`STRATA_SELECT_F16=1/2` HIP) confirmed already in `qsa_select.cu` via `#8433` (closed); **`#8873`** (`a470d6db8`, native-1M `context_length` + `trained_context = 1048576`) ported & verified; **`#9686`** (`e9feb9b26`, `STRATA_HIP_MMVQ_IL=1`) ported, parity-verified (`0/104` non-PF spills), and A/B'd across all 4 profiles — kept **opt-in OFF** because `STRATA_HIP_FAST_DEC=1` (`rdna_q6k_mmvq`/`rdna_kq_mmvq`) already beats `native_mmvq_il` on `Q6_K` (`40/40` cells) and `Q4_K`/`Q5_K` `T>=4` (stock `sm_80` table regressed `qwen4-iq3xxs` `-3.1%` / `+0.77 ms/win` and `flash-iq3s` `-5.1%`; `kIlRows_1101` `IQ4_XS`+`Q3_K` opt-in table improves `T2` `-0.255 ms` / `+0.89%` prose and `Q3_K` `-31%..-48%`, flat at `T3..T6`; `STRATA_RDNA_KQ_ALL=1` regressed `-7.79%`; `STRATA_QIL=1` gave `0.00 ms`, reverted). Minor micro-lever noted: `rdna_kq_mmvq` `IQ4_XS` has a `1.7×` slowdown at `NC=2` (`61.8 vs 33.8 µs` on `2560×10240`).
5. **New Qwen4 weights & drafter `gfx1101` fit audit (`2026-12-15`, details in [BACKLOG.md](BACKLOG.md)):**
   - **`agentionai DFlash2-Agent-Q4_K_M` (`337 MB` GGUF — DONE & BAKED `hybrid-selq4`, `2026-12-15`):** Verified 81/81 tensor map (`cos 0.9974–1.0000`, `Q8_0` verbatim `0.0` err), added `--from-gguf` (`--q8_0`/`--hybrid`/`--q4_0` + `--q4_0-selector`) to `terminal/tools/dflash2_pack.py`. Interleaved 4-way Desktop A/B (`24` prompts/config per model) proved **`hybrid-selq4` (`393 MiB`, `+37 MiB`, `+0.052 ms/rd`)** beats `radix-q4`, `agent-q4`, and `agent-q8` on both models: `qwen4-ap-q4kxl` `+9.0%` std (`144.6`, ledger `144.1`), `+18.9%` agent (`170.0`), `+61–63%` tool calls, `+11.6%` @ `26.1K` (`144.1`); `qwen4-iq3xxs` `+24.3%` agent (`248.6`), `+68.7%` tool calls (`260–268`), `+3.8%` std code (pk `261.0`), `+22.6%` @ `26.1K` (`241.2`). Baked default on `profiles/qwen4-*.toml`.
   - **`agentionai Qwen4 Gyro-L-fast` (`15.01 GiB` — DEPLOYED & TUNED `2026-12-25`; full `Q8_0` `Gyro-L` `15.73 GiB` pruned after Option A head-to-head):**
     - Ported `agentionai/Strata v0.2.40-gyro1` (`d5693bd8a`: skip `blk.>=mtp_start` in `native_dense.cpp` + `iq_pack.py`, add `PTQ1_0..TQP7` `143..149` to `gguf/constants.py`, plus `strata::gguf_type_name` fix in `native_expert_parity --load-check`). Both `Gyro-L-fast` (`252/252` native tensors, `1,221.9 MiB` `Q4_K`/`Q5_K`/`Q6_K` dense, `output Q5_K`) and `Gyro-L` (`253/253`, `1,787.7 MiB` `Q8_0` dense, `output Q8_0`) packed directly with `native_experts.txt v5` (`40× 148/149`, `12.34 GiB`, `had_block=128`) and `0` `hipBLASLt` fallbacks (`42,658` launches using existing `gfx1101-q4lite-hipblaslt-100401.txt`).
     - **`STRATA_VERIFY_PROFILE=1` on `Gyro-L-fast` Max (`9,793/10,240 = 95.6%` VRAM, `99.9%` hit, `pcie_frac=0`):** `code` (`T=4.62`) `18.08 ms/win` / `prose` (`T=3.31`) `16.17 ms/win` — `VRAM hits` (`TQP6`/`TQP7`) `4.86 / 3.89 ms` (`~25%`), `hc0/1` `~3.2 ms`, dense `qkv/z/out/q` `3.41 ms`, `shared+quant` `1.36 / 1.31 ms` (`~8%`, sequential because `had_block=128` disables `MOE_SH9`), `head` (`Q5_K`) `0.97 ms`, doorbell/CPU wait `~0.47 ms`.
     - **Two real wins (`-21.5%` warm-up latency, `233 → 183 ms`, `1:15..8:24 → 1:11..8:19`):** (1) **`pcie_frac=0`** unlocks `STRATA_VERIFY_DEVICE_HITS=1` zero-wait path (`+6.1%` med / `+6.5%` mean over `CpuMoeMissPool auto=0.60`); (2) **`STRATA_SH_STREAM=1`** overlaps the `1.36 ms` `shared+quant` bucket with `VRAM hits` (`+1.7%..+2.2%`, `-4 ms` TTFT). Rejected: `STRATA_TQ_STAGE=1` (`-0.3%`, gfx1101 L0/L1 already caches the 4 KB trellis LUT; `147..149` use 16-bit `tq_lut_f16` outside `kTqType`), `STRATA_NO_SUB16_GU=1` (no-op on `exp_mode=8` `native_down_lds_kernel<149>`, `182 vs 183 ms` warm-up), and `ar100` `r=0 + kv_resident=4096` (only `10,135/10,240 = 99.0%`, 105 slots short of `ar_on()`, caused KV overflow `-10%` @ `26.1K`).
     - **Option A Head-to-Head (`reps=6` + `5K/13.2K/26.1K` + 6-case coding-agent tool-call suite, `pcie_frac=0 + SH_STREAM=1`):** `Gyro-L-fast` swept every panel — Max `161.3` vs `150.8` med (`+7.0%`), `26.1K` `174.2` vs `126.7` (`+37.5%`), agent `207.9` vs `201.7` mean; Desk-sim (`8,342` vs `7,600` slots) `164.9` vs `155.5` med (`+6.1%`), `26.1K` `147.0` vs `113.5` (`+29.5%`), agent `201.8` vs `186.4` mean (`+8.3%`, med `+11.7%`), identical tool-call / bug-fix accuracy. Final zero-flag `final-20261225-*` gates: **`Gyro-L-fast` Max `164.5` med / `187.7` code (pk `204.1`) / `176.6` @ `26.1K`**, **Desk-sim `164.1` med / `182.0` code (pk `195.6`) / `180.9` @ `26.1K`** (`41.1 GiB` RAM free, `0` fallbacks, `0/0 ms` pauses). Loser `Gyro-L` (`15.73 GiB` + `773 MiB` pack) pruned.
   - **Stage 2C `async_promo` on spilled `qwen4-ap-q4kxl`:** `STRATA_ADAPT_ZERO_STALL=1 + STRATA_ADAPT_PROMPT_WARM=1` (with `AF=2`) lifted `qwen4-ap-q4kxl` Max ABBA `code +4.90%` / `mean4 +2.87%` and pushed final zero-flag `final-20261225-qwen4-ap-q4kxl-max` to a new all-time record **`153.75` med (`+4.0%` over `147.9`) / `173.8` code (`+6.1%`) / `136.65` prose / `4,080` ppts @ `26.1K`** (`0/0 ms` pauses). `CpuMoeMissPool` stays dormant (`0` overhead) on `100%` VRAM `qwen4-iq3xxs` Max (`194.25` med) and measured `37.2 GB/s` (`51 us/expert`) on `qwen4-ap-q4kxl` (calibrating `0.15`, though explicit `0.25` stays slightly higher on `AF=2` median/hit rate).
   - **`ISTA-DASLab` K-builds (`Q3_K_XL` `18.77 GB` / `13.78 GiB` experts; `Q4_K_S` `20.92 GB` / `15.78 GiB` experts — skipped):** `Q3_K_XL` gets only `6/40` `h11p` prefill (`34/40` `hipBLASLt`) and `0/40` `MOE_SH9`, `Q4_K_S` gets `23/40` `h11p` and `2/40` `MOE_SH9`, `Q3_K`/`Q2_K` CPU misses fall back to scalar dots, `0` dense matrices are `Q3_K` (all `80/80` attn are `Q8_0`), and deployed `AP-Q4_K_XL` (`40/40` `h11p` + `40/40` `MOE_SH9`) is already lower-KL (`<0.015` Strata scale via Unsloth `UD-Q4_K_XL` anchor) while `IQ3_XXS` already holds `100%` Max VRAM and `84.59` on the same 3-bench suite.
