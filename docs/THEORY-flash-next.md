# `THEORY-flash-next.md` — Roofline, Live Profiles & Critical-Path Analysis for `Qwen3.8-Flash-Next` on `white` (`gfx1101`)

*Deep hardware roofline, GPU/CPU profiling, and rejected-experiments ledger for contributors. Looking to run a model instead? Start with [README.md](../README.md) or [REFERENCE.md](REFERENCE.md).*

Date: 2026-12-12 (updated post-Infra-Track `v0.2.37`–`v0.2.41`, 2026-12-25)  
Engine: `build/white-flash-next/strata-flash-next` (`flash_next` geometry; baseline captured at `37f519649` — `opt 0.1.77` defaults + `#8433` — followed by Phases F1–F5 in commits `3b8e681ce`..`319dbe053`)  
Geometry (`geometry.hpp` / `flash_next.hpp`): `48` layers (`12 × (3 GDN + 1 QSA)`), `n_embd=2560`, `hc=4`, `hc_lr=320`, `512` experts (`10` routed + `1` shared, `n_ff=640`, `24,576` total), `24Q/2KV` (`hd=256`, QSA top-k `2048`), `48` GDN value heads, `262,144` native context, `51 GiB` `Q8_0` PLE table (direct NVMe).

All live profiles below were captured logged-out on `white` (display manager stopped, `VRAM0=188 MiB`, `RAM avail=59.5 GiB`, `min_ttl_ms=0`, `0` GPU pauses, `0` kernel/oomd journal entries).

---

## 1. Measured Hardware Limits on `white`

| Subsystem | Metric | Measured |
|---|---|---:|
| RX 7800 XT (`gfx1101`, 60 CUs / 30 WGPs, Wave32) | Sustained GDDR6 read BW (256 MB) | **602 GB/s** (`685` L3-assisted) |
| RX 7800 XT (`gfx1101`) | Tuned FP16 / BF16 GEMM (`hipBLASLt 1.4.1`) | **43.85 / 44.27 TFLOPS** |
| PCIe Gen3 x16 | Host→Device pinned copy (full-duplex) | **14.0 GB/s** |
| Ryzen 7 5700X (`znver3`, 7 workers + host) | CPU AVX2 expert pool — `IQ3_S` / `UD-IQ4_XS` / `Gyro-L TQP` | **30.8–31.0 / 26.6 / 10.1 → 14.3 GB/s** *(F4.1 `+36.2%`)* |
| NVMe (`/`) | Cold arena sequential read / PLE direct read | **3.1 GiB/s** / **37K–45K rows/s** |

---

## 2. Exact Pack Byte Accounting & Quant Composition

| Component | `flash-ud-iq4xs` (Max `r=256`) | `flash-iq3s` (Max `r=256` / Desk `r=3072`) | `flash-gyro-l` (Desk `r=3072`) |
|---|---:|---:|---:|
| Dense weights + `Q8_0` HC (`0.63 GiB`) | `~4.15 GiB` (`2` `Q8_0` mats = `42.5 MiB`) | `~3.73 GiB` (`0` packed `Q8_0` mats) | `~3.9 GiB` (**`84` `Q8_0` mats = `1,912.5 MiB`**) |
| Output LM head | `Q6_K` (`521 MiB`) | `Q6_K` (`521 MiB`) | `Q8_0` (`644 MiB`) |
| Routed experts (`24,576` blobs) | **`56.24 GiB`** (`2.46 MB` avg, `2.87 MB` max) | **`46.84 GiB`** (`2.05 MB` avg, `2.66 MB` max) | **`45.12 GiB`** (`1.92 MB` avg, `2.23 MB` max) |
| Baseline VRAM expert cache | **`4,127` slots** (`9.46 GiB`, `77.4%` hit) | **`4,937` Max** (`9.40 GiB`, `79.1%`) / `3,697` Desk | **`3,361` slots** (`6.18 GiB`, `87.2%` hit) |
| Pinned RAM expert tier | `47.50 GiB` budget (`0` decode file reads) | `46.84 GiB` Max / `40.50 GiB` Desk (`0` file reads) | `40.50 GiB` budget (`0` decode file reads) |
| DFlash2 drafter (`q4_0-selq4`, `106,299` vocab) | `626 MiB` (`212.9 MiB` `Q6_K` head) | `626 MiB` (`212.9 MiB` `Q6_K` head) | `688 MiB` (`275.7 MiB` `Q8_0` head) |
| `Q8_0` PLE table (direct NVMe) | `51 GiB` (`320M` rows, `0` VRAM) | `51 GiB` (`0` VRAM) | `51 GiB` (`0` VRAM) |
| KV cache (`--kv int8`, `256K`) | `20,480` VRAM + `3.09 GiB` RAM | **`20,480` Max (F5, `5,223` VRAM slots; was `65,536` / `4,879` slots)** / `20,480` Desk + `3.09 GiB` RAM | `20,480` VRAM + `3.09 GiB` RAM |
| Shared experts (`48/48` layers, `2560×640`, verified GGUF audit) | `47× Q6_K` + `1× Q8_0` gate/up; `48× Q8_0` down | **`0/48` `Q8_0` gate/up** (`16 Q4_K / 15 IQ4_XS / 13 Q6_K / 4 Q5_K` gate; `14/13/13/8` up); `47× IQ4_NL` + `1× Q8_0` down | **`48/48` `Q8_0`** (gate/up/down) |

### Expert Quant Composition & Kernel Resolution Status (`native_experts.txt` + Phases F1–F5)
- **`flash-ud-iq4xs` (`48` layers):**
  - Gate/Up: `28× IQ3_XXS (18)`, `17× IQ4_XS (23)`, `3× IQ2_S (22)`.
  - Down: **`33× Q5_0 (6)`**, `13× IQ4_NL (20)`, `2× Q2_0 (42)`.
  - **Decode status (resolved F4.2 `87b2f35f6` + F4.3a `ca9dda3cf`):** `Q5_0 (6)` added to GPU `native_down_lds_kernel` (`row_dot_40_sub8`, `163` VGPRs, `0` spills) AND covered on Ryzen CPU by 0-ULP multi-token AVX2 `q50_256_down_rows` (`K=1..6`, `STRATA_Q50_256_MIN=2`, `+1.25` code / `+0.45` prose), plus `iq4nl_rows` extended to `nt=5,6`. `MOE_SH9` does not apply (`47/48` `gate/up_shexp` are `Q6_K`, only `1/48` `Q8_0`).
  - **Prefill (resolved F3.1 `a68b75d3b`):** `48/48` layers run fused WMMA (`>=10,240` tok) / staged fused (`<10,240` tok); `STRATA_DQ_FAST=1` (`#9532`) + `STRATA_GDN_FUSE=1` (`#9518`) lifted `5K/13K` prefill `+4.2% / +2.5%`.
- **`flash-iq3s` (`48` layers):**
  - Gate/Up: `20× IQ2_S (22)`, `17× IQ3_XXS (18)`, `10× IQ3_S (21)`, `1× IQ4_XS (23)`.
  - Down: **`39× IQ4_NL (20)`**, `9× Q2_0 (42)`.
  - **Decode status (resolved F4.3a `ca9dda3cf` + F4.3b + F5 `319dbe053`):** `iq4nl_rows` extended to `nt=5,6`; `kv_resident = 20480` (`+344` VRAM slots `4,879 → 5,223`) + `STRATA_FETCH_BLOCKS=16` lifted Max decode to `77.8` med / `91.2` code / `76.6K` `48.0` tps (`0/0 ms` pauses). `white_iq_flash` + `MOE_SH9` proved negative/inapplicable (`0/48` `Q8_0` shared experts and `VRAM hits` `5.58 ms` is hidden inside `26.85 ms` CPU pool; reverted).
  - **Prefill (resolved F1 `3b8e681ce` + F3 `a68b75d3b`/`36246e866`):** `48/48` layers run fused WMMA (`>=8,192` tok) / staged fused (`<8,192` tok); calibrated the `2` missing `T=64 N=64 K=320` warmup rows (`0` `hipBLASLt` fallbacks).
- **`flash-gyro-l` (`48` layers, Hadamard-folded `TQ3_0`):**
  - Gate/Up & Down: `8× TQP5 (147)`, `24× TQP6 (148)`, `16× TQP7 (149)`.
  - **Decode status (resolved F2 `e67d64b57` + F4.1 `22e4e76b0` + F4.2 `87b2f35f6`):**
    - CPU pool: replaced `256 KiB` LUT with 8 KiB L1d `tq_pair_table()` + zero-stack AVX2 (`10.5 → 14.3 GB/s`, `+36.2%`) and rebalanced `pcie_frac = 0.65 → 0.48` with `STRATA_FETCH_BLOCKS=16`.
    - GPU decode: added `swiglu_hadamard128_q8_1_entries_kernel` (`14` VGPRs, `0` spills, 3→1 launch, eliminates 4 HBM passes/call), extended `native_down_lds_kernel` (`144–148` VGPRs, `0` spills) and `native_down_multi_kernel` sub8 (`129–135` VGPRs, `0` spills) to `TQP5/6/7`. Total Desk-sim gain: **`40.6 → 47.45–48.3` med (`+16.9%..+19.0%`) / `46.3 → 57.45–58.45` code (pk `60.4`, `+24.1%..+26.2%`)**.
  - **Prefill (resolved F1 `3b8e681ce`):** `48/48` layers still use FP16 dequant + `hipBLASLt` (`113,255` launches on full Desk-sim gate), now with **`0` fallbacks** (`2` missing warmup shapes calibrated).

---

## 3. Live `STRATA_VERIFY_PROFILE=1` Stage Breakdown (`T1/T2/T4/T6`, Baseline `37f519649`)

Captured with `--cycle 1,2,4,6`, `STRATA_VERIFY_PROFILE=1`, `STRATA_DF2_TIMING=1`, `STRATA_DF2_PROFILE=1`, `STRATA_ROUTE_STATS=1` (`256` tokens, greedy LRU-cache code prompt):

### `T6` Stage Breakdown (`36 GDN + 12 QSA`, ms/round)

| Stage Bucket (`T6`, ms) | `flash-ud-iq4xs` (Max `r=256`, `pcie=0.25`) | `flash-iq3s` (Max `r=256`, `pcie=0.25`) | `flash-gyro-l` (Desk-sim `r=3072`, `pcie=0.65`, `Q8_PACKED=0`) |
|---|---:|---:|---:|
| **`GDN` dense** (`qkv+conv+ab+z+rec+out`) | `6.11` (`qkv 2.73`, `out 1.40`) | `6.06` (`qkv 2.84`, `out 1.25`) | **`6.93`** (`qkv 3.65`, `out 1.35`) |
| **`QSA` dense** (`kv+nr`, `sc+tk`, `attn`, `out`, ...) | `2.46` (`attn 0.55`, `kv+nr 0.56`) | `2.45` (`attn 0.54`, `kv+nr 0.54`) | `2.68` (`attn 0.54`, `sc+tk 0.45`) |
| **`hc0 + hc1`** (down + up + norm) | **`5.12`** (`hc0 2.37`, `hc1 2.17`) | **`5.04`** (`hc0 2.32`, `hc1 2.14`) | **`4.97`** (`hc0 2.20`, `hc1 2.19`) |
| **`router` + `router+plan`** | **`3.04`** (`1.50 + 1.54`) | **`3.02`** (`1.50 + 1.52`) | **`2.96`** (`1.48 + 1.48`) |
| **`shared+quant`** (`48/48` sep launches) | `1.88` | `1.91` | `2.17` |
| **`VRAM hits`** | **`6.62`** | **`5.98`** | **`10.66`** |
| **`PCIe grp`** | `1.44` | `1.58` | **`3.71`** |
| **`copy+combine`** | `1.23` | `1.22` | `1.06` |
| **`head`** (LM head) | `1.01` (`Q6_K`) | `1.03` (`Q6_K`) | `1.36` (`Q8_0`) |
| **`waitA`** (plan ready) | `0.52` | `0.51` | `0.52` |
| **`waitB`** (**includes `fetch_blobs` over PCIe!**) | **`30.16`** (**43.7%**) | **`20.40`** (**38.5%**) | **`57.19`** (**57.1%**) |
| **`waitCPU`** (residual CPU tail after `PCIe grp`) | **`9.26`** (13.4%) | `3.61` (6.8%) | `5.42` (5.4%) |
| `(gap)` | `0.15` | `0.15` | `0.55` |
| **Total profiled GPU verify (`T1 / T2 / T4 / T6`)** | `30.01 / 32.80 / 50.10 /` **`69.00 ms`** | `23.48 / 29.85 / 40.36 /` **`52.95 ms`** | `46.14 / 47.55 / 75.61 /` **`100.18 ms`** |

### DFlash2 Draft Pass Breakdown (`STRATA_DF2_PROFILE=1` / graphed `STRATA_DF2_TIMING=1`)
- **Graphed GPU draft time (baseline):** **`1.849 ms`** (`ud`), **`1.845 ms`** (`iq3s`), **`2.001 ms`** (`gyro-l`).
- **Ungraphed per-stage (`2.24–2.38 ms`):** `native_mmvq` (draft head): `0.412 ms` (`Q6_K` `ud`/`iq3s`) / `0.569 ms` (`Q8_0` `gyro-l`), `gemm:gp`: `0.314–0.318 ms`, `df2_attention`: `0.180–0.183 ms`, `gemm:mlp.down_proj`: `0.170–0.174 ms`, `gemm:qp`: `0.159–0.163 ms`, `gemm:o_proj`: `0.134–0.136 ms`, `gemm:kp`: `0.119–0.121 ms`.
- **Option C `#8854` HIP DFlash2 update (`2026-12-24`):** Baking `STRATA_DF2_ATTN_V5_F16KV=1` (with `gfx1101` native `v_dot2_f32_f16`), `STRATA_DF2_CTX_FUSE=1`, and `STRATA_DF2_Q4_FAST=1` cut profiled `flash-iq3s` DFlash2 from **`2.470 → 2.296 ms/rd` (`-7.0%`)** and saved **`24 MiB` drafter VRAM (`+10` expert cache slots `5,163 → 5,173`)**, lifting unprofiled Max decode `+1.12%` med / `+1.82%` prose (pk `102.7`). `STRATA_DF2_HEAD_RDNA=1` regressed `+0.128 ms/rd` (kept OFF).

---

## 4. The Hybrid Critical-Path Model (Why Each Lever Matters)

From the graphed baseline runs (`--stats`, `0` profiling overhead, subtracting one-time CLI graph capture):

| Model (Graphed Code Baseline) | `net` Decode | `net ms/rd` | `ring` (host waits for GPU) | `pool` (CPU expert work) | `df2` wall / GPU | Residual |
|---|---:|---:|---:|---:|---:|---:|
| **`flash-ud-iq4xs`** (Max `r=256`, `pcie=0.25`) | `68.00 tok/s` | `53.78 ms` | **`15.15 ms`** | **`34.49 ms`** (`26.6 GB/s`) | `2.66 / 1.85 ms` | `1.48 ms` |
| **`flash-iq3s`** (Max `r=256`, `pcie=0.25`) | `85.48 tok/s` | `42.18 ms` | **`15.00 ms`** | **`23.25 ms`** (`30.4 GB/s`) | `2.60 / 1.85 ms` | `1.33 ms` |
| **`flash-gyro-l`** (Desk `r=3072`, `pcie=0.65`) | `47.15 tok/s` | `86.18 ms` | **`31.14 ms`** | **`50.06 ms`** (`9.8 GB/s`) | `2.70 / 2.00 ms` | `2.28 ms` |

Every layer splits cleanly into **two strictly serial phases**:

```text
T_layer = T_serial_GPU  +  max( T_GPU_MoE_and_PCIe , T_CPU_pool )
          └─ CPU idle ─┘   └────────── overlapped after m_flagA_ ──────────┘
```

1. **`T_serial_GPU` (`~15.0 ms/rd` avg on `ud`/`iq3s`, `~15.5 ms/rd` on `gyro-l`, plus `~2.2–2.7 ms` DFlash2 + `~1.0–1.4 ms` LM head):**
   - Runs **100% serially while the CPU pool sits idle** (`combine` + `hc1` + `hc0` + `GDN`/`QSA` + `router` + `doorbell`).
   - Every `1 ms` shaved here is a direct `1:1` wall-clock gain across **all 3 models**.
   - Key levers *(baseline hypotheses → F1–F5 outcome)*: `STRATA_Q8_INPLACE=1` helped `flash-ud-iq4xs` (`2` large `Q8_0` mats, `+2.45` med, kept per-profile) but **regressed `flash-gyro-l` by `-17%`** (`84` `Q8_0` mats, `min_out=640`, kept `0` in `white_defaults.hpp`); `STRATA_FUSE_WAIT/HITS=1`, partial-residency `STRATA_LFUSE=1` + gated `hits_in_combine`, `STRATA_ONE_TOKEN_COMMIT=1`, `STRATA_ATTN_V3=1`, `STRATA_SELECT_LONG=1`, `STRATA_FUSE_DENSE_MMVQ=1`, `STRATA_DEQUANT_SIDE=1`, and upstream **`#9520`** (`-DSTRATA_HIP_DPP_SHFL=ON`) all shipped; upstream **`#9516`** (`GR_UP_HIP`/`GR_DOWN_HIP`) lost to existing `STRATA_GR_RDNA_Q8=1` (`76.85 vs 77.65` med) and stayed opt-in.
2. **The Overlapped MoE Phase — `max(T_GPU_MoE_and_PCIe, T_CPU_pool)`:**
   - **Pre-F2 hypothesis vs F2/F4 empirical reality:** Attempting to overlap `fetch_blobs` on a second HIP stream (`fetch_cs_`, `STRATA_FETCH_OVERLAP=1/2`) passed 0-ULP parity (`memcmp == 0`), but HIP cross-stream graph fork/join events hurt `flash-iq3s` (`77.35 → 65.2`, `1/109 ms` pause) and `flash-ud-iq4xs` (`59.5 → 59.0`). The true win came from **zero cross-stream events + throttling `fetch_blobs_kernel` from `384 → 16` blocks (`STRATA_FETCH_BLOCKS=16`)** (eliminating PCIe/DDR4 contention with the Ryzen CPU pool and eliminating all GPU pauses across all 3 models), combined with lifting `flash-gyro-l`'s CPU TQP pool `+36.2%` (`10.5 → 14.3 GB/s`) via an 8 KiB L1d `tq_pair_table()` so `pcie_frac` could rebalance from `0.65 → 0.48`.

---

## 5. Live Diagnostic Probe Results (Zero Source Edits, 15 Runs, `0` Pauses, `0` Journal Errors)

Captured on the greedy LRU-cache code prompt (`256` tok, subtracting one-time CLI window-graph capture `cap_ms` for steady-state `net` numbers):

| Run | Profile | Key Knobs vs Baseline | Raw `tok/s` | **Net `tok/s`** | **Net `ms/rd`** | `t/rd` (`acc%`) | VRAM Slots (`hit%`) | `df2` GPU / Wall | `ring` / `pool` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `ud-fast-base` | `flash-ud-iq4xs` | Baseline (`37f519649`, `Q8_PACKED=1`, `dc=0.7`) | `64.45` | `68.00` | `53.78` | `3.66` (`87.3%`) | `4,127` (`77.4%`) | `1.85 / 2.66` | `15.15 / 34.49` |
| **`ud-p3-nodf2q4`** | `flash-ud-iq4xs` | **`Q8_INPLACE=1` + exact bundle (`DF2_HEAD_Q4=0`)** | **`67.21`** | **`70.08` (+3.1%)** | **`52.94`** | `3.77` (`91.8%`) | **`4,147`** (`77.8%`) | `2.15 /` **`2.17`** | **`14.86`** / `34.52` |
| `ud-p2-clean` | `flash-ud-iq4xs` | Same + `DF2_HEAD_Q4=1` *(REJECT)* | `64.03` | `66.11` | `50.96` | `3.37` (`84.9%`) | `4,147` (`77.8%`) | `2.21 / 2.23` | `14.60 / 32.46` |
| `ud-fast-bundle` | `flash-ud-iq4xs` | Same + `DF2_HEAD_Q4=1` + `DF2_GEMM_WMMA=1` *(REJECT)* | `58.12` | `70.47` | `54.22` | `3.90` (`89.8%`) | `4,147` (`77.8%`) | `2.52 / 2.55` | `15.01 / 35.05` |
| `ud-p2-dc05` | `flash-ud-iq4xs` | `p2-clean` + `--draft-conf 0.50` *(test w/o DF2_Q4)* | `53.32` | `68.34` | `59.46` | **`4.10`** (`81.2%`) | `4,147` (`77.0%`) | `2.21 / 2.23` | `15.46 / 40.43` |
| `ud-p2-pciebal` | `flash-ud-iq4xs` | `p2-clean` + `STRATA_PCIE_BALANCE=1` | `60.19` | `68.58` | `55.71` | `3.90` (`89.0%`) | `4,147` (`77.8%`) | `2.21 / 2.24` | `15.10 / 36.83` |
| `iq3s-fast-base` | `flash-iq3s` | Baseline (`37f519649`, `dc=0.7`) | `81.64` | `85.48` | `42.18` | `3.61` (`84.5%`) | `4,937` (`79.1%`) | `1.85 / 2.60` | `15.00 / 23.25` |
| **`iq3s-p3-nodf2q4`** | `flash-iq3s` | **Exact bundle (`DF2_HEAD_Q4=0`, same `t/rd=3.61`)** | `79.29` | **`87.54` (+2.4%)** | **`41.19` (-0.99)** | `3.61` (`85.6%`) | `4,937` (`79.1%`) | `2.15 /` **`2.17`** | **`14.72 / 23.02`** |
| **`iq3s-p2-mmvf0`** | `flash-iq3s` | `p2-clean` + `STRATA_MMVF_ROWS=0` *(test w/o DF2_Q4)* | **`83.67`** | **`88.39` (+3.4%)** | `42.59` | `3.76` (`83.9%`) | `4,937` (`79.3%`) | `2.20 / 2.22` | `15.02 / 24.04` |
| **`iq3s-p2-dc05`** | `flash-iq3s` | `p2-clean` + `--draft-conf 0.50` *(test w/o DF2_Q4)* | `75.62` | **`89.74` (+5.0%)** | `44.57` | **`4.00`** (`81.4%`) | `4,937` (`80.0%`) | `2.20 / 2.22` | `15.44 / 25.63` |
| `gyro-fast-base` | `flash-gyro-l` | Baseline (`Q8_PACKED=0`, `pcie=0.65`, `dc=0.7`) | `45.71` | `47.15` | `86.18` | `4.08` (`84.7%`) | `3,361` (`87.2%`) | `2.00 / 2.70` | `31.14 / 50.06` |
| **`gyro-fast-bundle`** | `flash-gyro-l` | **`Q8_INPLACE=1` (84 mats, `1,912.5 MiB` `+0 VRAM`)** | `43.35` | `47.35` | **`81.92` (-4.9%)** | `3.88` (`84.8%`) | `3,361` (`87.3%`) | `2.52 / 2.54` | `32.38 /` **`44.75`** |
| `gyro-p2-p045` | `flash-gyro-l` | `p2-clean` + `--pcie-frac 0.45` *(REJECT)* | `43.04` | `43.52` | `86.51` | `3.84` (`81.4%`) | `3,361` (**`82.1%`**) | `2.18 / 2.21` | `15.44 /` **`67.32`** |
| `gyro-p3-tqpfast` | `flash-gyro-l` | `nodf2q4` + `STRATA_TQP_AVX2_FAST=1` *(REJECT)* | `38.67` | `41.51` | `84.49` | `3.53` (`81.9%`) | `3,361` (`87.0%`) | `2.29 / 2.31` | `19.47 /` **`60.96`** (`7.3 GB/s`) |

### Four Proven Rejections on `flash_next` (Do NOT Port from `q4_lite`)
1. **`STRATA_DF2_HEAD_Q4=1`:** Requantizing Flash-Next's `106,299 × 2560` draft head to `Q4_0` is slower on `gfx1101` (`+0.35 ms` GPU vs `Q6_K`/`Q8_0`), drops draft acceptance `-2.4%..-4.5%` (`t/rd` `-0.26..-0.30`), and `generate.cpp` doesn't credit its saved `67–129 MiB` to `--expert-cache auto`. Keep **`0`**.
2. **`STRATA_DF2_GEMM_WMMA=1`:** Regresses Flash-Next DFlash2 by an additional `+0.31 ms/rd` (`2.20 → 2.52 ms`) vs existing `STRATA_DFLASH_WMMA=1`. Keep **`0`**.
3. **`STRATA_TQP_AVX2_FAST=1`:** Drops `flash-gyro-l` CPU pool bandwidth **`10.4 → 7.3 GB/s` (`-30%`)** on `white`'s Ryzen 7 5700X (`znver3`). Keep **`0`**.
4. **Lowering `flash-gyro-l` `--pcie-frac` below `0.65` (`0.45`) *before* F4.1:** Starved `ADAPT_FETCH=2` admission (`hit%` `87.4% → 82.1%`) when the CPU TQP pool only ran at `10.1 GB/s`. *(Update after Phase F4.1: once the 8 KiB L1d `tq_pair_table()` AVX2 speedup lifted the CPU TQP pool `+36.2%` to `14.3 GB/s` and `STRATA_FETCH_BLOCKS=16` throttled PCIe contention, the new sharp optimum moved to **`pcie_frac = 0.48`**, jumping `flash-gyro-l` from `43.15 → 47.4–48.3` med / `47.3 → 57.5–58.5` code!)*

---

## 6. Post-F5 Empirical Roofline, HSACO Audit & Rejected-Experiments Ledger (2026-12-12)

### 6.1 Serve-Mode `STRATA_VERIFY_PROFILE=1 STRATA_DECODE_TIMING=1` Breakdown (`flash-iq3s` Max, `short[0 code]`, `prof_iq3s_real`)
Captured across `115` decode windows (`avg T = 5.23`, `4.45 tok/window`, `48.83 ms/window` profiled = `adapt wait 0.01 + verify 46.60 [GPU-reach wait 17.57 + per-layer host 27.71 (plan 0.29, actq 0.20, jobs 0.03, CPU 26.85) + stage 0.33] + commit/emit 0.04 + draft 2.18`; per layer-window: `CPU 8.43` distinct / `9.22` entries, `VRAM hits 39.10`, `PCIe 2.31`, `0.4` swaps/win):

| GPU Stage (`ms/window`, `120` profiled windows) | `36` GDN Layers | `12` QSA Layers | Combined (`48L`) | Role on Critical Path |
|---|---:|---:|---:|---|
| `hc0` (`norm + down + up`) | `0.41 + 0.83 + 0.82 = 2.06` | `0.03 + 0.28 + 0.27 = 0.58` | **`2.64`** | Serial (`GPU-reach wait`; includes `gpu_stamp` overhead) |
| `hc1` (`norm + down + up`) | `0.09 + 0.74 + 0.80 = 1.63` | `0.03 + 0.24 + 0.26 = 0.53` | **`2.16`** | Serial (`GPU-reach wait`) |
| `q8+qkv/q-idx` + `conv/ab/z/rec` / `QSA attn` | `2.84 + 1.74 = 4.58` | `1.87` | **`6.45`** | Serial (`GPU-reach wait`) |
| `out-proj` | `1.22` | `0.45` | **`1.67`** | Serial (`GPU-reach wait`) |
| `router (proj+topk)` + `plan+bell` | `1.07 + 0.43 = 1.50` | `0.35 + 0.14 = 0.49` | **`1.99`** | Serial (`GPU-reach wait`) |
| `shared+quant` *(serialized only when `prof_on_=1`)* | `1.12` | `0.36` | **`1.48`** | Overlapped on `sh_cs_` when unprofiled |
| `copy+combine` + `head` + `(gap)` | `0.92 + 1.02 + 0.11 = 2.05` | `0.29 + 0.04 = 0.33` | **`2.38`** | Serial (`GPU-reach wait`) |
| **`VRAM hits`** | `4.13` | `1.45` | **`5.58`** | **Hidden inside `27.71 ms` CPU+PCIe wall** |
| **`waitA` + `waitB` + `PCIe grp` + `waitCPU`** | `0.39 + 13.65 + 1.11 + 3.12` | `0.13 + 3.61 + 0.31 + 0.53` | **`22.85`** | **DDR4 bandwidth wall (`~31 GB/s` CPU + PCIe)** |
| **Total GPU verify** | `35.12` | `12.09` | **`47.21 ms`** | — |

**Roofline implications proven by this table:**
1. **`VRAM hits` (`5.58 ms`) cannot move wall-clock time on `flash-iq3s` or `flash-ud-iq4xs`:** `VRAM hits` finishes `21 ms` before CPU+PCIe (`waitB 17.26 ms + PCIe grp 1.42 ms + waitCPU 3.65 ms` matching `CPU pool 26.85 ms` at `30.8 GB/s` DDR4 peak). Cutting `VRAM hits` to `0 ms` only shifts time into `waitB`.
2. **`MOE_SH9` (`Q8_0` shared expert fusion) cannot activate on `flash-iq3s` or `flash-ud-iq4xs`:** Their `ffn_*_shexp` tensors are `0/48` and `1/48` `Q8_0` respectively (only `flash-gyro-l` has `48/48` `Q8_0` shared experts, with `had_block=128` TQP routed experts).
3. **`hc0/hc1` ISA check (`llvm-objdump -d` on `rdna_gr.cu.o` / `fused_gr.cu.o`):** Both `rdna_gr_up<6,true,false,true,4>` (`93` VGPRs, `0` spills, `5,476 B` LDS) and `gr_down_q8_fast_kernel<6,4,true>` (`175` VGPRs, `0` spills, `15,552 B` LDS) already emit hardware-unaligned `global_load_b64`/`b32`/`d16_b16` instructions cleanly; existing `STRATA_GR_RDNA_Q8=1` beat both `#9516` (`GR_DOWN_HIP=2 + GR_UP_HIP=2`: `76.85 vs 77.65`) and `GR_Q32_G=2` (`75.45 vs 77.65`).

### 6.2 Shipped Phase F4 Kernel HSACO Audit (`white-flash-next`, ROCm `7.14.1`)
| Kernel / Symbol | File | Target Models | VGPRs | Spills | Parity |
|---|---|---|---:|---:|---|
| `swiglu_hadamard128_q8_1_entries_kernel` | `engine/src/kernels/cuda/iq_kernels.cu` | `flash-gyro-l` (`48/48L`, 3→1 launch) | `14` | **`0`** | 0-ULP exact (`native_grouped_parity`) |
| `native_down_lds_kernel<6>` (`Q5_0`, `STRATA_DOWN_LDS_EXT=1`) | `engine/src/kernels/cuda/iq_kernels.cu` | `flash-ud-iq4xs` (`33/48L`) | `163` | **`0`** | 0-ULP exact |
| `native_down_lds_kernel<147/148/149>` (`TQP5/6/7`) | `engine/src/kernels/cuda/iq_kernels.cu` | `flash-gyro-l` (`48/48L` VRAM hits) | `144–148` | **`0`** | 0-ULP exact (`had_block=128 + d_signs`) |
| `native_down_multi_kernel<147/148/149>` (8-lane sub8 LDS) | `engine/src/kernels/cuda/iq_kernels.cu` | `flash-gyro-l` (`48/48L` PCIe grp) | `129–135` | **`0`** | 0-ULP exact |
| `tq_pair_table()` + zero-stack AVX2 (`STRATA_TQP_L1=1`) | `engine/src/kernels/cpu/tq_avx2.cpp` | `flash-gyro-l` CPU pool (`+36.2%` BW) | CPU | N/A | 0-ULP exact (`tqp_cpu_test`: `0` failures) |
| `q5_0_dot_nt` / `q50_256_down_rows` (`STRATA_Q50_256_MIN=2`) | `engine/src/kernels/cpu/kq_dots_avx2.cpp`, `kq_avx2.cpp` | `flash-ud-iq4xs` CPU pool (`33/48L`) | CPU | N/A | 0-ULP self-test + `native_expert_parity` |
| `iq4nl_rows` (`nt=5,6` single-pass + row prefetch) | `engine/src/kernels/cpu/iq_avx2_rows.inl` | `flash-iq3s` (`39/48L`), `ud` (`13/48L`) | CPU | N/A | 0-ULP exact (`iq_avx2_parity`) |

### 6.3 Complete Rejected-Experiments Ledger (Do NOT Repeat on `flash_next`)
| Experiment | Model(s) Tested | Measured Outcome | Why Rejected |
|---|---|---|---|
| `STRATA_DF2_HEAD_Q4=1` / `STRATA_DF2_GEMM_WMMA=1` | `ud`, `iq3s`, `gyro-l` | `+0.35 / +0.31 ms` GPU, `-2.4%..-4.5%` draft accept | Slower than `Q6_K`/`Q8_0` head on `gfx1101` + uncredited VRAM |
| `STRATA_TQP_AVX2_FAST=1` | `flash-gyro-l` | `10.4 → 7.3 GB/s` (`-30%`) | Regresses Zen 3 CPU pool (`STRATA_TQP_L1=1` replaced it at `14.3 GB/s`) |
| `STRATA_Q8_INPLACE=1` globally on `flash_next` | `flash-gyro-l` | `40.6 → 33.7` med (`-17%`) | Hurts Gyro-L's `84` `Q8_0` mats (`min_out=640`); kept `=1` only on `flash-ud-iq4xs*.toml` |
| `STRATA_FETCH_OVERLAP=1 / 2` (`fetch_cs_` side stream) | `iq3s`, `ud`, `gyro-l` | `iq3s 77.35 → 65.2` (`1/109 ms` pause); `gyro-l` `1/214 ms` pause | HIP graph cross-stream sync overhead; replaced by `STRATA_FETCH_BLOCKS=16` (`0/0 ms`) |
| `fetch_blobs_kernel` per-blob outer loop (`for k=0..nb`) | `flash-iq3s` | `93.9 → 65.1` tok/s | PCIe burst thrashing at `b=384`; restored `total = nb * per` + `if (nb<=0) return;` |
| `#9516` `STRATA_GR_DOWN_HIP=2` + `STRATA_GR_UP_HIP=2` | `iq3s`, `qwen4` | `iq3s 77.65 → 76.85`; `qwen4 T6 15.86 → 16.24 ms` | Existing `STRATA_GR_RDNA_Q8=1` (`rdna_gr_up_q8_multi`) is faster; kept opt-in (`0`) |
| `STRATA_GR_RDNA_Q8=0` + `STRATA_GR_Q32_G=2` | `flash-iq3s` | `77.65 → 75.45` med (`76.35 → 72.0` prose) | FP32 `gr_up_q8_q32` slower than Wave32 `v_dot2_f32_f16` `rdna_gr_up` |
| `white_tqp_gu_had128_kernel` (`0` spills, `76–78` VGPRs) | `flash-gyro-l` | `48.3 → 45.6` med | Only `5` x-blocks/group starved RX 7800 XT's `60` CUs; reverted |
| `native_gu_multi_kernel<147..149>` `row_dot_160_sub8` | `flash-gyro-l` | `48.25 → 46.8` med | Hit `256` VGPRs + `52–60 B` scratch spills; reverted |
| `flash-gyro-l` `pcie_frac` sweep (`0.45/0.54/0.58/0.62/0.65`) | `flash-gyro-l` | `0.54→46.9`, `0.58→46.45`, `0.62→45.45`, `0.65→44.25` | **`0.48`** is the sharp post-F4.1 optimum (`47.45–48.3` med / `57.45–58.45` code) |
| `flash-iq3s` `pcie_frac` sweep (`0.20 / 0.25 / 0.30`) | `flash-iq3s` | `0.20→74.9`, **`0.25→78.0`**, `0.30→77.05` | **`0.25`** stays sharp optimum |
| `q50_256_down_rows` `STRATA_Q50_256_MIN=1` vs `2` | `flash-ud-iq4xs` | `MIN=1`: `70.9 / 57.35` vs **`MIN=2`: `71.5 / 57.6`** | Singleton `nt=1` prefers ggml scalar path; kept default `MIN=2` |
| `white_iq_flash.cuh` (`STRATA_WHITE_IQ=1` + `MOE_SH9`) | `flash-iq3s` | v1 `256` VGPRs/spills (`+11%` slow); v2 `0` spills (`77.3 vs 77.65` med) | `VRAM hits` (`5.58 ms`) hidden inside `26.85 ms` CPU pool; `0/48` `Q8_0` `shexp`; reverted |
| `STRATA_ADAPT_OVERLAP=1` | `flash-ud-iq4xs` | `60.0 → 45.3` med (VRAM hit `78% → 65%`) | Severe hit-rate & throughput collapse |
| `STRATA_MMVF_ROWS=0` on `flash_next` | `ud`, `iq3s` | `ud` `code 72.45 → 71.9`, `prose 58.2 → 57.65` | Net loss on `ud` (mixed on `iq3s`); keep `STRATA_MMVF_ROWS=1` |
| `STRATA_GFX11_CHUNK=0` (`8192` auto cap) on Desktop | `flash-iq3s` | `13K` `1,600 → 1,393`, `26.1K` `1,787 → 1,384 ppts` (`-13%..-23%`) | Splits 13K/26K into 2× more chunks and still emits the benign `kfd_wait_on_events` `order:4` warning; keep `STRATA_GFX11_CHUNK=32` |
| `#9686` `STRATA_HIP_MMVQ_IL=1` (stock `sm_80` table) | `flash-iq3s`, `flash-gyro-l` | `iq3s` `64.30 → 61.00` med (`-5.13%`), code `77.65 → 72.00` (`-7.28%`), prose `62.15 → 57.67` (`-7.20%`); `gyro-l` `0` eligible mats | `STRATA_HIP_FAST_DEC=1` (`rdna_q6k_mmvq` beats `il` on `40/40` `Q6_K` cells; `rdna_kq_mmvq` wins `Q4_K`/`Q5_K` `T>=4`); `gyro-l` is `100% Q8_0`. Kept opt-in OFF with `gfx1101` `IQ4_XS`+`Q3_K` table (`kIlRows_1101`, `e9feb9b26`) |
| `#8854` `STRATA_DF2_HEAD_RDNA=1` | `flash-iq3s` | `+0.128 ms/rd` on DFlash2 `Q6_K` head | Slower than `native_mmvq` `Q6_K` head on `gfx1101`; kept OFF |
| `#10584` `STRATA_HIP_EXP_STRIDED8=1` on `flash-ud-iq4xs` | `flash-ud-iq4xs` | `base [61.85, 62.70]` vs `s8 [61.65, 62.70]` (`-0.16%`, `4/4` 0-ULP) | Neutral on `ud` (baked only in `profiles/flash-iq3s.toml` where it won `+0.40%`, `6/6` faster, `-63 MiB` VRAM) |
| `STRATA_PREFILL_LAYER_MAJOR=1` (`lm_hip`) auto on `flash-iq3s` | `flash-iq3s` | `5K 1,542 / 26K 1,820`, `gpu_pauses=5/3,755ms` | Triggers severe TTM pauses; kept manual opt-in OFF |
| `async_promo` (`ZERO_STALL=1 + PROMPT_WARM=1`) on `flash_next` | `flash-iq3s`, `flash-gyro-l` | `AF=0`: `81.6 → 65.45` (`-19.8%`); `AF=2`: `iq3s -0.82%`, `gyro-l -1.5%` | `PROMPT_WARM` triggers `resident_stage_swaps()` D2H+H2D copies against `FileExpertSource`; baked `ZERO_STALL=0`/`PROMPT_WARM=0` in `white_exact_env()` for `flash_next` |
| `--pcie-frac auto` (`CpuMoeMissPool`) vs hand-tuned `0.25`/`0.48` | `flash-iq3s`, `flash-ud-iq4xs`, `flash-gyro-l` | `iq3s 91.8 → 87.05` (`hit -3.0%`), `ud 68.6 → 65.35` (`hit -3.0%`), `gyro-l` calibrated `0.55` vs `0.48` (`#11104` guard kept hybrid) | `STRATA_ADAPT_FETCH=2` promotes only PCIe-routed misses, so `auto`'s `0.20` starves VRAM hit rate by `-3.0%` vs `0.25`; keep explicit `0.25`/`0.48` in `profiles/flash-*.toml` |

### 6.4 Final Verified Post-Infra-Track Roofline State (`2026-12-25`, Zero Flags, `0` Fallbacks, `0/0 ms` Pauses)
- **Infra Track additions:** 8-way LRU `PleReader` (`kStackMisses=512`, eliminating `by_page` heap allocs on `T5..T6` `80..96`-row decode batches), `pp_pool_tracker` (`+#11210` `configure(0, ...)` fix, `STRATA_PP_VERIFY_RESTORE=1` `0` mismatches across `9,745` lent slots) + Wave 3C bit-exact `(VRAM -> pinned RAM -> file)` tier-partitioned prefill (`flash-iq3s` ABBA `5K +7.4%` / `26K +3.9%`), and `CpuMoeMissPool` (`+#11104` `1.50×` guard verified on `flash-gyro-l` `13.6 GB/s` CPU vs `14.0 GB/s` PCIe).
- **`flash-gyro-l` Desk-sim (`r=3072`, `final-20261225-flash-gyro-l-desk`):** **`49.15` med / `59.1` code (pk `59.8`) / `48.4` prose**, `5K/13K/26.1K` **`1,162 / 1,354 / 1,410` ppts**, `26.1K` **`37.5 tps` (`3/3`)**, `min_ram=10,185 MiB`, **`0/0 ms` pauses** *(Live Hyprland Desktop: `47.3` med / `57.95` code / `45.65` prose, `38.0` @ `26.1K`)*.
- **`flash-iq3s` Max (`r=256, kvr=20480`, `final-20261225-flash-iq3s-max`):** **`81.85` med (`+9.4%` vs pre-F1 `74.8`) / `95.2` code (pk `98.7`, OptC pk `102.2`) / `76.25` prose**, `5K/13K/26.1K` `1,673 / 1,830 / 1,929` ppts, `26.1K` **`51.8 tps` (`3/3`)**, `min_ram=4,754 MiB`, **`0/0 ms` pauses** *(Live Hyprland Desktop: `64.15` med / `73.4` code / `60.3` prose)*.
- **`flash-ud-iq4xs` Max (`r=256, kvr=20480`, `final-20261225-flash-ud-iq4xs-max`):** **`63.35` med (`+3.2%` over Option C `61.4`, `+7.0%` over pre-F1 `59.2`!) / `72.35` code (pk `74.8`) / `60.2` prose**, `5K/13K/26.1K` **`830 / 1,268 / 1,750` ppts (`+9.0%` @ `26.1K`!)**, `26.1K` `37.5 tps` (`3/3`), `min_ram=2,879 MiB`, **`0/0 ms` pauses** *(prior `104.1K` `1,671 ppts / 34.5 tps`, `3/3`)*.
