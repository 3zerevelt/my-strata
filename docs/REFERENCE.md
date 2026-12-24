# my-strata — Technical Reference (CLI, Flags, Baked Defaults & Architecture)

*Detailed operator and technical reference moved out of [README.md](../README.md). If you just want to pick a model and run it, start with [README.md](../README.md).*

---

## 1. What Changed vs. Upstream Strata

`my-strata` is a single-target fork of [Strata](https://github.com/Niko1221/Strata) (`v0.2.29` + selective upstream `v0.2.30`–`v0.2.41` & open-PR cherry-picks + custom `gfx1101` & `znver3` optimizations), built solely for `white` (Linux x86_64, AMD RX 7800 XT `gfx1101` 16 GiB VRAM, ROCm `7.14.1`, Ryzen 7 5700X `znver3` AVX2, 64 GB DDR4-3200 no swap).

- **Pruned (`~186 MB` → `~44 MB` git-tracked source):** Removed Electron `app/`, Windows/macOS, CUDA/Metal/SYCL, unused model engines (`hy4flash`, `inkling2`, `ling32`, `q4lite`, `qwen35`), multi-GPU/split/TP, Loop adapter, `15.7K`-line `setup.py`, `strata_cli`, and non-`gfx1101` tuning tables & arch defaults.
- **Two HIP `gfx1101` binaries + CPU vision (`0` VRAM):**
  - `build/white-flash-next/strata-flash-next` (`flash_next` geometry — Qwen3.8-Flash-Next: Phases F1–F5 + Option B/C `gfx1101` + `znver3` pass — baked `ATTN_V3` + `SELECT_LONG` + `FUSE_DENSE_MMVQ` + `FUSE_WAIT/HITS` + `ONE_TOKEN_COMMIT` + `DEQUANT_SIDE` + `DQ_FAST` + `GDN_FUSE` + `FETCH_BLOCKS=16` + `GR_RDNA_Q8_MODE=3` `#10787` + `#8854` HIP DFlash2 `ATTN_V5_F16KV`/`CTX_FUSE`/`Q4_FAST` + `#10584` `STRATA_HIP_EXP_STRIDED8=1` on `flash-iq3s`, partial-residency `LFUSE` + gated `hits_in_combine`, `-DSTRATA_HIP_DPP_SHFL=ON`, 8 KiB L1d `tq_pair_table()` AVX2 `+36%` CPU pool, fused `swiglu_hadamard128_q8_1`, `Q5_0` & `TQP5/6/7` LDS/sub8 DOWN kernels, multi-token `q50_256_down_rows` + `iq4nl_rows` `nt=5,6` AVX2)
  - `build/white-qwen4/strata-qwen4` (`q4_lite` geometry — Qwen4-35B-A3B, `q4_opt` unlocked, `STRATA_KV_FP8=OFF`, Wave32 custom `white_iq_q4` IQ GU/DOWN + 9th-route `Q8_0` shared expert fusion `moe_sh9` + fused `256×8` router/hits-plan/doorbell + multi-aux router `MMVF_ROWS=0`, `rdna_gr` raw `Q8_0` `MODE=3` `#10787` (`T8 -54%`), `device_hits` / `FUSE_WAIT/HITS`, `native_h11p_kernel` IQ prefill, PR `#8433` direct-to-WMMA `Q8_0` prefill + 2-part FP16 `qsa_select`, `#8854` HIP DFlash2 fast stack (`Q8_HIP_AUTO` + `Q4_REPACK` + `HEAD_FUSED_TOPK` + `ATTN_V5_F16KV` w/ `gfx1101` native `v_dot2_f32_f16` + `CTX_FUSE`, `1.648 ms/rd` `-23.1%`), `#11215` `--lookup-edit` repeated-edit drafter, Wave32 `ATTN_V3` + `SELECT_LONG`)
  - `build/white-vision/bin/strata-vision` (native AVX2 CPU vision tower, `0` VRAM)
- **Zero flag clutter:** Proven `gfx1101` winners are baked per geometry in [engine/include/strata/core/white_defaults.hpp](../engine/include/strata/core/white_defaults.hpp) and paired with declarative [profiles/*.toml](../profiles/) pointing at `${WLLM_DATA_DIR}` (configured via gitignored `.wllm-local.env` or `~/.config/wllm/env`, defaulting to `<repo>/data`; explicit `pack_dir` — no pack-rename swapping).
- **Server, safety & lifecycle fixes:** Upstream `#8112` (`ToolMarkupHold` on `qwen4`), `#8669` (`focused_recovery_prompt` baked on all Flash-Next + Qwen4 profiles), `v0.2.37`–`v0.2.41` & Option C serve/correctness fixes (`046799b28` Qwen4 special `</think>` → fenced-code split, `#10018` + **`#11314`** `_turn_digests` duplicate-turn `recent_reasoning` KV prefix reuse when OpenAI clients drop `reasoning_content`, `#10195`, `#11177`, `#11216`, **`#11391`** `watch_lock` disconnect-watcher race, **`#11411`** `FifoLock` fair request scheduling, **`#11393`** `gdn_gate_kernel` `n_tokens > 1`, **`#11362`** active KV page size telemetry, **`#11328`** `df2_topk` 560-pair GPU-vs-CPU parity test, `#10043` `O(n)` sparse `SuffixDrafter` reset), `v0.2.39` Linux HIP safety (`#10938` per-granule `hipMemSetAccess` + keep-mapped elastic KV, `#10733` Linux TTM KV pin ceiling, `#10603` early HIP visibility check, `#10735` DF2 stream fallback, `#10738` `kv_stream.cu` overflow bounds, `#10775` fatal GPU exit, `#10724` prefill stager bounds, `#11078` unlocked mmap PLE `madvise`), `#8873` native-1M Qwen4 RoPE `context_length` lookup (`trained_context = 1048576` in `profiles/qwen4-*.toml` so `1M` runs natively with no YaRN) + `usage()` `%s` format-string fix (`a470d6db8`), opt-in `#9686` `STRATA_HIP_MMVQ_IL=1` (`kIlRows_1101` `IQ4_XS`/`Q3_K` table, kept OFF by default because `STRATA_HIP_FAST_DEC=1` wins on `Q6_K`/`Q4_K`/`Q5_K`, `e9feb9b26`), GGUF→`DF2P v1` converter (`--from-gguf` in `terminal/tools/dflash2_pack.py`) powering default `agentionai DFlash2-Agent hybrid-selq4` (`393 MiB`, `+19–24%` coding-agent / `+61–69%` tool-call speedup) + `--draft-model` / `--lookup-edit` overrides and native-pack `--drafter off` fix in `bin/wllm`, Qwen4 `presence_penalty = 0.0` default, multi-shard GGUF expansion in `STRATA_DROP_CACHE_ON_EXIT=1` (`cache_drop.py` releases all sibling shards cleanly on `wllm down`, eliminating back-to-back model-switch GPU pauses), and 15-char `/proc/<pid>/comm` truncation handling (`strata-flash-ne` / `strata-host` + `/proc/<pid>/exe`) across `wllm`, `wllm-memguard`, and `bench_wllm.py`.

---

## 2. Complete Profile Inventory & Technical Specs

All profiles serve on `:8095` (OpenAI `/v1/chat/completions`, Anthropic `/v1/messages`, `/health`, `/v1/status`, `/metrics`) with LAN API key auth.

| Profile (`aliases`) | Engine / Modes | Weights & Quant | Default Drafter / `cvec` | Measured Speed (`white` Desktop / Max) | VRAM / Free RAM |
|---|---|---|---|---|---|
| **`qwen4-iq3xxs`** (`qwen4`) | `qwen4` (`desktop`, `max`) | `ISTA-DASLab GSQ-RCO-IQ3_XXS` (`11.28 GiB` experts) + `20.27 GiB` `Q8_0` PLE in RAM | `DFlash2-Agent hybrid-selq4` (`387 MiB`, `spec=6, conf=0.35`, `--lookup-edit` ON); `mtp_dir` wired; `alesha-pro cvec` (`L1..39`) ON | Live Desktop *(pre-OptC)*: **`182.5` std med** (`235.9` code, pk `261.0`, `158.9` prose), **agent: `253.5` med (`260–268` tools)**, `26.1K`: `4.10K ppts / 241.2` tps; Max `256K` (`2026-12-24` OptC): **`194.5` med** (**`256.8`** code, pk **`280.9`**, **`182.05`** prose; full-file repeated edits **`292.9` tps, `-11.5%` wall**), `26.1K`: **`4.17K / 221.5`**, `76.6K`: `4.06K / 195.6`; Max `1M` *(RadixArk)*: `185.9` med, `261K`: `3.47K / 115.8` (`3/3`) | Desk: `14.6 GiB` (`8,910` slots, `99.1–99.8%` hit) / **`42.2 GiB` free**; Max `256K`: `100%` VRAM `ar_on()` (`~768 MiB` free after graphs) / **`41.4–42.4 GiB` free**; Max `1M`: `9,497` slots / `33.6–34.6 GiB` free |
| **`qwen4-ap-q4kxl`** (`qwen4-4bit`, `qwen4-ap`, `ap-q4kxl`) | `qwen4` (`desktop`, `max`) | `agentionai AP-Q4_K_XL-noPLE` (uniform `40/40` `Q4_K/Q5_K`, `18.12 GiB` experts, `KL 0.0364`) + shared `Q8_0` PLE in RAM | `DFlash2-Agent hybrid-selq4` (`387 MiB`, `spec=6, conf=0.35`, `--lookup-edit` ON); `mtp_dir` wired; `alesha-pro cvec` ON | Live Desktop `r=2048` *(pre-OptC)*: **`144.1` std med** (`162.4` code, pk `171.5`, `128.0` prose), **agent: `168.2` med / `170.0` mean (`168–200` tools)**, `26.1K`: `3.88K ppts / 144.1` tps (`3/3`); Max (`2026-12-24` OptC): **`147.9` med** (`163.9–167.8` code, pk `183.4`, **`134.45`** prose), `26.1K`: **`4.07K / 146.7–156.2`**, `76.6K`: `4.00K / 97.0` (`3/3`) | Desk: `14.6 GiB` (`5,160` slots, `92–96%` hit) / **`35.4 GiB` free**; Max: `15.9 GiB` (`6,158` slots, `94–97%` hit) / **`35.6–36.0 GiB` free** |
| **`flash-gyro-l`** (`gyro`, `gyro-l`, `gyro-l-abliterated`) | `flash-next` (`desktop`) — bare `wllm desktop` default | `agentionai Gyro-L TQ3_0-noPLE` (`45.12 GiB` `TQP5/6/7`, `had_block=128`) + `51 GiB` `Q8_0` PLE (NVMe direct) | `incoai` Flash-Next DFlash2 (`664 MiB`, `spec=6, conf=0.70`); `Huihui cvec` (`L4..44`) ON | Live Desktop `r=3072`: **`47.3` med** (`57.95` code, pk `59.5`, `45.65` prose; `7.4.0-1` Desk-sim: **`48.6–49.45` med / `58.6–59.8` code pk `61.4` / `47.9` prose**), `5K/13K/26.1K`: `1.16K / 1.33K / 1.41K` ppts (`26.1K` **`37.5–38.0` tps**, `3/3`) | `13.2–13.6 GiB` VRAM / `10.3–11.8 GiB` RAM free (`40.5 GiB` RAM budget) |
| **`flash-iq3s`** (`iq3s`, `base`) | `flash-next` (`desktop`, `max`) | `ISTA-DASLab GSQ-RCO-IQ3_S` (`46.84 GiB` experts) + `51 GiB` `Q8_0` PLE (NVMe direct) | `incoai` Flash-Next DFlash2 (`602 MiB`, `spec=6, conf=0.50`); `Huihui cvec` ON in Desktop, OFF in Max | Live Desktop `r=3072` *(pre-OptC)*: **`64.15` med** (`73.4` code, pk `76.8`, `60.3` prose), `5K/13K/26.1K`: `0.93K / 1.60K / 1.79K` ppts (`42.5` tps, `3/3`); Max (`kvr=20480`, `2026-12-24` OptC): **`81.7` med** (**`95.55`** code, pk **`102.2`**, **`76.35`** prose), `5K/13K`: `1.69K / 1.84K`, `26.1K`: **`1.91K / 51.8` tps**, `76.6K`: `2.04–2.16K ppts / 46.3–48.0` tps (`3/3`, `0/0 ms` pauses) | Desk: `13.6 GiB` / `10.9–11.8 GiB` free; Max: `16.0 GiB` (`5,173+` slots, `-87 MiB` VRAM saved by `#10584`+`#8854`) / `4.7–5.1 GiB` free |
| **`flash-iq3s-abliterated`** (`abliterated`) | `flash-next` (`desktop`, `max`) | `SC117` abliterated `GSQ-RCO-IQ3_S` + `Q8_0` PLE | Same as `flash-iq3s`; `cvec` OFF by default | Same as `flash-iq3s` | Same as `flash-iq3s` |
| **`flash-ud-iq4xs`** (`ud`, `abliterated-ud`) | `flash-next` (`max` only) — bare `wllm up` default | `SC117` abliterated `UD-IQ4_XS-v31` (`56.24 GiB` experts) + `Q8_0` PLE (NVMe direct) | `incoai` Flash-Next DFlash2 (`602 MiB`, `spec=6, conf=0.50`); `cvec` OFF | Max (`2026-12-24` OptC): **`61.4` med** (**`74.1`** code, pk **`74.1`**, **`60.2`** prose), `5K/13K`: `0.81K / 1.15–1.32K` ppts, `26.1K`: **`42.6` tps**, `102–104K`: **`1.71K ppts / 33.6–34.5` tps** (`3/3`, `0` file reads) | Max: `16.0 GiB` VRAM / `2.3–3.9 GiB` free (`47.5 GiB` RAM budget; `7.4.0-1` `DMA-FQ`) |
| **`flash-ud-iq4xs-unsloth`** (`unsloth`) | `flash-next` (`max` only) | Stock Unsloth `UD-IQ4_XS-v31` + `Q8_0` PLE | Same as `flash-ud-iq4xs`; `cvec` OFF | Same as `flash-ud-iq4xs` | Same as `flash-ud-iq4xs` |

---

## 3. Complete `bin/wllm` CLI & Flag Reference

### Subcommands

```bash
cd my-strata

./bin/wllm profiles                    # list profiles, modes, and on-disk readiness
./bin/wllm status [--port N]           # VRAM used, RAM avail, min_ttl_ms, :8095 health
./bin/wllm show-key                    # print active LAN API key (for clients/harnesses)
./bin/wllm logs [-n 60] [-f]           # view or follow logs/server.log
./bin/wllm desktop [profile] [flags]   # start in Desktop mode (while logged into Hyprland)
./bin/wllm up [profile] [flags]        # start in Max mode (logged out, display manager stopped)
./bin/wllm down [--port N]             # stop server, engine, and wllm-memguard (+ drop file cache)

# Build, test, and benchmark (developer / hill-climb)
./bin/wllm build [all|white-flash-next|white-qwen4|vision] [--parity] [--q4-parity] [--clean]
./bin/wllm test                        # run full dual-geometry parity suites
./bench/bench_wllm.py run --profile qwen4-iq3xxs --mode desktop --name <label>
./bench/bench_wllm.py show             # print benchmark ledger
```

Every serve flag below works on both `wllm desktop [profile]` and `wllm up [profile]`.

### Core Feature Flags

| Flag | Default | Effect on Speed | Effect on Memory (VRAM / RAM) | Effect on Quality | Where / How Best to Use |
|---|---|---|---|---|---|
| **`--vision`** / `--no-vision` | Off | Text decode/prefill unchanged; image encode takes **`~0.96 s`** on Qwen4 (`~4.2–4.8 s` on Flash-Next) on 8 AVX2 CPU threads. | **`0` MiB VRAM** (CPU-only `strata-vision`); **`~0.9 GiB` RAM** (`flash-*` profiles auto-trim RAM budget by `1.0 GiB` to stay safe). | Adds native multimodal image reading/OCR without touching GPU quant or expert residency. | Turn on for UI/screenshot/diagram/OCR work. Effectively free on `qwen4-iq3xxs` (`~41 GiB` RAM still free); safe on `flash-gyro-l`/`flash-ud-iq4xs` too. |
| **`--cvec`** / **`--no-cvec`** | On for `qwen4-iq3xxs` & `qwen4-ap-q4kxl` (Desktop & Max), `flash-gyro-l` & `flash-iq3s` (Desktop); Off for abliterated/unsloth & Max Flash-Next | **Negligible (`<1%`)** — fused into residual stream (`STRATA_CVEC_FUSE=1`). | **`~0.3–0.5 MiB`** (negligible). | Projects out refusal direction (`L1..39` Qwen4 / `L4..44` Flash-Next) at runtime with **zero weight drift** (coding/tool benchmarks unchanged). | Keep default on for `qwen4-*` and `flash-gyro-l`. Pass `--no-cvec` for baseline model behavior or on already-abliterated profiles. |
| **`--context N`** | `262144` Desktop & Max (`1M` via `--context 1048576` on `qwen4`) | Short prompts unaffected. Past `64K`, `STRATA_SELECT_LONG=1` + `STRATA_ATTN_V3=1` keep Qwen4 fast (`4,006 ppts / 182.0 tps` @ `76.6K`). Above `262144`, `1M` QSA block-summary tables take `+1.14 GiB` VRAM (pushing Max `qwen4-iq3xxs` from `100%` `ar_on()` down to `9,497` slots). | GPU KV stays capped at `--kv-resident 20480` (`0.20 GiB`), while QSA summary VRAM grows `+1.14 GiB` at `1M`. RAM (`int8` KV): on Qwen4 `256K` = `2.6 GiB`, **`1M` = `10.3 GiB`** (`34 GiB` RAM still free on Desktop). | Auto-adds `--rope-scaling yarn --rope-scale <N/trained_context>` **only past the model's native trained context**: `262144` on Flash-Next, **`1048576` on Qwen4** (`#8873` + `trained_context = 1048576` — `1M` runs natively with `rope_type: "default"`, no YaRN rescale). | Keep `262144` default for peak `100%` all-GPU Max speed. Pass `--context 1048576` on `qwen4-iq3xxs`/`qwen4-ap-q4kxl` for huge repos/logs/PDFs. Don't exceed `262144` on Flash-Next. |

### Speculative Drafting Flags

| Flag | Default | Effect on Speed | Effect on Memory | Effect on Quality | Where / How Best to Use |
|---|---|---|---|---|---|
| **`--drafter dflash2\|mtp\|off`** | `dflash2` on all profiles (both `qwen4-*` profiles also carry `mtp_dir`) | **`dflash2`:** fastest overall — Qwen4 defaults to `agentionai DFlash2-Agent hybrid-selq4` (`235.9` code pk `261.0`, `253.5` agent med, `+61–69%` on tool calls vs RadixArk; `+9%` std on `qwen4-ap-q4kxl`) and `~2–2.5×` on Flash-Next.<br>**`mtp` (Qwen4 Dec-7 `blk.40`):** edged out RadixArk DFlash2 on pure prose in C3 (auto-applies `spec=4, draft_conf=0.50`; errors cleanly on profiles without `mtp_dir`).<br>**`off`:** disables neural drafter (passes `--spec 2` for native IQ packs; `~90–110` tok/s w/ suffix). | `dflash2` (`Q4` head): **`393 MiB` VRAM** (Qwen4 `DFlash2-Agent` hybrid; `356 MiB` RadixArk) / `626–688 MiB` (Flash-Next `Q6_K`/`Q8_0` head).<br>`mtp`: **`541 MiB` VRAM** (`+148 MiB`).<br>`off`: `0` drafter VRAM. | **Lossless exact target distribution** (verification accepts only exact target tokens; minor floating-point tie-breaks can shift greedy strings under WMMA, zero quality loss). | Keep **`dflash2`** default for coding, agents, vision, and 1M context. Switch to stock RadixArk (`--draft-model`) or `--drafter mtp` on Qwen4 for pure creative/long-form prose. Use `--drafter off` only with `--exact-ref` for parity debugging. |
| **`--draft-model PATH`** | Profile `[drafter].model` | Swaps the DFlash2 `.pack` file without editing profiles (requires `dflash2` mode). | Pack-dependent (`356` / `393` / `483 MiB` VRAM on Qwen4 w/ Q4 head). | Lossless (drafter only). | Quick drafter A/B or switching back to stock RadixArk (`.../qwen4-35b-a3b-dflash2.q4_0-selq4.pack`) for pure prose sessions. |
| **`--spec N`** | `6` (`dflash2`) / `4` (`mtp` override) | Max draft tokens verified per step (`>= 2`). On Qwen4 `W=1..8` costs `12 / 13 / 14 / 15 / 16 / 18 / 20 / 24 ms`.<br>• DFlash2: **`6`** is the overall sweet spot (`8` peaks slightly higher on easy code but slows prose).<br>• MTP: **`4`** matches Dec-7's `3.07` mean accept length. | Negligible (`~10–20 MiB` verify scratch). | Lossless (draft length only). | Always pair `--spec` with `--drafter` and `--draft-conf`: `dflash2` → `--spec 6 --draft-conf 0.35`; `mtp` → `--spec 4 --draft-conf 0.50`. Never set `--spec 8` with low `--draft-conf`. |
| **`--draft-conf F`** | `0.35` (`qwen4` DFlash2), `0.50` (`flash-ud`/`flash-iq3s`), `0.70` (`flash-gyro-l`) | Cuts speculative window early when draft confidence drops below `F`. Measured inverted-U on Qwen4 DFlash2 (`spec=6`): `0.0` → `116.9`, **`0.35` → `142.3`** (best overall), `0.55` → `133.2` (pk `200.2` code, slower prose), `0.70/0.80` → `130.6/119.7` tok/s. | None. | Lossless. | Keep profile defaults (`0.35` Qwen4 DFlash2, `0.50` Qwen4 MTP & `flash-ud`/`flash-iq3s`, `0.70` `flash-gyro-l`). Raise slightly (`0.50–0.55`) on Qwen4 only for pure repetitive code refactoring. |
| **`--lookup-edit`** / **`--no-lookup-edit`** | On for `qwen4-iq3xxs` & `qwen4-ap-q4kxl` (DFlash2 only; auto-off under `--exact-ref` or `--drafter mtp`/`off`) | **`-11.5%` wall latency (`+13.0%` throughput, `259 → 293 tok/s`, `98.6%` accept)** on full-file repeated edits; **`0.0%` overhead** (`-0.34%`) on non-edit controls and `0` cost on sampled turns. | Negligible (tiny request-local CPU token vector). | **100% byte-identical** (`22/22` SHA-256 exact; verifier checks every drafted token). | Keep default ON for Qwen4 DFlash2. Pass `--no-lookup-edit` only for isolated A/B comparisons. |

### Memory, Residency & Safety Flags

| Flag | Default | Effect on Speed | Effect on Memory | Effect on Quality | Where / How Best to Use |
|---|---|---|---|---|---|
| **`--vram-reserve N`** (MiB) | `2048` (`qwen4` Desktop), `3072` (`flash-*` Desktop), `256` (Max) | Lower reserve = more experts pinned in VRAM = higher hit rate & faster decode. On `qwen4-iq3xxs` Desktop, `3072 → 2048` lifted VRAM residency `7,927 → 8,941` slots (`97.7% → 99.1–99.7%` hit rate). On `flash-iq3s`, `3072 → 2560` gains `~1 tok/s` + `+38 ppts`. | Directly sets VRAM kept free for Hyprland/browser/apps (`2048` leaves `~1.8 GiB` free; `3072` leaves `~2.6–3.5 GiB` free; `256` Max uses `~15.7 GiB` for 100% all-GPU on Qwen4). | **None**. | Use defaults normally. Raise to `3072` or `4096` alongside hardware-accelerated video, games, or heavy WebGL. Never lower below `2048` while logged into Hyprland (causes KFD evictions/GPU pauses). |
| **`--ram-budget G`** (GiB) | Profile-specific (`40.5` Flash-Next Desktop, `47.5` Max UD; unset = full arena on Qwen4 `11.3` / `18.1 GiB`) | Higher RAM budget keeps more overflow experts in pinned RAM instead of NVMe file reads (`0` decode file reads). | Caps pinned RAM expert arena. **Critical on 64 GB no-swap:** `flash-*` Desktop must stay `<= 40.5 GiB` (`39.5` w/ `--vision`). Qwen4's entire expert set is `11.3 GiB` (`iq3xxs`) / `18.1 GiB` (`ap-q4kxl`), never needing a cap. | **None**. | Almost never needed manually. Lower to `--ram-budget 36` on `flash-gyro-l`/`flash-iq3s` only if you want `~15 GiB` RAM free for heavy compilers/VMs alongside Flash-Next. |
| **`--mmap`** | Off (auto-fallback on Flash-Next Desktop if `< 51 GiB` RAM free) | **Slower** on RAM-bound Flash-Next (replaces pinned RAM tier with OS page-cached `mmap`, disables `STRATA_ADAPT_FETCH_RESIDENT`, enables `STRATA_ADAPT_OVERLAP=1`). Unnecessary on Qwen4. | Avoids locking `40.5 GiB` pinned RAM up front; lets Linux reclaim expert pages if desktop RAM gets tight. | **None**. | Emergency low-RAM fallback for `flash-gyro-l` / `flash-iq3s` when you already have `>12 GiB` of apps open and don't want to close them. |

### Network, Debugging & Hill-Climb Flags

| Flag | Default | Effect on Speed / Quality | Where / How Best to Use |
|---|---|---|---|
| **`--port N`** | `8095` | None. | Default `8095` for OpenAI/Anthropic API clients and monitoring. Use `8096` for side-by-side tests (`bench_wllm.py` uses `8096`). |
| **`--local`** | Off (`0.0.0.0` + LAN API key) | None. | Binds `127.0.0.1` without requiring an API key (local-only scripts/testing). |
| **`--dry-run`** / **`--dump-config PATH`** | Off | Does not start engine. | Inspect the exact resolved engine args/env (key redacted) or emit a JSON config for `bench_wllm.py`. |
| **`--exact-ref`** | Off | Sets `STRATA_EXACT_REF=1`: disables rounding-changing WMMA / `GDN_CHUNKED` / lossy `q4_opt` / `DF2_HEAD_Q4` / `DF2_GEMM_WMMA` paths. **Significantly slower** (`-40–60%` prefill & `-15–25%` decode), **bitwise-exact FP32/reference math**. | Only for KLD / parity audits or diagnosing suspected numerical bugs. Pair with `--drafter off` for deterministic single-token reference output. |
| **`--profile-verify`** | Off | Sets `STRATA_VERIFY_PROFILE=1` (adds `~10–15%` timing sync overhead per window). | Kernel profiling during hill-climb; never enable for daily serving. |
| **`--ab-env KEY=VAL`** | None (repeatable; pass one `KEY=VAL` per flag, never comma-joined) | Overrides any baked default in `white_defaults.hpp` (explicit env always wins via `setenv(..., 0)`). | Temporary A/B experiments only (e.g., `--ab-env STRATA_PLE_AUTO_RAM=0` to stream Qwen4 PLE from NVMe and free `20.3 GiB` RAM at `-10%..-28%` prefill cost; `--ab-env STRATA_HIP_MMVQ_IL=1` to opt into `kIlRows_1101` `IQ4_XS`/`Q3_K` interleaved MMVQ; `--ab-env STRATA_WHITE_DEFAULTS=0` for raw unoptimized baseline). |

---

## 4. Advanced and Technical Recipes

```bash
# Pure long-form prose on Qwen4 (stock RadixArk 356 MiB edges out DFlash2-Agent by ~4% on open prose; MTP also wired)
./bin/wllm desktop qwen4 --draft-model "${WLLM_DATA_DIR}/dflash2/qwen4-35b-a3b-dflash2.q4_0-selq4.pack"
./bin/wllm desktop qwen4 --drafter mtp

# Faster Desktop Flash-Next when not watching hardware-accelerated video (+~150 VRAM slots)
./bin/wllm desktop flash-iq3s --vram-reserve 2560

# Heavy Desktop multitasking / gaming alongside Qwen4 (~3.5 GiB VRAM free + ~52 GiB RAM free; streams PLE from NVMe)
./bin/wllm desktop qwen4 --vram-reserve 3072 --ab-env STRATA_PLE_AUTO_RAM=0

# Bit-exact reference / parity verification on localhost (no WMMA rounding, no drafter, no cvec)
./bin/wllm desktop qwen4 --exact-ref --drafter off --no-cvec --local

# Inspect resolved config without launching
./bin/wllm desktop qwen4 --dry-run
```

---

## 5. What's Baked Into `white_defaults.hpp`

You do **not** need to pass environment variables manually. [engine/include/strata/core/white_defaults.hpp](../engine/include/strata/core/white_defaults.hpp) compiles geometry-specific tables because Flash-Next and Qwen4 behave very differently on `gfx1101`:

- **`flash_next` (`strata-flash-next`):** Bakes verified `opt 0.1.77` + Phases F1–F5 + Option B/C winners (`48 exact + 18 wmma`: `STRATA_Q8_PACKED=0`, `STRATA_Q8_INPLACE=0` with `=1` in `flash-ud-iq4xs*.toml`, `STRATA_HIP_EXP_STRIDED8=1` `#10584` in `profiles/flash-iq3s.toml`, `STRATA_MMVF_ROWS=1`, `STRATA_LFUSE=1` + partial-residency gated `hits_in_combine`, `STRATA_SIDE_MIXER=2`, `STRATA_ADAPT_FETCH=2`, `STRATA_ADAPT_FETCH_RESIDENT=1`, `STRATA_FETCH_BLOCKS=16`, `STRATA_PLE_BONUS_EARLY=1` `#10462`, `STRATA_QSA_ROWS=1`, `STRATA_VERIFY_QDEDUP=1`, `STRATA_ATTN_V3=1`, `STRATA_SELECT_LONG=1`, `STRATA_FUSE_DENSE_MMVQ=1`, `STRATA_FUSE_WAIT=1`, `STRATA_FUSE_HITS=1`, `STRATA_ONE_TOKEN_COMMIT=1`, `STRATA_DEQUANT_SIDE=1`, `STRATA_DQ_FAST=1`, `STRATA_GDN_FUSE=1`, `STRATA_GDN_CHUNKED=1`, `STRATA_GR_RDNA_Q8=1` + **`STRATA_GR_RDNA_Q8_MODE=3`** `#10787`, **`STRATA_DF2_ATTN_V5_F16KV=1` + `STRATA_DF2_CTX_FUSE=1` + `STRATA_DF2_Q4_FAST=1`** `#8854`, `STRATA_RDNA_IQ4NL=1`, `STRATA_Q6_PACKED=0`, `STRATA_LOOKAHEAD=0`, `STRATA_GFX11_CHUNK=32`, `-DSTRATA_HIP_DPP_SHFL=ON`, plus WMMA prefill/attn/DFlash2 flags).
- **`q4_lite` (`strata-qwen4`):** Avoids Flash-Next regressions (`SIDE_MIXER=0`, `SH_STREAM=0`, `Q8_PACKED=0`; offloaded `qwen4-ap-q4kxl` selectively enables `AF2-res` + `GU_NT512=1` + `SH_STREAM=1`) and bakes verified C1–C5 + Item 1 + F3 + Option B/C winners (`50 exact + 21 wmma`: `q4_opt` unlocked, `STRATA_Q8_INPLACE=1`, `STRATA_MMVF_ROWS=0`, `STRATA_WHITE_IQ=1`, `STRATA_LFUSE=1`, `STRATA_MOE_SH9=1`, `STRATA_FUSE_HITS_PLAN=1`, `STRATA_PLE_AUTO_RAM=1`, `STRATA_EXPDEC_DOWN=1`, `STRATA_FUSE_DENSE_MMVQ=1`, `STRATA_ATTN_V3=1`, `STRATA_SELECT_LONG=1`, `STRATA_VERIFY_DEVICE_HITS=1`, `STRATA_FUSE_WAIT=1`, `STRATA_FUSE_HITS=1`, `STRATA_ONE_TOKEN_COMMIT=1`, `STRATA_DEQUANT_SIDE=1`, `STRATA_DQ_FAST=1`, `STRATA_GDN_FUSE=1`, `STRATA_GDN_CHUNKED=1`, **`STRATA_DF2_HEAD_Q4=1` + `STRATA_DF2_HEAD_FUSED_TOPK=1` + `STRATA_DF2_Q8_HIP_AUTO=1` + `STRATA_DF2_Q4_REPACK=1` + `STRATA_DF2_ATTN_V5_F16KV=1` + `STRATA_DF2_CTX_FUSE=1`** `#8854` replacing slower `STRATA_DF2_GEMM_WMMA`, `STRATA_SPEC_COST=1`, `STRATA_QSA_ROWS=1`, `STRATA_VERIFY_QDEDUP=1`, `STRATA_GR_RDNA_Q8=1` + **`STRATA_GR_RDNA_Q8_MODE=3`** `#10787`, `STRATA_GR_FUSED=1`, `STRATA_RDNA_IQ4NL=1`, `-DSTRATA_HIP_DPP_SHFL=ON`, PR `#8433` direct-WMMA `Q8_0` prefill + 2-part FP16 `qsa_select`, plus `--lookup-edit` `#11215` in `profiles/qwen4-*.toml`).
- **Both geometries:** `STRATA_NO_AUTO_CONVERSATION_CACHE=1` (prevents auto-claiming 40% RAM on no-swap 64 GB), **`STRATA_KQ256=1` + `STRATA_KQ256_ZEN3=1`** (`#9956`/`#9959` 0-ULP low-spill Zen 3 `Q4_K`/`Q6_K`/`Q5_1` CPU expert dots, plus `#10404` AVX2 `q8_K`/`row_dot`/`dep_task`/`dot_iq3_s_{opt,x4,mt}`), and `STRATA_DROP_CACHE_ON_EXIT=1` (set by `wllm`/`bench_wllm.py` so switching models releases outgoing GGUF page cache via `posix_fadvise(FADV_DONTNEED)` with `0` GPU pauses).

---

## 6. Safety Invariants & `:8095` Consumer Compatibility

- **Build cap:** `scripts/build.sh` runs `nice -n 10 ... -j 6` (never starves desktop or triggers thermal/RAM spikes).
- **No-swap protection:** Desktop runs inside `systemd-run --user --scope` with `oom_score_adj=1000`, `wllm-memguard` (`2500 MiB` Desktop / `1500 MiB` Max), and `/sys/kernel/mm/lru_gen/min_ttl_ms=0` check.
- **Max Mode guard:** `wllm up` refuses to launch if Hyprland or a display manager is active or `VRAM >= 400 MiB`.
- **Consumers:** Uses `WLLM_API_KEY` or `~/.config/wllm/api_key` (`chmod 600`; never printed in logs; `wllm show-key` exposes it for scripts; pass `--local` for unauthenticated localhost), exposes OpenAI `/v1/chat/completions`, Anthropic `/v1/messages`, `/health`, and `/metrics`, and keeps a read-only `upstream` remote (`Niko1221/Strata`, push disabled) for selective PR cherry-picks.
- **Local configuration:** Copy [`.wllm-local.env.example`](../.wllm-local.env.example) to `.wllm-local.env` (or `~/.config/wllm/env`) to set `WLLM_DATA_DIR` and `ROCM_PATH` (or override CMake presets via gitignored `engine/CMakeUserPresets.json`).
