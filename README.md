# my-strata — Local AI Stack for `white`

A stripped-down, single-PC fork of [Strata](https://github.com/Niko1221/Strata) built with one goal: **squeeze the best possible speed and quality out of my targeted local AI models on one exact machine (`white`), with zero flag clutter.**

Rather than carrying multi-OS, multi-vendor, and multi-GPU complexity, everything irrelevant to this PC is removed, upstream Strata improvements and community research optimizations are cherry-picked and tested directly on this hardware, and every proven winner is baked in by default so starting a model is one short command.

### Exact Target Hardware (`white`)
- **GPU:** AMD Radeon RX 7800 XT (16 GB VRAM, RDNA 3 / `gfx1101`, ROCm 7.14.1, PCIe Gen3 x16)
- **CPU:** AMD Ryzen 7 5700X (8 cores / 16 threads, Zen 3, AVX2)
- **Memory:** 64 GB DDR4-3200 RAM (`62.7 GiB` usable, **no swap**)
- **Storage & OS:** PCIe NVMe SSD, Arch Linux (`linux-cachyos`), Hyprland desktop

### Targeted Models
- **Qwen4-35B-A3B** *(everyday workhorse, coding/agent specialist, native 1M context, optional vision)*:
  - `qwen4` — ultra-fast compact 3-bit build (`qwen4-iq3xxs`)
  - `qwen4-gyro` — sharp tool-calling trellis 3-bit build (`qwen4-gyro-l-fast`, ~96% Max / ~82% Desktop VRAM)
  - `qwen4-4bit` — highest-precision 4-bit build (`qwen4-ap-q4kxl`)
- **Qwen3.8-Flash-Next** *(larger 125B deep-reasoning specialist, 256K context, optional vision)*:
  - `flash-gyro-l` — highest-intelligence Desktop reasoning
  - `flash-iq3s` *(and `flash-iq3s-abliterated`)* — faster Flash-Next on Desktop or Max Mode
  - `flash-ud-iq4xs` *(and `flash-ud-iq4xs-unsloth`)* — highest-precision 4-bit Flash-Next (Max Mode only)

---

## Quickstart: How to Run a Model

There are two ways to run a model depending on whether you are using your desktop at the same time:

- **Desktop Mode (`wllm desktop ...`):** Use this while logged into your normal Hyprland desktop. It holds back graphics memory and RAM so your browser, editor, and apps stay smooth and protected against running out of memory.
- **Max Mode (`wllm up ...`):** Dedicated AI mode for maximum speed and the largest 4-bit Flash-Next model. Log out of your desktop session first, then SSH in and stop your display manager (e.g., `sudo systemctl stop greetd` / `sddm` / `gdm`). `wllm up` checks this automatically and won't start while the desktop is running.

### First-Time Local Setup
Copy [`.wllm-local.env.example`](.wllm-local.env.example) to `.wllm-local.env` (gitignored) and point `WLLM_DATA_DIR` at your models/packs directory and `ROCM_PATH` at your ROCm install (default `/opt/rocm`). For LAN serving without `--local`, set `WLLM_API_KEY` or save your key in `~/.config/wllm/api_key` (`chmod 600`).

```bash
cd my-strata

# Recommended daily driver (fast, leaves ~42 GB RAM free on Desktop)
./bin/wllm desktop qwen4

# Other common starts:
./bin/wllm desktop qwen4-gyro         # Tool-calling trellis Qwen4 (~164 tok/s, ~41 GB RAM free)
./bin/wllm desktop qwen4-4bit         # Higher-precision 4-bit Qwen4 on Desktop
./bin/wllm desktop flash-gyro-l       # Best Desktop reasoning (same as bare `./bin/wllm desktop`)
./bin/wllm desktop flash-iq3s         # Faster Flash-Next on Desktop

# Max Mode (logged out + display manager stopped only):
./bin/wllm up qwen4                   # Qwen4 100% on GPU (256K; add `--context 1048576` for 1M)
./bin/wllm up qwen4-gyro              # Qwen4 Gyro-L-fast (~96% GPU, 208 tok/s coding-agent)
./bin/wllm up flash-ud-iq4xs          # Highest-precision Flash-Next (same as bare `./bin/wllm up`)
./bin/wllm up flash-iq3s              # Fastest Flash-Next (Max Mode)

# Everyday controls:
./bin/wllm status                     # Check which model is running + GPU/RAM usage
./bin/wllm profiles                   # List all 8 profiles and confirm model files are ready
./bin/wllm logs -f                    # Watch live server logs
./bin/wllm down                       # Stop the model and cleanly free memory
```

### Connecting Apps & Agents
Every model serves on **port `8095`** using standard **OpenAI** (`/v1/chat/completions`) and **Anthropic** (`/v1/messages`) endpoints, protected by a LAN API key (`./bin/wllm show-key` prints it; pass `--local` for localhost-only without a key). OpenAI/Anthropic-compatible coding agents, monitoring tools (`/health`, `/metrics`), and other devices on your local network connect to `http://<host-ip>:8095` without changing client settings when you switch models.

---

## What the Default Settings Do

When you run a command like `./bin/wllm desktop qwen4` with no extra flags, everything below is already turned on and tuned for `white`:

- **Hardware tuning is baked in:** All RX 7800 XT GPU and Ryzen 5700X CPU speedups are built into the engine automatically — no environment variables or manual tuning needed.
- **Speculative drafting is on (`DFlash2` + repeated-edit lookup):** A tiny helper model predicts several words ahead and the main model verifies them in one step. On Qwen4, it uses an agent-tuned drafter (`DFlash2-Agent`) plus repeated-edit lookup (`--lookup-edit`, up to `+13%` faster on bulk file edits) that massively speed up coding, refactors, and tool calls with **zero loss in answer quality** (only exact target tokens are accepted).
- **256K context window (`262,144` tokens):** Large enough for full multi-file codebases and long conversations, while keeping Qwen4 fitting 100% inside GPU memory in Max Mode. (Qwen4 can stretch to 1 million tokens anytime with one flag.)
- **Desktop & memory protection:** Because `white` has no swap, Desktop Mode reserves `2 GB` of GPU memory for Qwen4 (`3 GB` for Flash-Next), caps RAM usage on large models, runs a memory safety watchdog (`wllm-memguard`), and flushes file caches cleanly when you run `wllm down` so switching models stays smooth.
- **Text-only by default (Vision off):** Keeps ~1 GB of RAM free unless you ask for image reading.
- **Refusal-reduction filter (`cvec`) on by default** for all three Qwen4 profiles and non-abliterated Desktop Flash-Next (`flash-gyro-l`, `flash-iq3s`): reduces unnecessary refusals at runtime without degrading coding or reasoning quality.
- **Clean output guards:** Qwen4 sets `presence_penalty = 0` to prevent stray non-English character leaks, and every profile includes loop recovery so long thinking traces don't get stuck repeating themselves.

---

## Most Useful Flags & Everyday Recipes

You rarely need flags, but these cover almost every real-world adjustment. *(For the full list of advanced, benchmarking, and debugging flags, see [docs/REFERENCE.md](docs/REFERENCE.md).)*

| Flag | What It Does | Effect on Speed, Memory & Quality |
|---|---|---|
| **`--vision`** | Turns on image reading (screenshots, UI mockups, charts, diagrams, OCR). | Runs on CPU (**0 GPU memory**), uses ~1 GB RAM, takes ~1 s per image on Qwen4 (~4–5 s on Flash-Next). Text speed and quality are unchanged. |
| **`--context 1048576`** | Expands Qwen4 to its **native 1-million-token context** (massive repos, huge logs, whole books). | Uses ~8 GB extra RAM (~34 GB still free on Desktop). Slightly lowers Qwen4's GPU cache headroom at 1M, still very fast. *Use on Qwen4 only — keep Flash-Next at 256K.* |
| **`--vram-reserve N`** | Sets how much GPU memory (in MiB) stays free for your desktop (default `2048` on Qwen4, `3072` on Flash-Next). | Raise to `3072` or `4096` if gaming, watching hardware-accelerated video, or running heavy browser tabs alongside AI (slight speed dip for smoother desktop). Never set below `2048` on Desktop. |
| **`--no-cvec`** / **`--cvec`** | Turns the runtime refusal-reduction filter off (for stock model behavior) or forces it on. | Virtually zero effect on speed or memory; does not change weights. |
| **`--drafter mtp`** | Switches Qwen4's speed helper from the default agent-tuned drafter to Qwen4's built-in predictor. | Same exact answer quality; slightly better suited to pure creative/long-form prose, while the default drafter is much faster for coding and tool calls. |
| **`--mmap`** | Emergency low-RAM fallback for Flash-Next on Desktop (lets Linux manage memory instead of locking ~40 GB up front). | Noticeably slower, so only use it if you already have heavy apps open and don't want to close them. (Triggers automatically if free RAM is too low.) |
| **`--local`** / **`--port N`** | `--local` restricts access to this PC only (`127.0.0.1`, no API key needed); `--port` picks another port (default `8095`). | No effect on speed or quality. |

### Handy Copy-Paste Combos

```bash
# 1. Everyday coding, chat & agent work (fastest, ~42 GB RAM free)
./bin/wllm desktop qwen4

# 2. Reading screenshots, diagrams, or huge codebases/logs (Desktop, ~34 GB RAM free)
./bin/wllm desktop qwen4 --vision --context 1048576

# 3. Careful code reviews & precision-sensitive edits on Desktop (~35 GB RAM free)
./bin/wllm desktop qwen4-4bit

# 4. Hard debugging, architecture & sysadmin on Desktop (~11 GB RAM free)
./bin/wllm desktop flash-gyro-l

# 5. Playing video/games or heavy multitasking while keeping Qwen4 running
./bin/wllm desktop qwen4 --vram-reserve 3072
```

*(More specialized combos — like freeing an extra 20 GB of RAM on Qwen4, swapping to the stock RadixArk prose drafter, or running bit-exact parity checks — live in [docs/REFERENCE.md](docs/REFERENCE.md#4-advanced-and-technical-recipes).)*

---

## Which Model & Mode to Use (Best Use Cases)

The two model families complement each other rather than one strictly replacing the other:

- **Qwen4-35B-A3B** is **3–4× faster**, leaves **35–42 GB of RAM free**, handles **1M-token contexts**, reads images in ~1 second, and beats Flash-Next on multi-file software engineering (`DeepSWE`, `NL2Repo`, `Aider Polyglot`) and task automation. Its only tradeoff is slightly longer thinking traces and slightly lower scores on the hardest competition-style algorithms and graduate science.
- **Qwen3.8-Flash-Next** is a much larger 125B model that stays noticeably stronger on **hard algorithmic coding** (`FrontierCode`), **terminal & sysadmin tasks** (`Terminal Bench`), **graduate-level math/science** (`GPQA`), and gives **tighter, more concise reasoning**. The tradeoff is slower speed and much heavier RAM usage.

### Quick Pick by Task

| What You're Doing | Best Pick (Desktop) | Upgrade Pick (Logged-Out Max Mode) |
|---|---|---|
| **Writing code, building features & multi-file edits** | `wllm desktop qwen4` | `wllm up qwen4` *(100% on GPU)* |
| **Reviewing source code & catching subtle bugs** | `wllm desktop qwen4-4bit` *(or `flash-gyro-l` for deep architectural reviews)* | `wllm up flash-ud-iq4xs` |
| **Administering a machine, shell commands & diagnosing system issues** | `wllm desktop flash-gyro-l` *(strongest sysadmin reasoning)* — or `qwen4` for fast routine commands | `wllm up flash-ud-iq4xs` *(or `flash-iq3s` for faster turnaround)* |
| **Inspecting massive logs, whole repos, or giant docs** | `wllm desktop qwen4 --context 1048576` | `wllm up qwen4 --context 1048576` |
| **Researching online & running autonomous coding agents** | `wllm desktop qwen4` *(fastest tool-calling loop)* — or `qwen4-gyro` *(lower tool-call KL, >200 tok/s agent)* | `wllm up qwen4` *(or `wllm up qwen4-gyro`)* |
| **Reading screenshots, UI mockups, charts & OCR** | `wllm desktop qwen4 --vision` *(~1 s/image, 0 VRAM)* | `wllm up qwen4 --vision` |
| **Hard algorithms, tricky math/science, or when Qwen4 gets stuck** | `wllm desktop flash-gyro-l` | `wllm up flash-ud-iq4xs` |

### All 8 Profiles at a Glance

| Profile (`shortcut`) | Modes | What It Is & When to Pick It |
|---|---|---|
| **`qwen4-iq3xxs`** (`qwen4`) | Desktop & Max | **Default everyday workhorse.** Compact 3-bit Qwen4 that matches full-precision benchmarks while running almost entirely on the GPU. Best for daily coding, agents, web research, vision, and 1M-token contexts. |
| **`qwen4-gyro-l-fast`** (`qwen4-gyro`, `qwen4-gyro-l`) | Desktop & Max | **Tool-calling trellis Qwen4.** AgentionAI Hadamard-128 trellis 3-bit Qwen4 (`-44%` tool-call KL vs `IQ3_S`) with compact `Q4_K`/`Q5_K`/`Q6_K` dense weights: fits ~96% Max / ~82% Desktop on GPU (~41 GB RAM free), ~202–208 tok/s on coding agents and faster than `qwen4-4bit` on both Desktop and Max. |
| **`qwen4-ap-q4kxl`** (`qwen4-4bit`) | Desktop & Max | **High-precision 4-bit Qwen4.** Same features and 1M context as `qwen4`, with near-lossless 4-bit weights (`KL 0.0364`). Reach for this on careful code reviews, strict structured outputs, or subtle bug hunts while staying ~144–154 tok/s. |
| **`flash-gyro-l`** (`gyro`) | Desktop | **Smartest Desktop reasoning model** *(bare `wllm desktop` default)*. Best Desktop choice for hard debugging, system administration, architecture, and concise reasoning traces. |
| **`flash-iq3s`** (`iq3s`, `base`) | Desktop & Max | **Faster Flash-Next.** About 35% faster than `flash-gyro-l` on Desktop and nearly 80 tok/s in Max Mode. Good middle ground when you want Flash-Next's brain with quicker replies. |
| **`flash-iq3s-abliterated`** (`abliterated`) | Desktop & Max | Same speed and memory as `flash-iq3s`, using pre-abliterated weights (`cvec` off by default). |
| **`flash-ud-iq4xs`** (`ud`) | Max only | **Peak-precision Flash-Next** *(bare `wllm up` default)*. 4-bit abliterated 125B model — too big to share RAM with a running desktop, so reserved for logged-out Max Mode when maximum intelligence matters most. |
| **`flash-ud-iq4xs-unsloth`** (`unsloth`) | Max only | Same speed and memory as `flash-ud-iq4xs`, using the stock Unsloth weights instead of abliterated ones. |

---

## Current Measured Speeds on `white`

Two numbers matter when judging feel:
- **Writing speed (`tok/s` — tokens per second):** How fast answers stream back (`~1 token ≈ ¾ of a word`). Around `45–60 tok/s` is already faster than comfortable reading speed; `140–260 tok/s` feels almost instant.
- **Reading speed (`ppts` — prompt tokens per second):** How fast the model digests files, code, or logs you give it. At `4,000 ppts`, reading a `26,000`-token code dump takes ~6.5 seconds.

| Profile & Mode | Typical Writing (`tok/s`) | Coding / Agent Writing (`tok/s`) | Reading Speed (`5K–26K+` `ppts`) | Deep Context Writing (`tok/s`) | RAM Left Free |
|---|---:|---:|---:|---:|---:|
| **`qwen4`** — Desktop | **183** *(159 prose)* | **236** code *(pk 261)* · **254** agent *(260–268 tools)* | **3,600 – 4,100** | **241** @ `26K` · **182** @ `77K` | **~42 GB** *(~34 GB @ 1M)* |
| **`qwen4`** — Max `256K` *(all-GPU)* | **194 – 195** *(182 prose)* | **256 – 257** code *(pk 281)* · **293** bulk edits | **3,635 – 4,230** | **222** @ `26K` · **196** @ `77K` | **~42 GB** |
| **`qwen4`** — Max `1M` \* | **186** *(159 prose)* | **235** code *(pk 270)* | **3,320 – 4,015** *(3,470 @ 261K)* | **207** @ `26K` · **116** @ `261K` | **~34 GB** |
| **`qwen4-gyro`** — Desktop *(sim)* | **164** *(148 prose)* | **182** code *(pk 196)* · **207** agent *(222–227 tools)* | **2,785 – 3,185** | **181** @ `26K` | **~41 GB** |
| **`qwen4-gyro`** — Max `256K` | **165** *(150 prose)* | **188** code *(pk 204)* · **208** agent *(231–240 tools)* | **2,795 – 3,210** | **177** @ `26K` | **~41 GB** |
| **`qwen4-4bit`** — Desktop | **144** *(128 prose)* | **162** code *(pk 172)* · **168** agent *(168–200 tools)* | **3,340 – 3,880** | **144** @ `26K` | **~35 GB** |
| **`qwen4-4bit`** — Max | **154** *(137 prose)* | **174** code *(pk 180–183)* | **3,635 – 4,080** | **148 – 156** @ `26K` · **97** @ `77K` | **~36 GB** |
| **`flash-gyro-l`** — Desktop | **47 – 49** *(46–48 prose)* | **58 – 59** code *(pk 60–61)* | **1,110 – 1,410** | **38** @ `26K` | **~10 – 11 GB** |
| **`flash-iq3s`** — Desktop | **64** *(60 prose)* | **73** code *(pk 77)* | **930 – 1,790** | **43** @ `26K` | **~11 GB** |
| **`flash-iq3s`** — Max | **82** *(76 prose)* | **95 – 96** code *(pk 99–102)* | **1,675 – 2,160** | **52** @ `26K` · **46 – 48** @ `77K` | **~4.8 – 5.1 GB** |
| **`flash-ud-iq4xs`** — Max only | **63** *(60 prose)* | **72 – 74** code *(pk 75)* | **830 – 1,750** | **38 – 43** @ `26K` · **34 – 35** @ `102K+` | **~2.9 – 3.9 GB** |

*\* `qwen4` Max `1M` was measured before switching to `DFlash2-Agent` and the `2026-12-24`–`25` HIP/DFlash2/infra speedups (`qwen4` Desktop and `flash-iq3s` Desktop also pre-date those updates and inherit the same GPU speedups). All Max `256K` rows and `qwen4-gyro` Desk-sim reflect the current `2026-12-25` build (`flash-iq3s-abliterated` matches `flash-iq3s`, and `flash-ud-iq4xs-unsloth` matches `flash-ud-iq4xs`). Image encoding with `--vision` takes `~1.0 s` on Qwen4 and `~4.2–4.8 s` on Flash-Next (`0` VRAM).*

---

## Where to Go for More Detail

Everything technical, historical, or developer-focused lives in separate files so this README stays easy to scan:

| If You Want To... | Go Here |
|---|---|
| See every `wllm` flag, advanced recipes, baked engine defaults, build/test commands, or what changed vs. upstream Strata | [docs/REFERENCE.md](docs/REFERENCE.md) |
| Browse the full optimization timeline and every verified benchmark run | [docs/PROGRESS.md](docs/PROGRESS.md) |
| Dig into GPU/CPU bottlenecks and custom kernels for **Qwen4-35B-A3B** | [docs/THEORY-q4lite.md](docs/THEORY-q4lite.md) |
| Dig into GPU/CPU bottlenecks, optimization phases, and rejected experiments for **Qwen3.8-Flash-Next** | [docs/THEORY-flash-next.md](docs/THEORY-flash-next.md) · [docs/PLAN-flash-next.md](docs/PLAN-flash-next.md) |
| Check optional future ideas, new weight/drafter audits, and the upstream Strata watchlist | [docs/BACKLOG.md](docs/BACKLOG.md) |
