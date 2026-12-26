#!/usr/bin/env python3
"""Noise-controlled benchmark & regression harness for my-strata on white.

Drives serve/server.py on 127.0.0.1:8096 from a wllm declarative profile (or explicit config JSON),
with a MemAvailable watchdog, fixed 6-prompt greedy decode panel (2 code + 4 prose),
cold prefill panel, optional 3-needle exact deep-context gate, and engine log telemetry
recorded into bench/ledger.jsonl.

Usage:
  bench/bench_wllm.py run --profile flash-gyro-l --mode desktop --name p4-gyro --reps 6 --prefill 4900,12900 --long 25500
  bench/bench_wllm.py show
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import random
import re
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = REPO_ROOT / "bench"
LOGS_DIR = BENCH_DIR / "logs"
LEDGER = BENCH_DIR / "ledger.jsonl"
VENV_PY = REPO_ROOT / ".venv/bin/python"
TERMINAL_DIR = REPO_ROOT / "terminal"
WLLM_BIN = REPO_ROOT / "bin/wllm"
PORT = 8096
BASE_URL = f"http://127.0.0.1:{PORT}"

PROMPTS = [
    ("code", "Write a Python implementation of an LRU cache with O(1) get and put, with docstrings and tests."),
    ("prose", "Explain, step by step, how TCP congestion control works, including slow start and fast recovery."),
    ("prose", "Write a short story (about 600 words) about a lighthouse keeper who finds a message in a bottle."),
    ("prose", "Compare B-trees and LSM-trees for a write-heavy database workload. Use a table and give a recommendation."),
    ("code", "Write a bash script that backs up a directory to a timestamped tar.gz and keeps only the last 7 backups."),
    ("prose", "Summarise the causes and consequences of the 1929 stock market crash in five paragraphs."),
]
WORDS = (
    "river stone paper cloud engine garden silver market winter orange signal harbor violet "
    "candle forest mirror thunder copper meadow lantern"
).split()


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def meminfo_mib() -> tuple[int, int]:
    total = avail = 0
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemTotal:"):
                total = int(line.split()[1]) // 1024
            elif line.startswith("MemAvailable:"):
                avail = int(line.split()[1]) // 1024
    return total, avail


def vram_mib() -> int:
    for p in sorted(glob.glob("/sys/class/drm/card*/device/mem_info_vram_used")):
        try:
            return int(Path(p).read_text().strip()) // (1024 * 1024)
        except OSError:
            pass
    return -1


def gpu_state() -> dict:
    out: dict = {"vram_mib": vram_mib()}
    for p in sorted(glob.glob("/sys/class/drm/card*/device/hwmon/hwmon*/temp1_input")):
        try:
            out["edge_temp_c"] = round(int(Path(p).read_text().strip()) / 1000.0, 1)
            break
        except OSError:
            pass
    try:
        out["min_ttl_ms"] = int(Path("/sys/kernel/mm/lru_gen/min_ttl_ms").read_text().strip())
    except OSError:
        out["min_ttl_ms"] = None
    return out


def active_engine_pids() -> list[int]:
    names = ("strata-flash-next", "strata-qwen4", "strata-host", "strata")
    name_set = set(names)
    comm_set = name_set | {n[:15] for n in names}
    pids = []
    uid = os.getuid()
    for ent in os.listdir("/proc"):
        if not ent.isdigit():
            continue
        try:
            if os.stat(f"/proc/{ent}").st_uid != uid:
                continue
            exe_name = ""
            try:
                exe_target = os.readlink(f"/proc/{ent}/exe")
                if exe_target.endswith(" (deleted)"):
                    exe_target = exe_target[:-10]
                exe_name = os.path.basename(exe_target)
            except OSError:
                pass
            if exe_name in name_set:
                pids.append(int(ent))
                continue
            comm = Path(f"/proc/{ent}/comm").read_text().strip()
            if comm in comm_set:
                pids.append(int(ent))
        except OSError:
            continue
    return pids


def port_healthy(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as r:
            return r.status == 200
    except Exception:
        return False


def looping(text: str, n: int = 8, thresh: float = 0.5) -> bool:
    w = text.split()
    grams = [tuple(w[i:i + n]) for i in range(max(0, len(w) - n))]
    return len(grams) > 50 and 1.0 - len(set(grams)) / len(grams) > thresh


def post_chat(messages: list[dict], max_tokens: int, timeout: int = 900) -> dict:
    body = json.dumps({
        "model": "strata-local",
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()
    req = urllib.request.Request(
        f"{BASE_URL}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read().decode())
    dt = time.monotonic() - t0
    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    usage = data.get("usage") or {}
    timings = data.get("timings") or {}
    return {
        "wall_s": round(dt, 3),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "finish": data["choices"][0].get("finish_reason"),
        "timings": timings,
        "sha256_16": hashlib.sha256(content.encode()).hexdigest()[:16],
        "content_head": content[:120],
        "content": content,
        "loop": looping(content),
    }


def fetch_metrics() -> dict:
    try:
        with urllib.request.urlopen(f"{BASE_URL}/metrics", timeout=10) as r:
            return json.loads(r.read().decode())
    except Exception as e:
        return {"error": str(e)}


def make_haystack(target_tokens: int, seed: int = 42, needles: list[tuple[float, str]] | None = None) -> str:
    rng = random.Random(seed)
    n_words = max(200, int(target_tokens * 0.90))
    chunks = []
    pos_map = {int(frac * n_words): text for frac, text in (needles or [])}
    for i in range(n_words):
        if i in pos_map:
            chunks.append(f"\n[LOG ENTRY {i}: {pos_map[i]}]\n")
        chunks.append(WORDS[rng.randrange(len(WORDS))])
        if i % 24 == 23:
            chunks.append(".\n")
    return " ".join(chunks)


def latest_request_metrics(m: dict) -> dict:
    """Extract newest request stats from /metrics (`requests` is newest-first in serve/server.py)."""
    if not isinstance(m, dict):
        return {}
    reqs = m.get("requests") or []
    rec = reqs[0] if reqs else {}
    if not isinstance(rec, dict):
        return {}
    out = dict(rec)
    p_read = rec.get("prompt_read") or rec.get("prompt_tokens") or 0
    p_ms = rec.get("prompt_ms") or 0.0
    if p_read and p_ms > 0:
        out["prefill_tok_s"] = round(p_read / (p_ms / 1000.0), 1)
    if rec.get("first_engine_token_s") is not None:
        out["ttft_ms"] = round(float(rec["first_engine_token_s"]) * 1000.0, 1)
    return out


def parse_engine_log(text: str) -> dict:
    out: dict = {}
    if m := re.search(r"strata: white\([^\n]+", text):
        out["white_defaults"] = m.group(0)
    if m := re.search(r"strata generate: expert cache \d+ slots[^\n]*", text):
        out["expert_cache"] = m.group(0)
    if m := re.search(r"DFlash2 drafter on \([^\n]*graphs captured in (\d+) ms[^\n]*", text):
        out["dflash2_capture_ms"] = int(m.group(1))
    # Final hipBLASLt summary line (ignore startup warmup launches=0 fallbacks=2)
    summaries = re.findall(r"hipBLASLt summary launches=(\d+) fallbacks=(\d+) unique_fallback_shapes=(\d+)", text)
    if summaries:
        launches, fallbacks, uniq = summaries[-1]
        out["hipblaslt_launches"] = int(launches)
        out["hipblaslt_fallbacks"] = int(fallbacks)
        out["hipblaslt_unique_fallback_shapes"] = int(uniq)
    else:
        out["hipblaslt_fallbacks"] = 0
    pauses = [int(x) for x in re.findall(r"paused the GPU for (\d+) ms", text)]
    out["gpu_pause_count"] = len(pauses)
    out["gpu_pause_total_ms"] = sum(pauses)
    if m := re.search(r"resident RAM:[^\n]+", text, re.I):
        out["resident_ram"] = m.group(0)
    if m := re.search(r"hipBLASLt[^\n]+loaded[^\n]+", text, re.I):
        out["hipblaslt_loaded"] = m.group(0)
    return out


class MemWatchdog:
    def __init__(self, floor_mib: int, proc_ref: list[subprocess.Popen]):
        self.floor_mib = floor_mib
        self.proc_ref = proc_ref
        self.stop_ev = threading.Event()
        self.min_avail_mib = 1 << 30
        self.triggered = False
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_ev.set()
        self.thread.join(timeout=3)

    def _run(self):
        while not self.stop_ev.is_set():
            _, avail = meminfo_mib()
            if avail < self.min_avail_mib:
                self.min_avail_mib = avail
            if avail < self.floor_mib:
                self.triggered = True
                log(f"WATCHDOG: MemAvailable={avail} MiB < {self.floor_mib} MiB -> SIGKILL")
                for pid in active_engine_pids():
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except OSError:
                        pass
                if self.proc_ref:
                    try:
                        os.killpg(self.proc_ref[0].pid, signal.SIGKILL)
                    except OSError:
                        try:
                            self.proc_ref[0].kill()
                        except OSError:
                            pass
                return
            self.stop_ev.wait(1.0)


def run_bench(args: argparse.Namespace) -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d-%H%M%S")
    label = args.name or f"{args.profile or 'cfg'}-{ts}"
    log_file = LOGS_DIR / f"{label}-{ts}.log"

    eng_log: Path | None = None
    if args.config:
        cfg_path = Path(args.config).resolve()
    else:
        if not args.profile:
            log("ERROR: provide --profile or --config")
            sys.exit(2)
        cfg_path = LOGS_DIR / f"{label}-{ts}.json"
        wcmd = [str(WLLM_BIN), "desktop" if args.mode == "desktop" else "up", args.profile, "--dump-config", str(cfg_path), "--port", str(PORT)]
        if args.exact_ref:
            wcmd.append("--exact-ref")
        for kv in args.ab_env or []:
            wcmd += ["--ab-env", kv]
        if args.context is not None:
            wcmd += ["--context", str(args.context)]
        if args.vision:
            wcmd.append("--vision")
        if args.vram_reserve is not None:
            wcmd += ["--vram-reserve", str(args.vram_reserve)]
        if args.kv_resident is not None:
            wcmd += ["--kv-resident", str(args.kv_resident)]
        if args.ram_budget is not None:
            wcmd += ["--ram-budget", str(args.ram_budget)]
        if args.pcie_frac is not None:
            wcmd += ["--pcie-frac", str(args.pcie_frac)]
        if args.cpu_experts is not None:
            wcmd += ["--cpu-experts", str(args.cpu_experts)]
        if args.mmap:
            wcmd.append("--mmap")
        if args.drafter:
            wcmd += ["--drafter", args.drafter]
        if args.draft_model:
            wcmd += ["--draft-model", args.draft_model]
        if args.spec is not None:
            wcmd += ["--spec", str(args.spec)]
        if args.draft_conf is not None:
            wcmd += ["--draft-conf", str(args.draft_conf)]
        if args.profile_verify:
            wcmd.append("--profile-verify")
        if args.cvec is False:
            wcmd.append("--no-cvec")
        elif args.cvec is True:
            wcmd.append("--cvec")
        res = subprocess.run(wcmd)
        if res.returncode != 0:
            sys.exit(res.returncode)
        # Attach dedicated engine log file so engine diagnostics are always captured
        eng_log = LOGS_DIR / f"{label}-{ts}.engine.log"
        d = json.loads(cfg_path.read_text())
        d["log"] = str(eng_log)
        cfg_path.write_text(json.dumps(d, indent=2) + "\n")

    if active_engine_pids() or port_healthy(8095) or port_healthy(PORT):
        log("ERROR: another engine or server on :8095/:8096 is already running; stop it first ('wllm down').")
        sys.exit(2)

    os.sync()
    floor_mib = args.mem_floor if args.mem_floor is not None else (2500 if args.mode == "desktop" else 1500)
    pre_gpu = gpu_state()
    _, pre_ram = meminfo_mib()
    log(f"Starting {label} on :{PORT} (VRAM={pre_gpu['vram_mib']} MiB, RAM={pre_ram} MiB, min_ttl_ms={pre_gpu['min_ttl_ms']})")

    env = os.environ.copy()
    env["PYTHONPATH"] = str(TERMINAL_DIR)
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("STRATA_DROP_CACHE_ON_EXIT", "1")
    proc_ref: list[subprocess.Popen] = []
    wd = MemWatchdog(floor_mib, proc_ref)
    wd.start()

    f_log = open(log_file, "w")
    t_load0 = time.monotonic()
    cmd = [str(VENV_PY), "-m", "serve.server", "--engine", "strata", "--config", str(cfg_path), "--host", "127.0.0.1", "--port", str(PORT), "--offline"]
    if args.mode == "desktop":
        try:
            Path("/proc/self/oom_score_adj").write_text("1000\n")
        except OSError:
            pass
        cmd = [
            "systemd-run", "--user", "--scope", "--collect", "--quiet",
            f"--description=bench_wllm desktop ({label})",
            "--", *cmd,
        ]
    proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), env=env, stdout=f_log, stderr=subprocess.STDOUT, start_new_session=True)
    proc_ref.append(proc)

    result: dict = {
        "ts": ts,
        "name": label,
        "profile": args.profile,
        "mode": args.mode,
        "log": str(log_file),
        "pre_gpu": pre_gpu,
        "pre_ram_mib": pre_ram,
    }
    try:
        # Wait for ready
        deadline = time.monotonic() + 240
        ready = False
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"server exited early with rc={proc.returncode} (see {log_file})")
            try:
                with urllib.request.urlopen(f"{BASE_URL}/health", timeout=2) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                pass
            time.sleep(0.5)
        if not ready:
            raise RuntimeError(f"server did not become healthy in 240s (see {log_file})")

        result["load_s"] = round(time.monotonic() - t_load0, 2)
        _, loaded_ram = meminfo_mib()
        result["loaded_ram_mib"] = loaded_ram
        result["loaded_vram_mib"] = vram_mib()
        log(f"Ready in {result['load_s']}s (VRAM={result['loaded_vram_mib']} MiB, RAM avail={loaded_ram} MiB)")

        # Warmup prompt
        post_chat([{"role": "user", "content": "Say OK."}], max_tokens=16)

        # Short decode panel
        reps = min(args.reps, len(PROMPTS))
        short_rows = []
        for idx in range(reps):
            kind, prompt = PROMPTS[idx]
            r = post_chat([{"role": "user", "content": prompt}], max_tokens=args.max_tokens)
            recent = latest_request_metrics(fetch_metrics())
            dec_tps = recent.get("decode_tok_s")
            pp_tps = recent.get("prefill_tok_s")
            ttft_ms = recent.get("ttft_ms")
            row = {
                "idx": idx,
                "kind": kind,
                "comp_tok": r["completion_tokens"],
                "dec_tps": round(dec_tps, 2) if dec_tps else None,
                "pp_tps": round(pp_tps, 1) if pp_tps else None,
                "ttft_ms": round(ttft_ms, 1) if ttft_ms else None,
                "hit_rate": recent.get("hit_rate"),
                "pcie_share": recent.get("pcie_share"),
                "file_blobs": recent.get("file_blobs"),
                "drafts_acc": recent.get("drafts_accepted"),
                "drafts_off": recent.get("drafts_offered"),
                "sha16": r["sha256_16"],
                "loop": r["loop"],
                "finish": r["finish"],
            }
            short_rows.append(row)
            log(f"  short[{idx} {kind}]: dec={row['dec_tps']} tps  ttft={row['ttft_ms']} ms  tok={row['comp_tok']}  hit={row['hit_rate']}  file_blobs={row['file_blobs']}  sha={row['sha16']}")
        result["short"] = short_rows
        decs = [r["dec_tps"] for r in short_rows if r["dec_tps"]]
        code_decs = [r["dec_tps"] for r in short_rows if r["kind"] == "code" and r["dec_tps"]]
        prose_decs = [r["dec_tps"] for r in short_rows if r["kind"] == "prose" and r["dec_tps"]]
        result["summary"] = {
            "short_median_tps": round(statistics.median(decs), 2) if decs else None,
            "code_median_tps": round(statistics.median(code_decs), 2) if code_decs else None,
            "prose_median_tps": round(statistics.median(prose_decs), 2) if prose_decs else None,
        }

        # Cold prefill panel
        pp_rows = []
        if args.prefill:
            for sz in [int(x) for x in args.prefill.split(",") if x.strip()]:
                hay = make_haystack(sz, seed=100 + sz)
                r = post_chat([{"role": "user", "content": hay + "\nReply with the single word DONE."}], max_tokens=16)
                recent = latest_request_metrics(fetch_metrics())
                pp_tps = recent.get("prefill_tok_s")
                row = {
                    "target": sz,
                    "prompt_tokens": r["prompt_tokens"],
                    "pp_tps": round(pp_tps, 1) if pp_tps else None,
                    "prompt_ms": recent.get("prompt_ms"),
                    "wall_s": r["wall_s"],
                }
                pp_rows.append(row)
                log(f"  prefill({row['prompt_tokens']} tok): {row['pp_tps']} ppts ({row['wall_s']}s)")
        result["prefill"] = pp_rows

        # Deep-context 3-needle exact gate
        if args.long and args.long > 0:
            needles = [
                (0.15, "ALPHA_CODE is KESTREL-4918"),
                (0.50, "BETA_CODE is COBALT-7325"),
                (0.85, "GAMMA_CODE is QUARTZ-6042"),
            ]
            hay = make_haystack(args.long, seed=999, needles=needles)
            q = hay + "\nExtract the exact values of ALPHA_CODE, BETA_CODE, and GAMMA_CODE. Reply with only the three values."
            r = post_chat([{"role": "user", "content": q}], max_tokens=192)
            recent = latest_request_metrics(fetch_metrics())
            hits = sum(1 for tok in ("KESTREL-4918", "COBALT-7325", "QUARTZ-6042") if tok.lower() in r["content"].lower())
            result["long"] = {
                "prompt_tokens": r["prompt_tokens"],
                "pp_tps": round(recent.get("prefill_tok_s") or 0, 1),
                "dec_tps": round(recent.get("decode_tok_s") or 0, 2),
                "needles": f"{hits}/3",
                "wall_s": r["wall_s"],
                "reply": r["content"][:160],
            }
            log(f"  long({r['prompt_tokens']} tok): pp={result['long']['pp_tps']} ppts  dec={result['long']['dec_tps']} tps  needles={hits}/3")
    finally:
        wd.stop()
        # Signal serve.server first so it sends QUIT to the engine and runs STRATA_DROP_CACHE_ON_EXIT cleanly.
        try:
            proc.terminate()
            proc.wait(timeout=10)
        except Exception:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=5)
            except Exception:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except Exception:
                    pass
        f_log.close()

    result["min_avail_ram_mib"] = wd.min_avail_mib
    result["watchdog_triggered"] = wd.triggered
    combined_log = log_file.read_text(errors="replace")
    if eng_log and eng_log.is_file():
        combined_log += "\n" + eng_log.read_text(errors="replace")
        result["engine_log"] = str(eng_log)
    result["log_stats"] = parse_engine_log(combined_log)

    with open(LEDGER, "a") as f:
        f.write(json.dumps(result) + "\n")
    log(
        f"Done. Summary: {json.dumps(result['summary'])}  long={result.get('long')}  "
        f"min_ram={wd.min_avail_mib} MiB  fb={result['log_stats'].get('hipblaslt_fallbacks')} "
        f"(launches={result['log_stats'].get('hipblaslt_launches')})  "
        f"gpu_pauses={result['log_stats'].get('gpu_pause_count')}/{result['log_stats'].get('gpu_pause_total_ms')}ms"
    )


def show_ledger() -> None:
    if not LEDGER.is_file():
        print("No ledger yet.")
        return
    for line in LEDGER.read_text().splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        s = d.get("summary") or {}
        lng = d.get("long") or {}
        ls = d.get("log_stats") or {}
        print(
            f"{d['ts']}  {d['name']:24s}  short={s.get('short_median_tps')} (code={s.get('code_median_tps')}, prose={s.get('prose_median_tps')})  "
            f"long={lng.get('pp_tps')}/{lng.get('dec_tps')} ({lng.get('needles')})  min_ram={d.get('min_avail_ram_mib')}MiB  "
            f"fb={ls.get('hipblaslt_fallbacks')}  pauses={ls.get('gpu_pause_count', 0)}/{ls.get('gpu_pause_total_ms', 0)}ms"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("run")
    sp.add_argument("--profile", help="wllm profile name")
    sp.add_argument("--mode", choices=["desktop", "max"], default="desktop")
    sp.add_argument("--config", help="explicit server config JSON")
    sp.add_argument("--name", help="run label")
    sp.add_argument("--reps", type=int, default=6)
    sp.add_argument("--max-tokens", type=int, default=512)
    sp.add_argument("--prefill", default="4900,12900")
    sp.add_argument("--long", type=int, default=25500)
    sp.add_argument("--context", type=int, default=None)
    sp.add_argument("--vision", action="store_true")
    sp.add_argument("--vram-reserve", type=int, default=None)
    sp.add_argument("--kv-resident", type=int, default=None)
    sp.add_argument("--ram-budget", type=float, default=None)
    sp.add_argument("--pcie-frac", default=None)
    sp.add_argument("--cpu-experts", default=None)
    sp.add_argument("--mmap", action="store_true")
    sp.add_argument("--drafter", choices=["dflash2", "mtp", "off"], default=None)
    sp.add_argument("--draft-model", default=None)
    sp.add_argument("--spec", type=int, default=None)
    sp.add_argument("--draft-conf", type=float, default=None)
    sp.add_argument("--profile-verify", action="store_true")
    sp.add_argument("--mem-floor", type=int, default=None)
    sp.add_argument("--cvec", action=argparse.BooleanOptionalAction, default=None)
    sp.add_argument("--exact-ref", action="store_true")
    sp.add_argument("--ab-env", action="append")
    sp.set_defaults(fn=run_bench)

    sp_s = sub.add_parser("show")
    sp_s.set_defaults(fn=lambda _: show_ledger())

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
