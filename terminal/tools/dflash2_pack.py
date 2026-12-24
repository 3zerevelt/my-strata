#!/usr/bin/env python3
"""Pack a DFlash2 drafter (safetensors or GGUF) into the engine's DF2P v1 runtime file.

    python tools/dflash2_pack.py model.safetensors config.json out.pack [--q8_0 | --q4_0] [--q4_0-selector]
    python tools/dflash2_pack.py --from-gguf in.gguf out.pack [--q8_0 | --hybrid | --q4_0] [--q4_0-selector] [--taps 19,23,27,31,35]
    python tools/dflash2_pack.py --convert-selector in.pack out.pack      (a finished Q4_0 pack: its bf16 selector codebooks become Q4_0, nothing else changes)

Format (little endian): "DF2P", u32 version (1), u32 index_len, a text index (padded with spaces so the data starts on a 4096 multiple), then
the tensors, each 256-byte aligned at its offset (from the end of the index).  Index lines: "cfg <key> <value>", "t <name> <dtype> <rows>
<cols> <offset> <bytes>" (a matrix [out][in] is rows x cols; a vector or codebook row set is the leading dims folded into rows), "end".
dtypes: "q8_0" (ggml Q8_0 blocks, 34 bytes per 32 values, rows of the weight matrix [out][in] one after the other: what the engine's
multi-column MMVQ reads), "f32" (norms, the two conv base kernels), "q4_0" (--q4_0: ggml Q4_0 blocks, 18 bytes per 32 values, the matrices only; the engine tiles them like Q8_0, see gemm4_kernel in
src/kernels/cuda/dflash2.cu), "bf16" (the selector's two codebooks: only gathered rows are read; with --q4_0-selector they are "q4_0" rows in block order, not tiled).
The matrices' quantization matches ggml's quantize_row_q8_0 (d = amax / 127, q = round(x / d), d stored as fp16); the research harness
(tools/dflash2/q8test.py) measured no acceptance loss from it.
"""
import sys
if sys.platform == "win32":
    # CPython 3.12's WMI helper (_wmi, behind platform.system() / uname()) takes an access violation in a worker thread when WMI refuses the
    # account (0x80041003) and the caller has already gone (DIAG-WINHOST-0216). Without _wmi, platform uses the registry and the environment.
    sys.modules["_wmi"] = None

import json
import os
import struct
from pathlib import Path

import numpy as np


class SafeTensors:
    """A .safetensors file read with numpy alone (no torch, no safetensors package: this runs on the person's PC, where neither is
    installed). The format is a little-endian u64 header length, a JSON header {name: {dtype, shape, data_offsets}}, then the raw data."""

    def __init__(self, path):
        self.path = path
        with open(path, "rb") as fh:
            (n,) = struct.unpack("<Q", fh.read(8))
            if n > (64 << 20):
                raise ValueError("not a safetensors file (header too large)")
            self.header = json.loads(fh.read(n))
        self.base = 8 + n
        self.header.pop("__metadata__", None)

    def raw(self, name):
        """-> (dtype string, shape, uint8 memmap of the tensor's bytes)"""
        info = self.header[name]
        lo, hi = info["data_offsets"]
        return info["dtype"], info["shape"], np.memmap(self.path, dtype=np.uint8, mode="r", offset=self.base + lo, shape=(hi - lo,))

    def get_float32(self, name):
        """-> float32 ndarray (bf16 and f16 tensors are widened exactly)"""
        dtype, shape, data = self.raw(name)
        if dtype == "BF16":
            return (np.frombuffer(data, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(shape)
        if dtype == "F16":
            return np.frombuffer(data, dtype=np.float16).astype(np.float32).reshape(shape)
        if dtype == "F32":
            return np.frombuffer(data, dtype=np.float32).reshape(shape).copy()
        raise ValueError("%s: unsupported dtype %s" % (name, dtype))

    def get_bf16_bits(self, name):
        dtype, shape, data = self.raw(name)
        if dtype != "BF16":
            raise ValueError("%s: expected BF16, found %s" % (name, dtype))
        return np.frombuffer(data, dtype=np.uint16).reshape(shape).copy()


def load_tensor(f, name):
    """-> float32 ndarray (bf16 tensors are widened exactly)"""
    return f.get_float32(name)


def raw_bf16(f, name):
    return np.ascontiguousarray(f.get_bf16_bits(name))


def quant_q8_0(w):
    """w: float32 [rows, cols], cols % 32 == 0 -> bytes of rows * cols/32 blocks (fp16 d, 32 int8)"""
    rows, cols = w.shape
    assert cols % 32 == 0
    b = w.reshape(rows, cols // 32, 32)
    amax = np.abs(b).max(axis=-1)
    d = amax / 127.0
    inv = np.where(d != 0, 1.0 / np.where(d == 0, 1, d), 0.0)
    q = np.rint(b * inv[..., None]).astype(np.int8)       # round half to even; ggml uses roundf (ties are measure-zero for these weights)
    out = np.empty((rows, cols // 32, 34), np.uint8)
    out[..., :2] = d.astype(np.float16).view(np.uint8).reshape(rows, cols // 32, 2)
    out[..., 2:] = q.view(np.uint8)
    return out.tobytes()


def quant_q4_0(w):
    """w: float32 [rows, cols], cols % 32 == 0 -> bytes of rows * cols/32 ggml Q4_0 blocks (fp16 d, 16 bytes: value i in the low nibble of byte i, value i + 16 in the high
    nibble).  ggml's quantize_row_q4_0_ref: d = (the value of largest magnitude) / -8, q = min(15, int(x / d + 8.5)); the scale is stored as fp16, q uses the float d."""
    rows, cols = w.shape
    assert cols % 32 == 0
    b = w.reshape(rows, cols // 32, 32).astype(np.float32)
    idx = np.abs(b).argmax(axis=-1)
    mx = np.take_along_axis(b, idx[..., None], axis=-1)[..., 0]
    d = mx / np.float32(-8.0)
    inv = np.where(d != 0, 1.0 / np.where(d == 0, 1, d), 0.0).astype(np.float32)
    q = np.minimum(15, (b * inv[..., None] + np.float32(8.5)).astype(np.int32)).astype(np.uint8)
    out = np.empty((rows, cols // 32, 18), np.uint8)
    out[..., :2] = d.astype(np.float16).view(np.uint8).reshape(rows, cols // 32, 2)
    out[..., 2:] = q[..., :16] | (q[..., 16:] << 4)
    return out.tobytes()


def pack(st_path, cfg_path, out_path, say=print, q4=False, q4_selector=False):
    """Write the engine's runtime file for the drafter in `st_path` (+ its config.json). Returns the number of bytes written."""
    with open(cfg_path, encoding="utf-8") as fh:
        cfg = json.load(fh)
    dc = cfg["dflash_config"]
    f = SafeTensors(st_path)
    tensors = []
    blobs = []

    def add(name, dtype, shape, data):
        tensors.append({"name": name, "dtype": dtype, "shape": list(shape), "bytes": len(data)})
        blobs.append(data)

    def mat(name, new=None):
        w = load_tensor(f, name)
        assert w.ndim == 2
        if q4:
            add(new or name, "q4_0", w.shape, quant_q4_0(w))
        else:
            add(new or name, "q8_0", w.shape, quant_q8_0(w))

    def vec(name, new=None):
        w = load_tensor(f, name)
        add(new or name, "f32", w.shape, np.ascontiguousarray(w, np.float32).tobytes())

    L = cfg["num_hidden_layers"]
    mat("fc.weight")
    vec("hidden_norm.weight")
    vec("norm.weight")
    for l in range(L):
        p = "layers.%d." % l
        for n in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj",
                  "mlp.down_proj", "attention_conv.kernel_projection", "mlp_conv.kernel_projection"):
            mat(p + n + ".weight")
        for n in ("input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm"):
            vec(p + n + ".weight")
        vec(p + "attention_conv.base_kernel")
        vec(p + "mlp_conv.base_kernel")
    mat("candidate_selector.hidden_projection.weight")
    for n in ("predecessor_codebook", "successor_codebook"):
        if q4_selector:   # --q4_0-selector: ggml Q4_0 rows in block order (NOT tiled): 8 blocks of 18 bytes a row of 256, the community GGUF's selector_* bytes
            w = load_tensor(f, "candidate_selector." + n)
            add("candidate_selector." + n, "q4_0", w.shape, quant_q4_0(w))
            continue
        a = raw_bf16(f, "candidate_selector." + n)
        add("candidate_selector." + n, "bf16", a.shape, a.tobytes())

    if cfg.get("hidden_size") == 2048 and dc.get("target_layer_ids") == [19, 23, 27, 31, 35]:
        src_label = "RadixArk/Qwen4-35B-A3B-Dflash2"
    else:
        src_label = "incoai/Qwen3.8-Flash-Next-DFlash2 a22a1744"
    meta = {
        "hidden": cfg["hidden_size"], "layers": L, "heads": cfg["num_attention_heads"], "kv_heads": cfg["num_key_value_heads"],
        "head_dim": cfg["head_dim"], "inter": cfg["intermediate_size"], "window": cfg["sliding_window"], "rope_theta": cfg["rope_parameters"]["rope_theta"],
        "eps": cfg["rms_norm_eps"], "block": dc["block_size"], "conv_group": dc["conv_group_size"], "conv_kernel": dc["conv_kernel_size"],
        "mask_token": dc["mask_token_id"], "rank": dc["selector_rank"], "top_k": dc["selector_top_k"], "taps": dc["target_layer_ids"],
        "vocab": cfg["vocab_size"], "source": src_label,
    }
    return _write_df2p(out_path, meta, tensors, blobs, say=say)


def convert_selector_q4(src_path, dst_path, say=print, rows_per_step=16384):
    """Rewrite a finished DF2P pack with the selector's two codebooks as Q4_0 rows: every other tensor's bytes are carried over unchanged, the two bf16 codebooks
    (tensors `candidate_selector.predecessor_codebook` / `successor_codebook`, [vocab x 256]) are widened exactly to float32 and quantized by quant_q4_0, which is
    ggml's quantize_row_q4_0_ref.  The result is byte-identical to `pack(..., q4=True, q4_selector=True)` from the same safetensors file (and the codebooks are the
    bytes of the community GGUF nazeshinjite/Qwen3.8-Flash-Next-DFlash2-GGUF, selector_predecessor / selector_successor).  Memory stays under ~300 MB: the codebooks go
    through `rows_per_step` rows at a time.  Returns the size written.  Needs only numpy, no network."""
    with open(src_path, "rb") as fh:
        if fh.read(4) != b"DF2P":
            raise ValueError("not a DF2P pack")
        version, index_len = struct.unpack("<II", fh.read(8))
        if version != 1:
            raise ValueError("unknown DF2P version %d" % version)
        index = fh.read(index_len).decode()
        base = 12 + index_len
        cfg_lines, tensors = [], []
        for line in index.split("\n"):
            w = line.split()
            if not w or w[0] == "end":
                continue
            if w[0] == "cfg":
                cfg_lines.append(line)
            elif w[0] == "t":
                tensors.append({"name": w[1], "dtype": w[2], "rows": int(w[3]), "cols": int(w[4]), "offset": int(w[5]), "bytes": int(w[6])})
        books = ("candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook")
        for t in tensors:
            if t["name"] in books:
                if t["dtype"] != "bf16":
                    raise ValueError("%s is already %s" % (t["name"], t["dtype"]))
                if t["cols"] % 32:
                    raise ValueError("%s: %d columns" % (t["name"], t["cols"]))
        off = 0
        for t in tensors:
            if t["name"] in books:
                t["new_bytes"] = t["rows"] * (t["cols"] // 32) * 18
                t["new_dtype"] = "q4_0"
            else:
                t["new_bytes"], t["new_dtype"] = t["bytes"], t["dtype"]
            off = (off + 255) & ~255
            t["new_offset"] = off
            off += t["new_bytes"]
        lines = list(cfg_lines)
        for t in tensors:
            lines.append("t %s %s %d %d %d %d" % (t["name"], t["new_dtype"], t["rows"], t["cols"], t["new_offset"], t["new_bytes"]))
        lines.append("end")
        js = ("\n".join(lines) + "\n").encode()
        js += b" " * ((-(len(js) + 12)) % 4096)
        with open(dst_path, "wb") as out:
            out.write(b"DF2P" + struct.pack("<II", 1, len(js)) + js)
            new_base = out.tell()
            for t in tensors:
                out.seek(new_base + t["new_offset"])
                fh.seek(base + t["offset"])
                if t["name"] not in books:
                    left = t["bytes"]
                    while left:
                        block = fh.read(min(left, 1 << 24))
                        if not block:
                            raise ValueError("%s: the pack is shorter than its index" % t["name"])
                        out.write(block)
                        left -= len(block)
                    continue
                for r0 in range(0, t["rows"], rows_per_step):
                    n = min(rows_per_step, t["rows"] - r0)
                    raw = np.frombuffer(fh.read(n * t["cols"] * 2), dtype=np.uint16)
                    if raw.size != n * t["cols"]:
                        raise ValueError("%s: the pack is shorter than its index" % t["name"])
                    w = (raw.astype(np.uint32) << 16).view(np.float32).reshape(n, t["cols"])
                    out.write(quant_q4_0(w))
            out.seek(new_base + off)        # the last tensor ends the file (the pack writer's size is base + off too)
            out.truncate(new_base + off)
    say("wrote %s: %d tensors, %.1f MB" % (dst_path, len(tensors), (new_base + off) / 1e6))
    return new_base + off


def _write_df2p(out_path, meta, tensors, blobs, say=print):
    # offsets: relative to the end of the (padded) index; 256-byte aligned
    off = 0
    for t in tensors:
        off = (off + 255) & ~255
        t["offset"] = off
        off += t["bytes"]
    lines = []
    for k, v in meta.items():
        if k == "taps":
            v = ",".join(str(x) for x in v)
        lines.append("cfg %s %s" % (k, str(v).replace(" ", "_")))
    for t in tensors:
        sh = t["shape"] + [1] * (2 - len(t["shape"])) if len(t["shape"]) < 2 else t["shape"]
        lines.append("t %s %s %d %d %d %d" % (t["name"], t["dtype"], int(np.prod(sh[:-1])), sh[-1], t["offset"], t["bytes"]))
    lines.append("end")
    js = ("\n".join(lines) + "\n").encode()
    js += b" " * ((-(len(js) + 12)) % 4096)
    with open(out_path, "wb") as o:
        o.write(b"DF2P" + struct.pack("<II", 1, len(js)) + js)
        base = o.tell()
        for t, b in zip(tensors, blobs):
            o.seek(base + t["offset"])
            o.write(b)
    say("wrote %s: %d tensors, %.1f MB" % (out_path, len(tensors), (base + off) / 1e6))
    return base + off


def _f32_to_bf16_bytes(w):
    """Round-to-nearest-even float32 ndarray -> bf16 uint16 bytes."""
    u = np.ascontiguousarray(w, dtype=np.float32).view(np.uint32)
    rounding = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    return ((u + rounding) >> np.uint32(16)).astype(np.uint16).tobytes()


def pack_from_gguf(gguf_path, out_path, say=print, mode="q8_0", q4_selector=False, taps_override=None, rows_per_step=16384):
    """Convert a llama.cpp-format DFlash2 GGUF (e.g. agentionai/Qwen4-35B-A3B-DFlash2-GGUF) into DF2P v1.

    mode:
      - "q8_0"   : all weight matrices as q8_0 (verbatim for GGUF Q8_0; lossless dequant->q8_0 for Q4_K/F16/BF16/F32)
      - "hybrid" : keep GGUF Q8_0 matrices verbatim as q8_0; quantize sub-8-bit GGUF matrices (e.g. Q4_K MLP) to q4_0
      - "q4_0"   : all weight matrices quantized to q4_0
    """
    if mode not in ("q8_0", "hybrid", "q4_0"):
        raise ValueError("unknown mode %r (expected q8_0 | hybrid | q4_0)" % (mode,))
    try:
        from gguf import GGMLQuantizationType, GGUFReader, dequantize
    except ImportError:
        gguf_py = Path(__file__).resolve().parents[2] / "engine/third_party/strata-gguf-py"
        if gguf_py.is_dir():
            sys.path.insert(0, str(gguf_py))
        from gguf import GGMLQuantizationType, GGUFReader, dequantize

    reader = GGUFReader(gguf_path)
    arch = reader.fields.get("general.architecture")
    if arch is None or arch.contents() != "dflash":
        raise ValueError("%s: expected general.architecture == 'dflash', got %r" % (gguf_path, arch.contents() if arch else None))

    def kv(key, default=None):
        f = reader.fields.get(key)
        return f.contents() if f is not None else default

    tmap = {t.name: t for t in reader.tensors}
    used = set()

    def take(gname):
        if gname not in tmap:
            raise KeyError("%s: missing expected GGUF tensor %r" % (gguf_path, gname))
        used.add(gname)
        return tmap[gname]

    def gshape(t):
        # GGUF stores dimensions inner-most first (reversed vs numpy/PyTorch [rows, cols]).
        return tuple(int(x) for x in t.shape[::-1])

    tensors = []
    blobs = []

    def add(name, dtype, shape, data):
        tensors.append({"name": name, "dtype": dtype, "shape": list(shape), "bytes": len(data)})
        blobs.append(data)

    def mat(gname, df_name):
        t = take(gname)
        sh = gshape(t)
        assert len(sh) == 2, "%s: expected 2D matrix, got %s" % (gname, sh)
        rows, cols = sh
        src_q8 = t.tensor_type == GGMLQuantizationType.Q8_0
        src_q4 = t.tensor_type == GGMLQuantizationType.Q4_0
        want_q4 = (mode == "q4_0") or (mode == "hybrid" and not src_q8)
        if not want_q4:
            if src_q8:
                raw = np.ascontiguousarray(t.data, dtype=np.uint8)
                expected = rows * (cols // 32) * 34
                assert raw.nbytes == expected, "%s: Q8_0 size mismatch (%d != %d)" % (gname, raw.nbytes, expected)
                add(df_name, "q8_0", sh, raw.tobytes())
            else:
                w = np.ascontiguousarray(dequantize(t.data, t.tensor_type), dtype=np.float32).reshape(sh)
                add(df_name, "q8_0", sh, quant_q8_0(w))
        else:
            if src_q4:
                raw = np.ascontiguousarray(t.data, dtype=np.uint8)
                expected = rows * (cols // 32) * 18
                assert raw.nbytes == expected, "%s: Q4_0 size mismatch (%d != %d)" % (gname, raw.nbytes, expected)
                add(df_name, "q4_0", sh, raw.tobytes())
            else:
                w = np.ascontiguousarray(dequantize(t.data, t.tensor_type), dtype=np.float32).reshape(sh)
                add(df_name, "q4_0", sh, quant_q4_0(w))

    def vec(gname, df_name):
        t = take(gname)
        sh = gshape(t)
        w = np.ascontiguousarray(dequantize(t.data, t.tensor_type), dtype=np.float32).reshape(sh)
        add(df_name, "f32", sh, w.tobytes())

    L = int(kv("dflash.block_count"))
    mat("fc.weight", "fc.weight")
    vec("enc.output_norm.weight", "hidden_norm.weight")
    vec("output_norm.weight", "norm.weight")

    layer_mats = (
        ("attn_q.weight", "self_attn.q_proj.weight"),
        ("attn_k.weight", "self_attn.k_proj.weight"),
        ("attn_v.weight", "self_attn.v_proj.weight"),
        ("attn_output.weight", "self_attn.o_proj.weight"),
        ("ffn_gate.weight", "mlp.gate_proj.weight"),
        ("ffn_up.weight", "mlp.up_proj.weight"),
        ("ffn_down.weight", "mlp.down_proj.weight"),
        ("attn_conv_proj.weight", "attention_conv.kernel_projection.weight"),
        ("ffn_conv_proj.weight", "mlp_conv.kernel_projection.weight"),
    )
    layer_vecs = (
        ("attn_norm.weight", "input_layernorm.weight"),
        ("ffn_norm.weight", "post_attention_layernorm.weight"),
        ("attn_q_norm.weight", "self_attn.q_norm.weight"),
        ("attn_k_norm.weight", "self_attn.k_norm.weight"),
        ("attn_conv_base", "attention_conv.base_kernel"),
        ("ffn_conv_base", "mlp_conv.base_kernel"),
    )
    for l in range(L):
        gp = "blk.%d." % l
        dp = "layers.%d." % l
        for g_suf, d_suf in layer_mats:
            mat(gp + g_suf, dp + d_suf)
        for g_suf, d_suf in layer_vecs:
            vec(gp + g_suf, dp + d_suf)

    # Verify fused df2_gemm launches (q/k/v and gate/up) have homogeneous weight dtypes.
    dt_by_name = {t["name"]: t["dtype"] for t in tensors}
    for l in range(L):
        dp = "layers.%d." % l
        qkv = {dt_by_name[dp + "self_attn." + x + "_proj.weight"] for x in ("q", "k", "v")}
        gu = {dt_by_name[dp + "mlp." + x + "_proj.weight"] for x in ("gate", "up")}
        if len(qkv) != 1 or len(gu) != 1:
            raise ValueError("layer %d has mixed dtypes in a fused df2_gemm launch (qkv=%s, gu=%s); use --q8_0 or --q4_0" % (l, qkv, gu))

    mat("selector_hidden.weight", "candidate_selector.hidden_projection.weight")
    for gname, df_name in (
        ("selector_predecessor.weight", "candidate_selector.predecessor_codebook"),
        ("selector_successor.weight", "candidate_selector.successor_codebook"),
    ):
        t = take(gname)
        sh = gshape(t)
        rows, cols = sh
        chunks = []
        if q4_selector and t.tensor_type == GGMLQuantizationType.Q4_0:
            raw = np.ascontiguousarray(t.data, dtype=np.uint8)
            expected = rows * (cols // 32) * 18
            assert raw.nbytes == expected, "%s: Q4_0 codebook size mismatch (%d != %d)" % (gname, raw.nbytes, expected)
            add(df_name, "q4_0", sh, raw.tobytes())
        else:
            for r0 in range(0, rows, rows_per_step):
                r1 = min(rows, r0 + rows_per_step)
                w = np.ascontiguousarray(dequantize(t.data[r0:r1], t.tensor_type), dtype=np.float32).reshape(r1 - r0, cols)
                chunks.append(quant_q4_0(w) if q4_selector else _f32_to_bf16_bytes(w))
            add(df_name, "q4_0" if q4_selector else "bf16", sh, b"".join(chunks))

    unused = sorted(set(tmap) - used)
    if unused:
        raise ValueError("%s: unmapped GGUF tensors: %s" % (gguf_path, unused))

    raw_taps = [int(x) for x in kv("dflash.target_layers")]
    if taps_override is not None:
        taps = [int(x) for x in taps_override]
    else:
        # llama.cpp stores 1-based dflash.target_layers (HF target_layer_ids + 1); DF2P expects 0-based layer ids.
        taps = [x - 1 for x in raw_taps]
        say("mapped GGUF 1-based dflash.target_layers %s -> DF2P 0-based taps %s" % (raw_taps, taps))

    rope_theta = kv("dflash.rope.freq_base")
    rope_theta = int(rope_theta) if float(rope_theta).is_integer() else float(rope_theta)
    eps = float("%.6g" % float(kv("dflash.attention.layer_norm_rms_epsilon")))
    tokens = kv("tokenizer.ggml.tokens")
    vocab = len(tokens) if tokens is not None else int(gshape(tmap["selector_predecessor.weight"])[0])
    org = kv("general.organization") or kv("general.author") or "gguf"
    name = kv("general.name") or os.path.basename(gguf_path)
    src_label = "%s/%s" % (str(org).strip(), str(name).strip())

    meta = {
        "hidden": int(kv("dflash.embedding_length")),
        "layers": L,
        "heads": int(kv("dflash.attention.head_count")),
        "kv_heads": int(kv("dflash.attention.head_count_kv")),
        "head_dim": int(kv("dflash.attention.key_length")),
        "inter": int(kv("dflash.feed_forward_length")),
        "window": int(kv("dflash.attention.sliding_window")),
        "rope_theta": rope_theta,
        "eps": eps,
        "block": int(kv("dflash.block_size")),
        "conv_group": int(kv("dflash.conv_group_size")),
        "conv_kernel": int(kv("dflash.conv_kernel_size")),
        "mask_token": int(kv("tokenizer.ggml.mask_token_id")),
        "rank": int(kv("dflash.selector_rank")),
        "top_k": int(kv("dflash.selector_top_k")),
        "taps": taps,
        "vocab": vocab,
        "source": src_label,
    }
    mat_counts = {}
    for t in tensors:
        mat_counts[t["dtype"]] = mat_counts.get(t["dtype"], 0) + 1
    say("GGUF pack mode=%s selector=%s dtypes=%s" % (mode, "q4_0" if q4_selector else "bf16", mat_counts))
    return _write_df2p(out_path, meta, tensors, blobs, say=say)


def main():
    argv = sys.argv[1:]
    if len(argv) == 3 and argv[0] == "--convert-selector":
        convert_selector_q4(argv[1], argv[2])
        return
    if "--from-gguf" in argv:
        rest = []
        mode = "q8_0"
        q4_selector = False
        taps_override = None
        i = 0
        while i < len(argv):
            a = argv[i]
            if a == "--from-gguf":
                i += 1
            elif a == "--q8_0":
                mode = "q8_0"
                i += 1
            elif a == "--hybrid":
                mode = "hybrid"
                i += 1
            elif a == "--q4_0":
                mode = "q4_0"
                i += 1
            elif a == "--q4_0-selector":
                q4_selector = True
                i += 1
            elif a == "--taps":
                if i + 1 >= len(argv):
                    sys.exit("error: --taps requires a comma-separated list of layer ids")
                taps_override = [int(x) for x in argv[i + 1].split(",") if x.strip()]
                i += 2
            elif a.startswith("--"):
                sys.exit("error: unknown flag %r\n\n%s" % (a, __doc__))
            else:
                rest.append(a)
                i += 1
        if len(rest) != 2:
            sys.exit(__doc__)
        pack_from_gguf(rest[0], rest[1], mode=mode, q4_selector=q4_selector, taps_override=taps_override)
        return
    flags = ("--q8_0", "--q4_0", "--q4_0-selector")
    args = [a for a in argv if a not in flags]
    if len(args) < 3:
        sys.exit(__doc__)
    q4_sel = "--q4_0-selector" in argv
    if "--q8_0" in argv:
        q4 = False
    else:
        q4 = "--q4_0" in argv or q4_sel
    pack(*args[:3], q4=q4, q4_selector=q4_sel)


if __name__ == "__main__":
    main()
