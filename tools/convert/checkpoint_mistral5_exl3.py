"""A mistral5 pack from an ExLlamaV3 checkpoint of Mistral 5 Nano under Hugging Face transformers names (turboderp's
NemoChonk-Nano-95B-A7B-Preview-exl3: config.json with model_type nemochonk, tekken.json, quantization_config.json,
model-NNNNN-of-NNNNN.safetensors), for tools/convert/convert.py --checkpoint.  Fork-only; uses ExLlamaV3's mul1
codebook.

The tensors are read under the consolidated release's names (checkpoint_mistral5's plan): transformers' layer N is the
N-th mixer of hybrid_layer_pattern with the FFN after it, and the release names sublayers, an MoE under its mixer's
index and a dense MLP under its own (`release_name`).  params.json is rebuilt from config.json (`params_from_config`);
what config.json does not carry (the sigmoid routing, the mamba2 output gate, DSA sharing on the attention sublayers)
is Mistral 5 Nano's own, as checkpoint_mistral5.Geometry expects it.

  experts          per MoE layer (and the MTP block's, last), gateless blobs [w1 (up) | w2 (down) | suh_u svh_u suh_d
                   svh_d]: the trellis words as stored, tiles output-major, the vectors as stored; types 160 + 2 K
  gguf             checkpoint_mistral5's tensors under its names and types:
                     - an EXL3 matrix: W = diag(suh) H inner H diag(svh) in double (exl3.weight), rounded once to MXFP8
                       under the smallest power-of-two scale per 32 values where the plan takes MXFP8, to BF16 where it
                       takes BF16 (the latent projections)
                     - the token embedding (trellis rings and signs, exl3.embedding_rows): BF16, rounded once
                     - an F16 tensor: F32 (exact) or BF16 (rounded once) as the plan takes it
                     - every BF16 and F32 tensor as checkpoint_mistral5 takes it; the GDP's fused conv1d as its q, k, v
  tokenizer/*, meta   as checkpoint_mistral5

The vision tower and projector are not read.  Every tensor of the language model and the MTP block must have a place,
every expert of a layer must share its up and its down bitrate, and every `.mul1` marker must be exl3.MUL1_MULT;
anything else is refused.  Needs numpy.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing
import pathlib
import re
import sys
import tempfile
import time

import numpy as np

import checkpoint_mistral5 as M5
import exl3 as X
import exl3_checkpoint as XC
import model_sections as S

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from model_file import TENSOR_ALIGN, Stream  # noqa: E402

TYPE_BASE = 160          # engine type id of a mul1 EXL3 matrix: TYPE_BASE + 2 K
ROWS_PER_JOB = 2048
EXPERTS_PER_JOB = 16
DTYPE = {"I16": "<i2", "F16": "<f2", "I32": "<i4", "I8": "i1", "BF16": "<u2", "F32": "<f4"}
ITEMSIZE = {"I16": 2, "F16": 2, "I32": 4, "I8": 1, "BF16": 2, "F32": 4, "U8": 1}
SHARD = re.compile(r"model-(\d+)-of-(\d+)\.safetensors")
SKIP = re.compile(r"model\.(vision_tower|multi_modal_projector)\.")
MIXER = {"q_proj": "wq", "k_proj": "wk", "v_proj": "wv", "o_proj": "wo", "o_gate_proj": "wo_gate", "o_norm": "o_norm",
         "decay_proj": "w_decay", "beta_proj": "w_beta", "A_log": "decay.A_log", "dt_bias": "decay.dt_bias",
         "conv1d": "conv1d", "indexer_wq_b": "indexer.wq_b", "indexer_wk": "indexer.wk",
         "indexer_weights_proj": "indexer.weights_proj", "indexer_q_input_norm": "indexer.q_input_norm",
         "indexer_k_norm": "indexer.k_norm"}
FFN = {"gate": "gate", "router_biases": "router_biases", "routed_expert_down_proj": "routed_expert_down_proj",
       "routed_expert_up_proj": "routed_expert_up_proj", "routed_expert_norm": "routed_expert_norm",
       "shared_w1": "shared_experts.w1", "shared_w2": "shared_experts.w2",
       "shortcut_moe_pre_norm": "shortcut_moe_pre_norm", "shortcut_moe_reader": "shortcut_moe_reader",
       "w1": "ffn.ffn.w1", "w2": "ffn.ffn.w2"}
TOP = {"model.language_model.embed_tokens": "tok_embeddings", "model.language_model.norm": "norm",
       "model.language_model.wide_residual_readout": "wide_residual_readout", "lm_head": "output",
       "mtp.fc": "mtp_linear", "mtp.norm": "mtp_norm", "mtp.pre_fc_norm_embedding": "mtp_norm_e",
       "mtp.pre_fc_norm_hidden": "mtp_norm_h"}
LAYER = re.compile(r"(model\.language_model|mtp)\.layers\.(\d+)\.(.+)")


def release_name(name: str, pattern: str) -> str | None:
    """The consolidated release's name of a transformers tensor name; None for one the pack does not take."""
    if SKIP.match(name):
        return None
    for stem, to in TOP.items():
        if name.startswith(stem + "."):
            return to + name[len(stem):]
    m = LAYER.fullmatch(name)
    if not m:
        raise S.ConvertError(f"{name}: no place in a mistral5 pack")
    where, n, rest = m.group(1), int(m.group(2)), m.group(3)
    if where == "mtp":
        if n != 0:
            raise S.ConvertError(f"{name}: one MTP layer is expected")
        mixer = ffn = "mtp_layers.0."
    else:
        mixers = [i for i, c in enumerate(pattern) if c in "M*"]
        if n >= len(mixers):
            raise S.ConvertError(f"{name}: layer {n} of {len(mixers)}")
        i = mixers[n]
        after = pattern[i + 1] if i + 1 < len(pattern) else ""
        mixer = f"layers.{i}."
        ffn = f"layers.{i}." if after == "E" else f"layers.{i + 1}." if after == "-" else None
    head, _, tail = rest.partition(".")
    if head in ("attention_norm", "attention_connection"):
        return mixer + rest.replace("writer.retention_logit", "writer.discount.retention_logit")
    if head == "mixer":
        mod, _, part = tail.partition(".")
        if mod not in MIXER:
            raise S.ConvertError(f"{name}: an unknown mixer tensor")
        return mixer + "attention." + MIXER[mod] + ("." + part if part else "")
    if ffn is None:
        raise S.ConvertError(f"{name}: layer {n}'s mixer has no FFN after it in the pattern")
    if head in ("ffn_norm", "ffn_connection"):
        return ffn + rest.replace("writer.retention_logit", "writer.discount.retention_logit")
    if head == "ffn":
        mod, _, part = tail.partition(".")
        if mod == "experts":
            return ffn + tail
        if mod not in FFN:
            raise S.ConvertError(f"{name}: an unknown FFN tensor")
        return ffn + FFN[mod] + ("." + part if part else "")
    raise S.ConvertError(f"{name}: no place in a mistral5 pack")


def params_from_config(cfg: dict) -> dict:
    """The consolidated params.json's settings checkpoint_mistral5 reads, from a transformers config.json."""
    tc = cfg.get("text_config") or {}
    if cfg.get("model_type") != "nemochonk" or tc.get("model_type") != "nemochonk_text":
        raise S.ConvertError("config.json: a nemochonk model is expected")
    for key, want in (("ffn_type", "squared_relu"), ("moe_router_bias_space", "score"), ("moe_shortcut_pos1", True),
                      ("moe_expert_latent_rms_norm", True), ("mtp_norm_strategy", "megatron")):
        if tc.get(key) != want:
            raise S.ConvertError(f"config.json: {key} is {tc.get(key)!r}, expected {want!r}")
    for key in ("topk", "n_heads", "head_dim", "norm_eps"):   # the release names no DSA settings of the MTP block's own
        if f"mtp_dsa_{key}" in tc and tc[f"mtp_dsa_{key}"] != tc[f"dsa_{key}"]:
            raise S.ConvertError(f"config.json: mtp_dsa_{key} {tc[f'mtp_dsa_{key}']} is not dsa_{key} {tc[f'dsa_{key}']}")
    pattern = tc["hybrid_layer_pattern"]
    dsa = {"topk": tc["dsa_topk"], "n_heads": tc["dsa_n_heads"], "head_dim": tc["dsa_head_dim"],
           "norm_eps": tc["dsa_norm_eps"], "sharing": ",".join("full" if c == "*" else "off" for c in pattern)}
    prm = {
        "dim": tc["hidden_size"], "n_layers": len(pattern), "head_dim": tc["head_dim"],
        "hidden_dim": tc["intermediate_size"], "n_heads": tc["num_attention_heads"],
        "n_kv_heads": tc["num_key_value_heads"], "norm_eps": tc["rms_norm_eps"], "vocab_size": tc["vocab_size"],
        "max_position_embeddings": tc["max_position_embeddings"], "nope": "nope", "hybrid_layer_pattern": pattern,
        "layer_naming_convention": "megatron", "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": tc["squared_relu_tanh_clamp_scale"], "dsa": dsa,
        "moe": {"num_experts": tc["moe_num_experts"], "num_experts_per_tok": tc["moe_num_experts_per_tok"],
                "routed_scale": tc["moe_routed_scale"], "expert_hidden_dim": tc["moe_expert_hidden_dim"],
                "num_shared_experts": tc["moe_num_shared_experts"], "expert_latent_dim": tc["moe_expert_latent_dim"],
                "expert_latent_rms_norm": True, "shortcut_moe_pos1": True, "renorm_strategy": "NORMALIZED_SIGMOID",
                "router_bias_space": "score"},
        "gdp": {"n_qk_heads": tc["gdp_n_qk_heads"], "n_v_heads": tc["gdp_n_v_heads"],
                "qk_head_dim": tc["gdp_qk_head_dim"], "v_head_dim": tc["gdp_v_head_dim"],
                "conv_kernel_size": tc["gdp_conv_kernel_size"], "output_gate": "mamba2",
                "decay": {"activation": "softplus", "lower_bound": tc["gdp_decay_lower_bound"]},
                "num_householder": tc["gdp_num_householder"]},
        "residual": {"wide_residual": {"num_residuals": tc["wide_residual_num_streams"],
                                       "retention": {"max_forget": tc["wide_residual_max_forget"]}}},
    }
    if tc.get("mtp_num_hidden_layers"):
        prm["mtp"] = {"n_layers": tc["mtp_num_hidden_layers"], "depth": tc["mtp_depth"], "is_moe": tc["mtp_is_moe"],
                      "norm_strategy": tc["mtp_norm_strategy"], "shortcut_moe": tc["mtp_shortcut_moe"]}
    return prm


def _read(loc, count=None, offset_items=0) -> np.ndarray:
    """A tensor (path, offset, dtype, shape, bytes) or `count` of its values from item `offset_items`."""
    p, off, dt, shape, n = loc
    size = ITEMSIZE[dt]
    if count is None:
        count = n // size
    return np.fromfile(p, dtype=DTYPE[dt], count=count, offset=off + offset_items * size)


def _base(src: str) -> str:
    if not src.endswith(".weight"):
        raise S.ConvertError(f"{src}: not a weight")
    return src[: -len(".weight")]


def _bf16_rne(x: np.ndarray) -> bytes:
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype("<u2").tobytes()


def _output_major(trellis: np.ndarray) -> np.ndarray:
    """A trellis [k/16, n/16, words] as the engine stores it: tile (kt, nt) at nt * k/16 + kt."""
    return np.ascontiguousarray(trellis.transpose(1, 0, 2))


def _f16_to_bf16(raw: bytes) -> tuple[bytes, int]:
    """F16 values rounded once to BF16, and how many were not BF16 values already."""
    x = np.frombuffer(raw, dtype="<f2").astype(np.float32)
    out = _bf16_rne(x)
    back = (np.frombuffer(out, dtype="<u2").astype(np.uint32) << np.uint32(16)).view(np.float32)
    return out, int((back != x).sum())


class Checkpoint(M5.Checkpoint):
    """checkpoint_mistral5.Checkpoint of a transformers EXL3 checkpoint: every tensor under its release
    name (`orig` maps back), params rebuilt from config.json, the mul1 marker on every EXL3 matrix."""

    def __init__(self, d):
        self.dir = pathlib.Path(d)
        for f in ("config.json", "tekken.json", "quantization_config.json"):
            if not (self.dir / f).is_file():
                raise S.ConvertError(f"{self.dir / f} not found")
        self.config = json.loads((self.dir / "config.json").read_text(encoding="utf-8"))
        self.params = params_from_config(self.config)
        self.quant = json.loads((self.dir / "quantization_config.json").read_text(encoding="utf-8"))
        if self.quant.get("quant_method") != "exl3" or self.quant.get("codebook") != "mul1":
            raise S.ConvertError("quantization_config.json: an exl3 checkpoint with the mul1 codebook is expected")
        self.files = sorted(p for p in self.dir.glob("model-*-of-*.safetensors") if SHARD.fullmatch(p.name))
        if not self.files:
            raise S.ConvertError(f"{self.dir}: no model-*-of-*.safetensors")
        want = int(SHARD.fullmatch(self.files[0].name).group(2))
        if sorted(int(SHARD.fullmatch(p.name).group(1)) for p in self.files) != list(range(1, want + 1)):
            raise S.ConvertError(f"{self.dir}: {len(self.files)} of {want} model shards")
        pattern = self.params["hybrid_layer_pattern"]
        self.t, self.orig = {}, {}
        for p in self.files:
            head, base = S.read_safetensors_header(p)
            for k, v in head.items():
                if k == "__metadata__":
                    continue
                name = release_name(k, pattern)
                if name is None:
                    continue
                if name in self.t:
                    raise S.ConvertError(f"{k} and {self.orig[name]} are both {name}")
                a, b = v["data_offsets"]
                size = ITEMSIZE.get(v["dtype"])
                if size is None or size * int(np.prod(v["shape"], dtype=np.int64)) != b - a:
                    raise S.ConvertError(f"{k} in {p.name}: {v['dtype']} {v['shape']} in {b - a} bytes")
                self.t[name] = (str(p), base + a, v["dtype"], list(v["shape"]), b - a)
                self.orig[name] = k
        self.used: set[str] = set()
        self._check_markers()

    def _check_markers(self):
        for k, loc in self.t.items():
            if not k.endswith(".mul1"):
                continue
            if loc[2] != "I32" or loc[3]:
                raise S.ConvertError(f"{self.orig[k]} is {loc[2]} {loc[3]}, expected an I32 scalar")
            m = int(_read(loc)[0]) & 0xFFFFFFFF
            if m != X.MUL1_MULT:
                raise S.ConvertError(f"{self.orig[k]} holds {m:#x}, expected {X.MUL1_MULT:#x} (the mul1 codebook)")

    def need(self, name: str, dtype, shape=None):
        loc = super().need(name, dtype, shape)
        self.used.add(name)
        return loc

    def values(self, name: str, rows=None) -> np.ndarray:
        if self.t.get(name, (0, 0, ""))[2] != "F16":
            return super().values(name, rows)
        if rows is not None:
            raise S.ConvertError(f"{name}: an F16 tensor is read whole")
        return _read(self.t[name]).astype(np.float32).reshape(self.t[name][3])

    def exl3(self, base: str, n_in: int, n_out: int):
        """The trellis, suh, svh of an EXL3 mul1 matrix of n_in inputs and n_out outputs; its bitrate in half bits."""
        tr = self.need(base + ".trellis", "I16")
        if len(tr[3]) != 3 or tr[3][:2] != [n_in // 16, n_out // 16]:
            raise S.ConvertError(f"{base}.trellis: shape {tr[3]}, expected [{n_in // 16}, {n_out // 16}, words]")
        try:
            k2 = X.k2_of_words(tr[3][2])
        except X.Exl3Error as e:
            raise S.ConvertError(f"{base}.trellis: {e}") from e
        suh = self.need(base + ".suh", "F16", [n_in])
        svh = self.need(base + ".svh", "F16", [n_out])
        self.need(base + ".mul1", "I32", [])
        return tr, suh, svh, k2

    def unused(self) -> list[str]:
        return sorted(self.orig[k] for k in self.t if k not in self.used)


def _dense_dtype(ck, src: str, shape) -> str:
    return ck.need(src, ("BF16", "F16", "F32"), shape)[2]


class Plan(M5.Plan):
    """checkpoint_mistral5.Plan with the matrices read from their mul1 EXL3, F16, BF16 or F32 forms."""

    def mx(self, name, srcs, rows, cols, own=False):
        parts = []
        for s, r in zip(srcs, rows):
            b = _base(s)
            if b + ".trellis" in self.ck.t:
                tr, suh, svh, _ = self.ck.exl3(b, cols, r)
                parts.append(("mul1", (tr, suh, svh), r))
            else:
                parts.append(("dense", (self.ck.t[s], _dense_dtype(self.ck, s, [r, cols])), r))
        how = "+".join(sorted({p[0] if p[0] == "mul1" else p[1][1].lower() for p in parts}))
        self.add(name, "MXFP8", [sum(rows), cols], ("mx", parts, cols), "mxfp8_own_from_" + how)

    def bf16(self, name, src, shape):
        b = _base(src)
        if b + ".trellis" in self.ck.t and b + ".signs" in self.ck.t:
            tr = self.ck.need(b + ".trellis", "I16")
            sg = self.ck.need(b + ".signs", "F16")
            if tr[3][0] != shape[0] or sg[3] != [shape[1] // X.RING, X.RING] or shape[1] % X.RING:
                raise S.ConvertError(f"{b}: trellis {tr[3]} and signs {sg[3]} for an embedding of {shape}")
            try:
                X.ring_bits(tr[3][1], sg[3][0])
            except X.Exl3Error as e:
                raise S.ConvertError(f"{b}.trellis: {e}") from e
            self.add(name, "BF16", shape, ("rows", "emb", (tr, sg), shape[0], shape[1]), "bf16_from_exl3_rings")
        elif b + ".trellis" in self.ck.t:
            tr, suh, svh, _ = self.ck.exl3(b, shape[1], shape[0])
            self.add(name, "BF16", shape, ("rows", "mul1", (tr, suh, svh), shape[0], shape[1]), "bf16_from_exl3")
        elif self.ck.t.get(src, (0, 0, ""))[2] == "F16":
            self.ck.need(src, "F16", shape)
            self.add(name, "BF16", shape, lambda s=src: self._f16_bf16(s), "bf16_from_f16")
        else:
            M5.Plan.bf16(self, name, src, shape)

    def _f16_bf16(self, src):
        out, inexact = _f16_to_bf16(self.ck.raw(src))
        self.rounded = getattr(self, "rounded", 0) + inexact
        return out

    def bf16_cat(self, name, srcs, rows, cols, pad_to=0):
        if all(self.ck.t.get(s, (0, 0, "BF16"))[2] == "BF16" for s in srcs):
            M5.Plan.bf16_cat(self, name, srcs, rows, cols, pad_to)
            return
        for s, r in zip(srcs, rows):
            self.ck.need(s, ("BF16", "F16"), [r, cols])
        total = sum(rows)
        padded = (total + pad_to - 1) // pad_to * pad_to if pad_to else total

        def fn():
            parts = [self._f16_bf16(s) if self.ck.t[s][2] == "F16" else self.ck.raw(s) for s in srcs]
            parts.append(bytes(2 * cols * (padded - total)))
            return b"".join(parts)
        self.add(name, "BF16", [padded, cols], fn, "bf16")

    def f32(self, name, src, shape):
        self.ck.need(src, ("BF16", "F16", "F32"), shape)
        self.add(name, "F32", shape, lambda s=src: M5._f32(self.ck, s), "f32")

    def conv(self, name, srcs, rows, k):
        fused = srcs[0].replace("q_conv1d", "conv1d")
        if srcs[0] in self.ck.t or fused not in self.ck.t:
            M5.Plan.conv(self, name, srcs, rows, k)
            return
        self.ck.need(fused, "BF16", [sum(rows), 1, k])   # q, k, v rows in the order the plan concatenates them
        self.add(name, "F32", [sum(rows), k], lambda: M5._f32(self.ck, fused), "f32_from_fused_conv1d")

    def jobs(self, spec):
        if spec[0] == "mx":
            _, parts, cols = spec
            for kind, loc, r in parts:
                for r0 in range(0, r, ROWS_PER_JOB):
                    yield ("mx_" + kind, loc, r0, min(r, r0 + ROWS_PER_JOB), cols)
        else:
            _, kind, loc, rows, cols = spec
            for r0 in range(0, rows, ROWS_PER_JOB):
                yield ("bf16_" + kind, loc, r0, min(rows, r0 + ROWS_PER_JOB), cols)


def _dense_rows(loc, r0: int, r1: int, cols: int) -> np.ndarray:
    t, dt = loc
    raw = _read(t, (r1 - r0) * cols, r0 * cols)
    if dt == "BF16":
        return M5.bf16_to_f32(raw.tobytes(), [r1 - r0, cols])
    return raw.astype(np.float32).reshape(r1 - r0, cols)


def _expert_job(batch):
    """Blobs of some experts: per expert the w1 and w2 (trellis, suh, svh) reads."""
    out = []
    for label, mats in batch:
        tr, vec = [], []
        for tr_loc, suh_loc, svh_loc in mats:
            t = _read(tr_loc).reshape(tr_loc[3])
            tr.append(_output_major(t).tobytes())
            for loc in (suh_loc, svh_loc):
                v = _read(loc)
                if not np.isfinite(v).all():
                    return f"{label}: a scale vector with a non-finite value"
                vec.append(v.tobytes())
        out += tr + vec
    return b"".join(out)


def _job(args):
    kind = args[0]
    try:
        if kind == "experts":
            return _expert_job(args[1])
        _, loc, r0, r1, cols = args
        if kind == "mx_mul1":
            x = XC._exl3_rows(loc, r0, r1 - r0)
        elif kind == "mx_dense":
            x = _dense_rows(loc, r0, r1, cols)
        elif kind == "bf16_mul1":
            x = XC._exl3_rows(loc, r0, r1 - r0)
        elif kind == "bf16_emb":
            (tp, to, _, tshape, _), (sp, so, _, sshape, _) = loc
            tr = np.memmap(tp, dtype="<u2", mode="r", offset=to, shape=tuple(tshape))[r0:r1]
            signs = np.fromfile(sp, dtype="<f2", count=sshape[0] * sshape[1], offset=so).reshape(sshape)
            x = X.embedding_rows(np.ascontiguousarray(tr), signs)[:, :cols]
        else:
            return f"unknown job {kind}"
        if not np.isfinite(x).all():
            return "a non-finite value"
        return M5.mxfp8_scaled(x, None) if kind.startswith("mx_") else _bf16_rne(x)
    except (S.ConvertError, X.Exl3Error) as e:
        return str(e)


class Experts:
    """The `experts` section: per MoE layer (the MTP block's last) n_expert gateless blobs of [w1 | w2 | vectors]."""

    def __init__(self, ck: Checkpoint, g: M5.Geometry):
        self.ck, self.g = ck, g
        self.prefixes = [f"layers.{i}." for i in g.moe] + (["mtp_layers.0."] if g.mtp else [])
        self.layers, self.specs = [], []
        off = 0
        for li, p in enumerate(self.prefixes):
            k2s, specs = set(), []
            for e in range(g.n_expert):
                mats = []
                for role, n_in, n_out in (("w1", g.latent, g.ff_exp), ("w2", g.ff_exp, g.latent)):
                    tr, suh, svh, k2 = ck.exl3(f"{p}experts.{e}.{role}", n_in, n_out)
                    k2s.add((role, k2))
                    mats.append((tr, suh, svh))
                specs.append((f"{p}expert {e}", mats))
            up = sorted(k for r, k in k2s if r == "w1")
            dn = sorted(k for r, k in k2s if r == "w2")
            if len(up) != 1 or len(dn) != 1:
                raise S.ConvertError(f"{p}experts: up bitrates {[u / 2 for u in up]}, down {[d / 2 for d in dn]}; "
                                     "a layer takes one of each")
            gu, dt = TYPE_BASE + up[0], TYPE_BASE + dn[0]
            blob = (g.latent * g.ff_exp * up[0] // 16 + g.ff_exp * g.latent * dn[0] // 16 +
                    4 * (g.latent + g.ff_exp))
            self.layers.append((li, gu, dt, off, blob))
            self.specs.append(specs)
            off += blob * g.n_expert
        self.total = off

    def layout_text(self) -> bytes:
        head = (f"# experts v6: layer gu_type d_type offset blob_bytes (n_expert {self.g.n_expert}, total {self.total}; "
                f"blob [up | down | suh_u svh_u suh_d svh_d], no gate; EXL3 mul1 types {TYPE_BASE} + 2 K)\n")
        return (head + "".join(f"{l} {gu} {dt} {o} {b}\n" for l, gu, dt, o, b in self.layers)).encode()

    def jobs(self):
        for specs in self.specs:
            for e0 in range(0, len(specs), EXPERTS_PER_JOB):
                yield ("experts", specs[e0:e0 + EXPERTS_PER_JOB])

    def types(self) -> str:
        return ", ".join(sorted({f"up {gu} down {dt}" for _, gu, dt, _, _ in self.layers}))


def build(a, Job, fingerprint, die) -> None:
    import tokenizer
    out = pathlib.Path(a.out)
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    try:
        ck = Checkpoint(a.checkpoint)
        g = M5.Geometry(ck.params)
        plan = Plan(ck, g, False)
        experts = Experts(ck, g)
        left = ck.unused()
        if left:
            die(f"{len(left)} tensors of the checkpoint have no place in the pack, the first {left[:4]}")
        name = a.name or "Mistral-5-Nano EXL3"
        kv = M5.model_kv(ck, g, name, False)
        kv["general.file_type"] = experts.layers[0][1]
    except S.ConvertError as e:
        die(str(e))
    partial, w = S.stage_pack(out)
    job = Job(w)
    ok = False
    try:
        with tempfile.TemporaryDirectory() as tmp, multiprocessing.Pool(a.workers) as pool:
            tokenizer.extract_metadata(kv, pathlib.Path(tmp))
            print("writing sections:", flush=True)
            for p in sorted(q for q in (pathlib.Path(tmp) / "tokenizer").iterdir() if q.is_file()):
                job.file(f"tokenizer/{p.name}", p)

            def expert_chunks():
                for blob in S.bounded_imap(pool, _job, experts.jobs(), 8):
                    if isinstance(blob, str):
                        raise S.ConvertError(blob)
                    yield blob
            job.chunks("experts", expert_chunks())
            job.bytes("experts.layout", experts.layout_text())
            t = time.time()
            parts, tens = [], {}
            for name_, type_name, shape, fn, how in plan.items:
                nbytes = M5.Plan.type_bytes(type_name, shape)
                if isinstance(fn, tuple):
                    def chunks(spec=fn, label=name_):
                        for blob in S.bounded_imap(pool, _job, plan.jobs(spec), 8):
                            if isinstance(blob, str):
                                raise S.ConvertError(f"{label}: {blob}")
                            yield blob
                    parts.append(Stream(nbytes, chunks()))
                else:
                    data = fn()
                    if len(data) != nbytes:
                        raise S.ConvertError(f"{name_}: {len(data)} bytes, expected {nbytes}")
                    parts.append(data)
            offs = w.add_parts("gguf", parts, TENSOR_ALIGN)
            job._report("gguf", w.entries[-1][2], time.time() - t)
            for (name_, type_name, shape, _, how), off in zip(plan.items, offs):
                tens[name_] = {"type": type_name, "type_id": M5.TYPE_ID[type_name], "shape": list(reversed(shape)),
                               "bytes": M5.Plan.type_bytes(type_name, shape), "offset": off, "how": how}
            digest = {f: hashlib.sha256((ck.dir / f).read_bytes()).hexdigest()
                      for f in ("config.json", "tekken.json", "quantization_config.json")}
            meta = {
                "format": "basalt",
                "version": 2,
                "name": name,
                "arch": M5.ARCH,
                "converter": {"tool": "tools/convert/convert.py", "route": "checkpoint_mistral5_exl3"},
                "sources": [{"path": p.name, "size": p.stat().st_size,
                             "fingerprint_sha256_first_last_64mib_and_size": fingerprint(p)} for p in ck.files],
                "gguf_kv": kv,
                "tensors": tens,
                "license": {"name": "Mistral 5 Ecosystem Open-Weight License"},
                "params": ck.params,
                "checkpoint": {
                    "dir": pathlib.Path(a.checkpoint).name,
                    "config_sha256": digest["config.json"],
                    "tekken_sha256": digest["tekken.json"],
                    "quantization_config_sha256": digest["quantization_config.json"],
                    "exllamav3": ck.quant.get("version"),
                    "experts_exl3": "w1 / w2 trellis words as stored, tiles output-major; suh / svh fp16 as stored; "
                                    f"{experts.types()}",
                    "mxfp8_own_from_mul1": "W = diag(suh) H inner H diag(svh) in double, rounded once to E4M3 under the "
                                           "smallest power-of-two block-32 scale",
                    "bf16_from_exl3": "the same W rounded once to BF16",
                    "bf16_from_exl3_rings": "exl3.embedding_rows (ring scale x mul1 values, H256, signs), rounded once "
                                            "to BF16",
                    "f16_values_not_bf16": getattr(plan, "rounded", 0),
                },
            }
            job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    except S.ConvertError as e:
        die(str(e))
    finally:
        if not ok:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    S.publish_pack(partial, out, a.force)
    print(f"done: {len(job.rows)} sections, {out.stat().st_size / (1 << 30):.3f} GiB, {time.time() - job.t0:.1f} s -> {out}")
