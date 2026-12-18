"""A mistral5 pack from an EXL3-INT8 checkpoint of Mistral 5 Nano (kusuriya-labs/shelf's exl3_int8 export, as in the
NemoChonk-Nano-95B-A7B-Preview-EXL3-INT8 repository: model-NNNNN-of-NNNNN[.int8_w32].safetensors, params.json,
tekken.json, quantization_config.json), for tools/convert/convert.py --checkpoint.  Fork-only: checkpoint_mistral5.py
reads Mistral's own MXFP4 release; this reads the same model under shelf's names and forms.

  experts          per MoE layer (and the MTP block's, last), n_expert blobs of [w1 (up) | w2 (down) | suh_u svh_u suh_d
                   svh_d]: each trellis's words as stored, tiles reordered output-major (tile (kt, nt) at nt * k/16 + kt),
                   then the four fp16 vectors as stored
  experts.layout   one `layer gu_type d_type offset blob_bytes` line per expert layer, the types 236 + 2 K (EXL3-INT8,
                   exl3_int8.py; K the bits per weight)
  gguf             checkpoint_mistral5's tensors under its names and types, from these sources:
                     - an EXL3-INT8 matrix (GDP and SDSA projections, shared experts, dense MLPs, the MTP input
                       projection): W = diag(suh) H inner H diag(svh) computed in double, then MXFP8 with the smallest
                       power-of-two scale per 32 values (one rounding from the double)
                     - the output head (int8 with an fp16 scale per 32 values): MXFP8 the same way from int8 * scale
                     - the token embedding (the same int8 form): BF16, int8 * scale rounded once
                     - every BF16 and F32 tensor as checkpoint_mistral5 takes it
  tokenizer/*, meta   as checkpoint_mistral5

Every expert of a layer must share its up and its down bitrate, and every `.mul1` marker must be exl3_int8.MUL24;
anything else is refused.  The checkpoint carries no vision tower.  Needs numpy.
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
import exl3_int8 as I
import model_sections as S

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from model_file import TENSOR_ALIGN, Stream  # noqa: E402

TYPE_BASE = 236          # engine type id of an EXL3-INT8 matrix: TYPE_BASE + 2 K (clear of STQ_P1_W18 217..227)
INT8_GROUP = 32          # values per fp16 scale of an int8_w32 tensor
ROWS_PER_JOB = 2048
EXPERTS_PER_JOB = 16
DTYPE = {"I16": "<i2", "F16": "<f2", "I32": "<i4", "I8": "i1", "BF16": "<u2", "F32": "<f4"}
ITEMSIZE = {"I16": 2, "F16": 2, "I32": 4, "I8": 1, "BF16": 2, "F32": 4, "U8": 1}
SHARD = re.compile(r"model-(\d+)-of-(\d+)(\.int8_w32)?\.safetensors")


def _read(loc, count=None, offset_items=0) -> np.ndarray:
    """A tensor (path, offset, dtype, shape, bytes) or `count` of its values from item `offset_items`."""
    p, off, dt, shape, n = loc
    size = ITEMSIZE[dt]
    if count is None:
        count = n // size
    return np.fromfile(p, dtype=DTYPE[dt], count=count, offset=off + offset_items * size)


class Checkpoint(M5.Checkpoint):
    """checkpoint_mistral5.Checkpoint of shelf's shards: params.json, tekken.json, quantization_config.json, every
    model-NNNNN-of-NNNNN shard, and the MUL24 marker on every EXL3 matrix."""

    def __init__(self, d):
        self.dir = pathlib.Path(d)
        for f in ("params.json", "tekken.json", "quantization_config.json"):
            if not (self.dir / f).is_file():
                raise S.ConvertError(f"{self.dir / f} not found")
        self.params = json.loads((self.dir / "params.json").read_text(encoding="utf-8"))
        self.quant = json.loads((self.dir / "quantization_config.json").read_text(encoding="utf-8"))
        self.files = sorted(p for p in self.dir.glob("model-*-of-*.safetensors") if SHARD.fullmatch(p.name))
        if not self.files:
            raise S.ConvertError(f"{self.dir}: no model-*-of-*.safetensors")
        want = int(SHARD.fullmatch(self.files[0].name).group(2))
        if sorted(int(SHARD.fullmatch(p.name).group(1)) for p in self.files) != list(range(1, want + 1)):
            raise S.ConvertError(f"{self.dir}: {len(self.files)} of {want} model shards")
        self.t: dict[str, tuple[str, int, str, list[int], int]] = {}
        for p in self.files:
            head, base = S.read_safetensors_header(p)
            for k, v in head.items():
                if k == "__metadata__":
                    continue
                a, b = v["data_offsets"]
                size = ITEMSIZE.get(v["dtype"])
                if size is None or size * int(np.prod(v["shape"], dtype=np.int64)) != b - a:
                    raise S.ConvertError(f"{k} in {p.name}: {v['dtype']} {v['shape']} in {b - a} bytes")
                self.t[k] = (str(p), base + a, v["dtype"], list(v["shape"]), b - a)
        self._check_markers()

    def _check_markers(self):
        for k, loc in self.t.items():
            if not k.endswith(".mul1"):
                continue
            if loc[2] != "I32" or loc[3]:
                raise S.ConvertError(f"{k} is {loc[2]} {loc[3]}, expected an I32 scalar")
            m = int(_read(loc)[0]) & 0xFFFFFFFF
            if m != I.MUL24:
                raise S.ConvertError(f"{k} holds {m:#x}, expected {I.MUL24:#x} (EXL3-INT8, mul24 placement)")

    def exl3(self, base: str, n_in: int, n_out: int):
        """The trellis, suh, svh of an EXL3-INT8 matrix of n_in inputs and n_out outputs; its bitrate in half bits."""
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

    def int8_w32(self, base: str, rows: int, cols: int):
        if cols % INT8_GROUP:
            raise S.ConvertError(f"{base}: {cols} columns are not whole groups of {INT8_GROUP}")
        return self.need(base + ".int8_w32", "I8", [rows, cols]), self.need(base + ".int8_w32_scales", "F16",
                                                                            [rows, cols // INT8_GROUP])


def _base(src: str) -> str:
    if not src.endswith(".weight"):
        raise S.ConvertError(f"{src}: not a weight")
    return src[: -len(".weight")]


class Plan(M5.Plan):
    """checkpoint_mistral5.Plan with the matrices read from their EXL3-INT8, int8_w32 or BF16 forms."""

    def mx(self, name, srcs, rows, cols, own=False):
        parts = []
        for s, r in zip(srcs, rows):
            b = _base(s)
            if b + ".trellis" in self.ck.t:
                tr, suh, svh, _ = self.ck.exl3(b, cols, r)
                parts.append(("exl3", (tr, suh, svh), r))
            elif b + ".int8_w32" in self.ck.t:
                parts.append(("i8", self.ck.int8_w32(b, r, cols), r))
            else:
                self.ck.need(s, "BF16", [r, cols])
                parts.append(("bf16", self.ck.t[s], r))
        how = "+".join(sorted({p[0] for p in parts}))
        self.add(name, "MXFP8", [sum(rows), cols], ("mx", parts, cols), "mxfp8_own_from_" + how)

    def bf16(self, name, src, shape):
        b = _base(src)
        if b + ".int8_w32" in self.ck.t:
            loc = self.ck.int8_w32(b, shape[0], shape[1])
            self.add(name, "BF16", shape, ("emb", loc, shape[0], shape[1]), "bf16_from_int8_w32")
            return
        super().bf16(name, src, shape)

    def jobs(self, spec):
        if spec[0] == "mx":
            _, parts, cols = spec
            for kind, loc, r in parts:
                for r0 in range(0, r, ROWS_PER_JOB):
                    yield ("mx_" + kind, loc, r0, min(r, r0 + ROWS_PER_JOB), cols)
        else:
            _, loc, rows, cols = spec
            for r0 in range(0, rows, ROWS_PER_JOB):
                yield ("emb", loc, r0, min(rows, r0 + ROWS_PER_JOB), cols)


def _exl3_rows(locs, r0: int, r1: int, cols: int) -> np.ndarray:
    """Rows [r0, r1) (outputs, whole 128-value blocks) of an EXL3-INT8 matrix as float64 [r1 - r0][cols]."""
    tr_loc, suh_loc, svh_loc = locs
    if r0 % X.HAD or r1 % X.HAD:
        raise S.ConvertError("an EXL3 row range is not whole 128-value blocks")
    kt, nt, words = tr_loc[3]
    tr = _read(tr_loc).reshape(kt, nt, words)[:, r0 // 16:r1 // 16, :]
    inner = I.reconstruct(tr).astype(np.float64)                     # [cols][r1 - r0]
    suh = _read(suh_loc).astype(np.float64)
    svh = _read(svh_loc, r1 - r0, r0).astype(np.float64)
    if not (np.isfinite(suh).all() and np.isfinite(svh).all()):
        raise S.ConvertError("a scale vector with a non-finite value")
    h = X.hadamard()
    w = (h @ inner.reshape(cols // X.HAD, X.HAD, r1 - r0)).reshape(cols, r1 - r0)
    w *= suh[:, None]
    w = (w.reshape(cols, (r1 - r0) // X.HAD, X.HAD) @ h).reshape(cols, r1 - r0)
    w *= svh[None, :]
    return w.T


def _int8_rows(locs, r0: int, r1: int, cols: int) -> np.ndarray:
    """Rows [r0, r1) of an int8_w32 tensor as float32, int8 * fp16 scale (exact)."""
    q_loc, s_loc = locs
    g = cols // INT8_GROUP
    q = _read(q_loc, (r1 - r0) * cols, r0 * cols).astype(np.float32).reshape(r1 - r0, g, INT8_GROUP)
    s = _read(s_loc, (r1 - r0) * g, r0 * g).astype(np.float32).reshape(r1 - r0, g, 1)
    if not np.isfinite(s).all():
        raise S.ConvertError("an int8_w32 scale is not finite")
    return (q * s).reshape(r1 - r0, cols)


def _bf16_rne(x: np.ndarray) -> bytes:
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype("<u2").tobytes()


def _job(args):
    kind = args[0]
    try:
        if kind == "experts":
            return _expert_job(args[1])
        _, loc, r0, r1, cols = args
        if kind == "mx_exl3":
            return M5.mxfp8_scaled(_exl3_rows(loc, r0, r1, cols).astype(np.float32), None)
        if kind == "mx_i8":
            return M5.mxfp8_scaled(_int8_rows(loc, r0, r1, cols), None)
        if kind == "mx_bf16":
            raw = _read(loc, (r1 - r0) * cols, r0 * cols).tobytes()
            return M5.mxfp8_scaled(M5.bf16_to_f32(raw, [r1 - r0, cols]), None)
        if kind == "emb":
            return _bf16_rne(_int8_rows(loc, r0, r1, cols))
    except S.ConvertError as e:
        return str(e)
    return f"unknown job {kind}"


def _expert_job(batch):
    """Blobs of some experts: per expert the w1 and w2 (trellis, suh, svh) reads."""
    out = []
    for label, mats in batch:
        tr, vec = [], []
        for tr_loc, suh_loc, svh_loc in mats:
            t = _read(tr_loc).reshape(tr_loc[3])
            tr.append(I.output_major(t).tobytes())
            for loc in (suh_loc, svh_loc):
                v = _read(loc)
                if not np.isfinite(v).all():
                    return f"{label}: a scale vector with a non-finite value"
                vec.append(v.tobytes())
        out += tr + vec
    return b"".join(out)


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
                f"blob [up | down | suh_u svh_u suh_d svh_d], no gate; EXL3-INT8 types {TYPE_BASE} + 2 K)\n")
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
        if any(k.startswith("vision_encoder.") for k in ck.t):
            die("this checkpoint carries a vision tower: the EXL3-INT8 route takes the language model only")
        g = M5.Geometry(ck.params)
        plan = Plan(ck, g, False)
        experts = Experts(ck, g)
        name = a.name or "Mistral-5-Nano EXL3-INT8"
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
            meta = {
                "format": "basalt",
                "version": 2,
                "name": name,
                "arch": M5.ARCH,
                "converter": {"tool": "tools/convert/convert.py", "route": "checkpoint_mistral5_exl3int8"},
                "sources": [{"path": p.name, "size": p.stat().st_size,
                             "fingerprint_sha256_first_last_64mib_and_size": fingerprint(p)} for p in ck.files],
                "gguf_kv": kv,
                "tensors": tens,
                "license": {"name": "Mistral 5 Ecosystem Open-Weight License"},
                "params": ck.params,
                "checkpoint": {
                    "dir": pathlib.Path(a.checkpoint).name,
                    "params_sha256": hashlib.sha256((ck.dir / "params.json").read_bytes()).hexdigest(),
                    "tekken_sha256": hashlib.sha256((ck.dir / "tekken.json").read_bytes()).hexdigest(),
                    "quantization_config_sha256":
                        hashlib.sha256((ck.dir / "quantization_config.json").read_bytes()).hexdigest(),
                    "experts_exl3_int8": "w1 / w2 trellis words as stored, tiles output-major; suh / svh fp16 as stored; "
                                         f"{experts.types()}",
                    "mxfp8_own_from_exl3": "W = diag(suh) H inner H diag(svh) in double, rounded once to E4M3 under the "
                                           "smallest power-of-two block-32 scale",
                    "mxfp8_own_from_i8": "int8 * fp16 scale (exact in float32), rounded once to E4M3 the same way",
                    "bf16_from_int8_w32": "int8 * fp16 scale (exact in float32), rounded once to BF16",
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
