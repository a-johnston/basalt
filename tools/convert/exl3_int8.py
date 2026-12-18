"""EXL3-INT8 (kusuriya-labs/shelf's EXL3 variant, tools/quantize/exl3_int8; MIT) in numpy: the reference decoder the
converter and the engine's EXL3-INT8 kernels are checked against.

The trellis, the suh / svh vectors and W = diag(suh) Hk inner Hn diag(svh) are EXL3's (exl3.py): the same tail-biting
stream of 256 steps a 16 x 16 tile, read as little-endian uint32 words most significant bit first, step t's state the
16 bits that end at its last bit. Two things differ:

  codebook   a state s is the int8  q = (bytesum(s * MUL24 mod 2^32) - 509) >> 2  (an arithmetic shift, so q is in
             -128 .. 127), and the weight is q * S_FIX, S_FIX = 4 * 887 / 2^17 = 887 / 2^15 (exact in float32)
  placement  step t is tile input 8 (t // 128) + t % 8 and tile output (t // 8) % 16: a run of 8 steps is one output
             against 8 consecutive inputs, the first 128 steps the inputs 0..7 and the last 128 the inputs 8..15

A checkpoint marks each matrix's codebook with its `.mul1` int32 scalar: MUL24 (0x00DCD12D) for this one. shelf's other
INT8 codebook (0x83DCD12D, the tensor-core placement) is not read here; a checkpoint with it is refused.
Needs numpy.
"""
from __future__ import annotations

import functools

import numpy as np

import exl3 as X

MUL24 = 0x00DCD12D
S_FIX = 887.0 / 32768.0          # 4 * 887 / 131072
Q_BIAS = 509


class Exl3Int8Error(Exception):
    pass


def _placement() -> np.ndarray:
    t = np.arange(256, dtype=np.int64)
    row = 8 * (t // 128) + t % 8       # input
    col = (t // 8) % 16                # output
    return row * 16 + col


PERM = _placement()                    # step -> tile element, input * 16 + output
PERM.setflags(write=False)


def bytesum(state: np.ndarray) -> np.ndarray:
    """bytesum(state * MUL24 mod 2^32), 0 .. 1020, read byte by byte (see exl3.mul1_bytesum for why)."""
    x = ((state.astype(np.uint64) * MUL24) & 0xFFFFFFFF).astype("<u4")
    return x.view(np.uint8).reshape(-1, 4).sum(axis=1, dtype=np.int64)


@functools.lru_cache(maxsize=None)
def q_table() -> np.ndarray:
    """The int8 weight code of each of the 65536 states."""
    q = (bytesum(np.arange(65536, dtype=np.uint32)) - Q_BIAS) >> 2
    t = q.astype(np.int8)
    t.setflags(write=False)
    return t


def tile_q(tiles: np.ndarray) -> np.ndarray:
    """uint16 [T, words] tiles -> the int8 code of every step, in step order, int8 [T, 256]."""
    return q_table()[X.tile_states(tiles)]


def reconstruct_q(trellis: np.ndarray) -> np.ndarray:
    """The inner matrix's int8 codes, [k, n] (row: input), of a trellis int16 [k/16, n/16, words]."""
    if trellis.ndim != 3:
        raise Exl3Int8Error(f"a trellis of shape {trellis.shape}")
    kt, nt, words = trellis.shape
    X.k2_of_words(words)
    q = tile_q(np.ascontiguousarray(trellis).reshape(kt * nt, words))   # [kt * nt, 256]
    out = np.empty((kt * nt, 256), np.int8)
    out[:, PERM] = q
    return out.reshape(kt, nt, 16, 16).transpose(0, 2, 1, 3).reshape(kt * 16, nt * 16)


def reconstruct(trellis: np.ndarray) -> np.ndarray:
    """The inner matrix, float32 [k, n] (exact: q * S_FIX)."""
    return reconstruct_q(trellis).astype(np.float32) * np.float32(S_FIX)


def weight(trellis: np.ndarray, suh: np.ndarray, svh: np.ndarray) -> np.ndarray:
    """W = diag(suh) Hk inner Hn diag(svh), float64 [k, n] (row: input)."""
    inner = reconstruct(trellis).astype(np.float64)
    k, n = inner.shape
    if k % X.HAD or n % X.HAD or suh.shape != (k,) or svh.shape != (n,):
        raise Exl3Int8Error(f"an EXL3-INT8 matrix of {k} x {n} with vectors {suh.shape} and {svh.shape}")
    h = X.hadamard()
    w = (h @ inner.reshape(k // X.HAD, X.HAD, n)).reshape(k, n)
    w *= suh.astype(np.float64)[:, None]
    w = (w.reshape(k, n // X.HAD, X.HAD) @ h).reshape(k, n)
    w *= svh.astype(np.float64)[None, :]
    return w


def output_major(trellis: np.ndarray) -> np.ndarray:
    """A trellis [k/16, n/16, words] as the engine stores it: tile (kt, nt) at nt * k/16 + kt."""
    return np.ascontiguousarray(trellis.transpose(1, 0, 2))
