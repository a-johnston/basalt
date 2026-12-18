"""exl3_int8.py against a bit-by-bit decoder written from the format's description (one state, one placement at a
time), on random tiles of every rate the format defines."""
import unittest

import numpy as np

import exl3 as X
import exl3_int8 as I


def slow_state(words_u32: np.ndarray, k2: int, t: int) -> int:
    """The 16 bits that start at ((t + 1) k2 / 2 - 16) mod the tile's bits, most significant bit of each little-endian
    uint32 word first."""
    nbits = 128 * k2
    p0 = ((t + 1) * k2 // 2 - 16 + nbits) % nbits
    s = 0
    for i in range(16):
        p = (p0 + i) % nbits
        bit = (int(words_u32[p // 32]) >> (31 - p % 32)) & 1
        s = (s << 1) | bit
    return s


def slow_q(state: int) -> int:
    x = (state * I.MUL24) & 0xFFFFFFFF
    b = (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + (x >> 24)
    return (b - 509) >> 2   # Python's >> on a negative int floors, as the arithmetic shift does


def slow_inner(trellis: np.ndarray) -> np.ndarray:
    kt, nt, words = trellis.shape
    k2 = words // 8
    out = np.zeros((16 * kt, 16 * nt), np.int64)
    for a in range(kt):
        for b in range(nt):
            w = np.ascontiguousarray(trellis[a, b]).view("<u2").view("<u4")
            for t in range(256):
                row, col = 8 * (t // 128) + t % 8, (t // 8) % 16
                out[16 * a + row, 16 * b + col] = slow_q(slow_state(w, k2, t))
    return out


class Exl3Int8Test(unittest.TestCase):
    def test_placement_is_a_permutation_of_runs(self):
        self.assertEqual(sorted(I.PERM.tolist()), list(range(256)))
        for t in range(256):
            self.assertEqual(I.PERM[t] // 16, 8 * (t // 128) + t % 8)
            self.assertEqual(I.PERM[t] % 16, (t // 8) % 16)

    def test_codebook(self):
        q = I.q_table()
        self.assertEqual(q.dtype, np.int8)
        self.assertGreaterEqual(int(q.min()), -128)
        self.assertLessEqual(int(q.max()), 127)
        for s in (0, 1, 2, 12345, 0x7FFF, 0x8000, 0xFFFF):
            self.assertEqual(int(q[s]), slow_q(s))
        self.assertEqual(int(q[0]), -128)   # bytesum 0: (0 - 509) >> 2 = floor(-127.25)
        self.assertEqual(I.S_FIX, 4 * 887 / 131072)
        self.assertEqual(float(np.float32(I.S_FIX)), I.S_FIX)

    def test_states_and_inner_against_the_slow_decoder(self):
        rng = np.random.default_rng(7)
        for k2 in X.K2_VALID:
            tr = rng.integers(-32768, 32768, size=(2, 3, 8 * k2), dtype=np.int64).astype(np.int16)
            st = X.tile_states(tr.reshape(-1, 8 * k2))
            w0 = np.ascontiguousarray(tr[0, 0]).view("<u2").view("<u4")
            for t in (0, 1, 2, 3, 7, 8, 127, 128, 129, 254, 255):
                self.assertEqual(int(st[0, t]), slow_state(w0, k2, t), f"k2 {k2} step {t}")
            np.testing.assert_array_equal(I.reconstruct_q(tr).astype(np.int64), slow_inner(tr), err_msg=f"k2 {k2}")

    def test_weight_is_the_transformed_inner(self):
        rng = np.random.default_rng(11)
        tr = rng.integers(-32768, 32768, size=(8, 8, 48), dtype=np.int64).astype(np.int16)
        suh = rng.choice([-1.0, 1.0], 128) * rng.uniform(0.5, 2, 128)
        svh = rng.choice([-1.0, 1.0], 128) * rng.uniform(0.5, 2, 128)
        h = X.hadamard()
        want = np.diag(suh) @ h @ (I.reconstruct_q(tr).astype(np.float64) * I.S_FIX) @ h @ np.diag(svh)
        np.testing.assert_allclose(I.weight(tr, suh, svh), want, rtol=1e-12, atol=1e-12)

    def test_output_major(self):
        tr = np.arange(2 * 3 * 48, dtype=np.int16).reshape(2, 3, 48)
        om = I.output_major(tr)
        self.assertEqual(om.shape, (3, 2, 48))
        np.testing.assert_array_equal(om[2, 1], tr[1, 2])


if __name__ == "__main__":
    unittest.main()
