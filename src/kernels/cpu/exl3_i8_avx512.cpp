// src/kernels/cpu/exl3_i8_avx512.cpp - the EXL3-INT8 rows (exl3_int8() types; fork-only) on AVX-512 (F + BW + VL + DQ
// + VNNI + VBMI, reached behind cpu_avx512_ok()).  See exl3_cpu.hpp for the format.
//
// The stream is EXL3's, so the states come from the mul1 kernel's tables (exl3_avx512_tables.hpp): a group g of 32
// steps (32 g .. 32 g + 31) is two vectors of 16 states, packed to 32 int16 weights where slot 8 L + m holds step
// 4 L + m (m < 4) or 16 + 4 L + m - 4.  The codebook is q = (bytesum(s * 0x00DCD12D) - 509) >> 2: one vpdpbusd from
// -509 and a shift.  The placement puts step t on input 8 (t / 128) + t % 8 and output (t / 8) % 16, so slot 8 L + m
// of group g is input 8 h + 4 (L % 2) + m % 4 (h = g / 4) and output 4 (g % 4) + L / 2 + 2 (m / 4): every group of a
// half meets the same arrangement of its tile's half of the activation (one vpermw of the input-order qi), and groups
// g and g + 4 feed the same four outputs.  The integers are exact and the float chain is rows_i8_scalar's (one fma a
// block, in order, then the scale), so both give the same bits.
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/compiler.hpp"

#include <cstdlib>
#include <immintrin.h>

namespace basalt::kernels::cpu::exl3_detail {
namespace {

#include "exl3_avx512_tables.hpp"

// The int8 codes of 16 states, as int32.
inline __m512i codes16(__m512i st) {
    const __m512i x = _mm512_mullo_epi32(st, _mm512_set1_epi32((int) kExl3I8Mul));
    return _mm512_srai_epi32(_mm512_dpbusd_epi32(_mm512_set1_epi32(-kExl3I8Bias), x, _mm512_set1_epi8(1)), 2);
}

// The activation arrangement of half h: slot 8 L + m holds tile input 8 h + 4 (L % 2) + m % 4.
struct ActIdx {
    alignas(64) int16_t v[2][32];
    constexpr ActIdx() : v() {
        for (int h = 0; h < 2; ++h)
            for (int s = 0; s < 32; ++s) v[h][s] = (int16_t) (8 * h + 4 * ((s / 8) % 2) + s % 4);
    }
};
constexpr ActIdx kActIdx;

// A quad's accumulator: lane 4 L + p sums slots 8 L + 2 p and + 1, output L / 2 + 2 (p / 2) of the quad.  The 16
// outputs of a block from its four quads: two folds put outputs 0, 1, 2, 3 of a quad in lanes 0, 8, 2, 10.
inline __m512i reduce4(const __m512i* acc) {
    __m512i c[4];
    for (int g = 0; g < 4; ++g) {
        const __m512i b = _mm512_add_epi32(acc[g], _mm512_shuffle_epi32(acc[g], _MM_PERM_CDAB));
        c[g] = _mm512_add_epi32(b, _mm512_shuffle_i32x4(b, b, _MM_SHUFFLE(2, 3, 0, 1)));
    }
    const __m512i ix = _mm512_setr_epi32(0, 8, 2, 10, 16, 24, 18, 26, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m512i d01 = _mm512_permutex2var_epi32(c[0], ix, c[1]);
    const __m512i d23 = _mm512_permutex2var_epi32(c[2], ix, c[3]);
    return _mm512_inserti64x4(d01, _mm512_castsi512_si256(d23), 1);
}

// Each int32 lane sums 32 products of |q| <= 128 and |a| <= 32767 (two a vpdpwssd, 8 tiles, 2 halves), and an output 4
// lanes: at most 536,854,528, far from saturation.
template<int NT, int SH>
void rows_i8_nt(int k2, const uint8_t* w, int n_in, const Exl3Act* const* a, float* const* out, int r0, int r1) {
    const Tables512& tb = tables512(k2);
    const int kt_n = n_in / 16;
    const size_t tile = (size_t) 16 * k2;
    const __m512i ix0 = _mm512_load_si512((const __m512i*) kActIdx.v[0]);
    const __m512i ix1 = _mm512_load_si512((const __m512i*) kActIdx.v[1]);
    alignas(64) int16_t qa[NT][8][2][32];   // a block's activations: token, tile, half
    alignas(64) int32_t quad[NT][4][16];
    for (int band = r0 / 16; band < r1 / 16; ++band) {
        const uint8_t* wb = w + (size_t) band * kt_n * tile;
        __m512 facc[NT];
        for (int t = 0; t < NT; ++t) facc[t] = _mm512_setzero_ps();
        for (int b = 0; b < kt_n / 8; ++b) {
            const uint8_t* bp = wb + (size_t) 8 * b * tile;
            for (int t = 0; t < NT; ++t)
                for (int i = 0; i < 8; ++i) {
                    const __m512i x = _mm512_castsi256_si512(
                        _mm256_loadu_si256((const __m256i*) (a[t]->qi + 16 * (8 * b + i))));
                    _mm512_store_si512((__m512i*) qa[t][i][0], _mm512_permutexvar_epi16(ix0, x));
                    _mm512_store_si512((__m512i*) qa[t][i][1], _mm512_permutexvar_epi16(ix1, x));
                }
            for (int gq = 0; gq < 4; ++gq) {
                __m512i acc[NT];
                for (int t = 0; t < NT; ++t) acc[t] = _mm512_setzero_si512();
                const __m512i mask16 = _mm512_set1_epi32(0xffff);
                for (int h = 0; h < 2; ++h) {
                    const int g = gq + 4 * h;
                    const Chunk512& lo = tb.c[2 * g];
                    const Chunk512& hi = tb.c[2 * g + 1];
                    const __m512i lo_bctl = _mm512_load_si512((const __m512i*) lo.bctl);
                    const __m512i lo_bshr = _mm512_load_si512((const __m512i*) lo.bshr);
                    const __m512i hi_bctl = _mm512_load_si512((const __m512i*) hi.bctl);
                    const __m512i hi_bshr = _mm512_load_si512((const __m512i*) hi.bshr);
                    const int lo0 = lo.boff[0], lo1 = lo.boff[1], hi0 = hi.boff[0], hi1 = hi.boff[1];
                    for (int i = 0; i < 8; ++i) {
                        __m512i st0, st1;
                        if (g == 0)
                            states32_512<SH, true>(bp + (size_t) i * tile, tile, lo0, lo1, hi0, hi1, lo_bctl, lo_bshr,
                                                   hi_bctl, hi_bshr, mask16, st0, st1);
                        else
                            states32_512<SH, false>(bp + (size_t) i * tile, tile, lo0, lo1, hi0, hi1, lo_bctl, lo_bshr,
                                                    hi_bctl, hi_bshr, mask16, st0, st1);
                        const __m512i w01 = _mm512_packs_epi32(codes16(st0), codes16(st1));
                        for (int t = 0; t < NT; ++t)
                            acc[t] = _mm512_dpwssd_epi32(acc[t], w01, _mm512_load_si512((const __m512i*) qa[t][i][h]));
                    }
                }
                for (int t = 0; t < NT; ++t) _mm512_store_si512((__m512i*) quad[t][gq], acc[t]);
            }
            for (int t = 0; t < NT; ++t) {
                const __m512i q4[4] = {_mm512_load_si512((const __m512i*) quad[t][0]),
                                       _mm512_load_si512((const __m512i*) quad[t][1]),
                                       _mm512_load_si512((const __m512i*) quad[t][2]),
                                       _mm512_load_si512((const __m512i*) quad[t][3])};
                facc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(reduce4(q4)), _mm512_set1_ps(a[t]->d[b]), facc[t]);
            }
        }
        for (int t = 0; t < NT; ++t)
            _mm512_storeu_ps(out[t] + 16 * band, _mm512_mul_ps(facc[t], _mm512_set1_ps(kExl3I8Scale)));
    }
}

template<int SH>
void rows_i8_sh(int k2, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0, int r1) {
    switch (nt) {
        case 1: rows_i8_nt<1, SH>(k2, w, n_in, a, out, r0, r1); break;
        case 2: rows_i8_nt<2, SH>(k2, w, n_in, a, out, r0, r1); break;
        case 3: rows_i8_nt<3, SH>(k2, w, n_in, a, out, r0, r1); break;
        case 4: rows_i8_nt<4, SH>(k2, w, n_in, a, out, r0, r1); break;
        case 5: rows_i8_nt<5, SH>(k2, w, n_in, a, out, r0, r1); break;
        case 6: rows_i8_nt<6, SH>(k2, w, n_in, a, out, r0, r1); break;
        case 7: rows_i8_nt<7, SH>(k2, w, n_in, a, out, r0, r1); break;
        default: rows_i8_nt<8, SH>(k2, w, n_in, a, out, r0, r1); break;
    }
}

}  // namespace

void rows_i8_avx512(int k2, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0,
                    int r1) {
    const int sh = tables512(k2).share;
    if (sh == 4) rows_i8_sh<4>(k2, w, n_in, a, nt, out, r0, r1);
    else if (sh == 2) rows_i8_sh<2>(k2, w, n_in, a, nt, out, r0, r1);
    else rows_i8_sh<1>(k2, w, n_in, a, nt, out, r0, r1);
}

}  // namespace basalt::kernels::cpu::exl3_detail
