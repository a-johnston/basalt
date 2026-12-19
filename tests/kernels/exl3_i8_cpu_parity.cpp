// tests/kernels/exl3_i8_cpu_parity.cpp - the EXL3-INT8 experts' CPU rows (exl3_cpu.hpp; fork-only), every ISA this CPU
// has, and the gateless (squared ReLU) EXL3 blob of both codebooks.
//
//     build/exl3_i8_cpu_parity            the checks below
//     build/exl3_i8_cpu_parity --bench    one Mistral 5 expert per ISA: us per call and GB/s of weights
//
// (a) the decoder: exl3_i8_q over every state, kExl3I8Perm, and exl3_dequant_inner on a 32 x 48 matrix at every bitrate
//     against checksums computed by tools/convert/exl3_int8.py (the converter's byte layout included).
// (b) a gateless expert at Mistral 5's geometry (768 -> 4096 -> 768, cap 16 and a cap that clamps), EXL3-INT8 at every
//     bitrate and mul1 at one, and a gated EXL3-INT8 expert, against the expert in double: each ISA within a tolerance,
//     every ISA bit for bit the scalar one, row ranges against the whole, a token alone against every position of every
//     group width; the pool's entry points (native_quant_act / native_gu_rows / native_quant_h / native_down_rows) the same.
// (c) the extremes: all codes -128 against every q at +-32767 (each block's integer at -2^29 + 2^22), and a mixed tile,
//     1 .. 8 tokens, every ISA bit for bit the scalar one and the all -128 case exact.
// (d) native_fmt: no mixing of codebooks in a layer; native_fmt_gateless's blob and tail.
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "exl3_reference.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace cpu = basalt::kernels::cpu;
namespace k = basalt::kernels;
using exl3_reference::bpw;
using exl3_reference::get_f16;
using exl3_reference::hadamard_d;
using exl3_reference::matrix_d;
using exl3_reference::put_f16;

namespace {

constexpr double kRelTol = 1e-3;
constexpr double kRowTol = 1e-2;
constexpr cpu::Exl3Isa kIsas[] = {cpu::Exl3Isa::scalar, cpu::Exl3Isa::avx2, cpu::Exl3Isa::avx512, cpu::Exl3Isa::neon};
constexpr int kRates[] = {2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16};
constexpr int NT = 3;

int decoder_checks() {
    int failures = 0;
    uint32_t qsum = 0;
    for (uint32_t s = 0; s < 65536; ++s) {
        const int q = cpu::exl3_i8_q(s);
        if (q < -128 || q > 127) { std::printf("  state %u: code %d out of int8\n", s, q); ++failures; }
        qsum += (s + 1) * (uint32_t) (q & 0xff);
    }
    if (qsum != 0x6af4fbc8u) { std::printf("  int8 codebook: checksum %08x, expected 6af4fbc8\n", qsum); ++failures; }
    uint32_t psum = 0;
    for (int t = 0; t < 256; ++t) psum += (uint32_t) (t + 1) * cpu::kExl3I8Perm[t];
    if (psum != 5307840u) { std::printf("  int8 placement: checksum %u, expected 5307840\n", psum); ++failures; }
    static const struct { int k2; uint32_t sum; } want[] = {
        {2, 0x08f6be03u}, {3, 0x08e5fa19u}, {4, 0x08b4d5cau}, {5, 0x08f659e1u}, {6, 0x0923b123u}, {7, 0x090df216u},
        {8, 0x08e93678u}, {10, 0x0915987bu}, {12, 0x08d9fe08u}, {14, 0x08a92d3du}, {16, 0x08d50bccu}};
    constexpr int n_in = 32, n_out = 48;
    for (const auto& w : want) {
        const int type = cpu::kExl3I8TypeBase + w.k2;
        std::vector<uint8_t> m(cpu::exl3_matrix_bytes(type, n_in, n_out));
        for (size_t i = 0; i < m.size(); ++i) m[i] = (uint8_t) (((i * 37 + 11) & 0xff) ^ (((i * i) >> 3) & 0xff));
        std::vector<float> inner((size_t) n_in * n_out);
        cpu::exl3_dequant_inner(type, m.data(), n_in, n_out, inner.data());
        uint32_t sum = 0;
        bool exact = true;
        for (size_t i = 0; i < inner.size(); ++i) {
            const float q = std::nearbyint(inner[i] / cpu::kExl3I8Scale);
            exact &= q * cpu::kExl3I8Scale == inner[i];
            sum += (uint32_t) (i + 1) * (uint32_t) ((int) q & 0xff);
        }
        if (sum != w.sum || !exact) {
            std::printf("  dequant at %s bpw: checksum %08x, expected %08x%s\n", bpw(w.k2).c_str(), sum, w.sum,
                        exact ? "" : " (not whole codes)");
            ++failures;
        }
    }
    std::printf("int8 decoder vs tools/convert/exl3_int8.py (the codebook, the placement, 11 bitrates): %s\n",
                failures ? "DIFFER" : "equal");
    return failures;
}

struct Expert {
    int ne = 0, nf = 0;
    bool gateless = false;
    float cap = 0.f;
    cpu::NativeFmt f;
    std::vector<uint8_t> blob;
    std::vector<float> g, u, d;   // inner matrices, [n_out][n_in]

    bool make(int gu_type, int d_type, int n_embd, int n_ff, float relu2_cap, std::mt19937& rng) {
        ne = n_embd;
        nf = n_ff;
        cap = relu2_cap;
        gateless = cap > 0.f;
        std::string err;
        if (!cpu::native_fmt(gu_type, d_type, ne, nf, f, err)) {
            std::printf("  native_fmt(%d, %d): %s\n", gu_type, d_type, err.c_str());
            return false;
        }
        if (gateless) cpu::native_fmt_gateless(f, cap);
        blob.assign(f.bytes, 0);
        const size_t tr = f.bytes - f.tail;
        for (size_t i = 0; i < tr; ++i) blob[i] = (uint8_t) rng();
        std::uniform_real_distribution<float> su(0.004f, 0.02f), sv(0.6f, 1.6f);
        uint8_t* v = blob.data() + tr;
        const std::vector<int> n = gateless ? std::vector<int>{ne, nf, nf, ne} : std::vector<int>{ne, nf, ne, nf, nf, ne};
        for (size_t m = 0; m < n.size(); ++m)
            for (int i = 0; i < n[m]; ++i, v += 2) put_f16(v, ((rng() & 1) ? -1.f : 1.f) * (m % 2 ? sv(rng) : su(rng)));
        if (v != blob.data() + f.bytes) {
            std::printf("  the vectors fill %td bytes of a %zu-byte tail\n", v - (blob.data() + tr), f.tail);
            return false;
        }
        if (!gateless) {
            g.resize((size_t) ne * nf);
            cpu::exl3_dequant_inner(f.gu_type, blob.data(), ne, nf, g.data());
        }
        u.resize((size_t) ne * nf);
        d.resize((size_t) ne * nf);
        cpu::exl3_dequant_inner(f.gu_type, blob.data() + f.up_off, ne, nf, u.data());
        cpu::exl3_dequant_inner(f.d_type, blob.data() + f.down_off, nf, ne, d.data());
        return true;
    }
    void ref(const float* x, double* y) const {
        const uint8_t* v = blob.data() + f.bytes - f.tail;
        std::vector<double> xd(x, x + ne), uu((size_t) nf), hh((size_t) nf);
        if (gateless) {
            matrix_d(u, v, v + 2 * ne, ne, nf, xd.data(), uu.data());
            for (int r = 0; r < nf; ++r) {
                const double t = std::max((double) cap * std::tanh(uu[(size_t) r] / cap), 0.0);
                hh[(size_t) r] = t * t;
            }
            matrix_d(d, v + 2 * (ne + nf), v + 2 * (ne + nf) + 2 * nf, nf, ne, hh.data(), y);
            return;
        }
        std::vector<double> gg((size_t) nf);
        matrix_d(g, v, v + 2 * ne, ne, nf, xd.data(), gg.data());
        matrix_d(u, v + 2 * (ne + nf), v + 2 * (2 * ne + nf), ne, nf, xd.data(), uu.data());
        for (int r = 0; r < nf; ++r) hh[(size_t) r] = gg[(size_t) r] / (1.0 + std::exp(-gg[(size_t) r])) * uu[(size_t) r];
        matrix_d(d, v + 4 * (ne + nf), v + 4 * (ne + nf) + 2 * nf, nf, ne, hh.data(), y);
    }
    // the CPU expert on `nt` tokens of x, up rows in `parts` ranges and down rows in parts + 1
    void run(cpu::Exl3Isa isa, const float* x, int nt, int parts, std::vector<float>& out) const {
        std::vector<float> ff((size_t) nt * nf);
        std::vector<const float*> xp((size_t) nt), hp((size_t) nt);
        std::vector<float*> fp((size_t) nt), op((size_t) nt);
        out.assign((size_t) nt * ne, 0.f);
        for (int t = 0; t < nt; ++t) {
            xp[(size_t) t] = x + (size_t) t * ne;
            fp[(size_t) t] = ff.data() + (size_t) t * nf;
            hp[(size_t) t] = fp[(size_t) t];
            op[(size_t) t] = out.data() + (size_t) t * ne;
        }
        for (int p = 0; p < parts; ++p)
            cpu::exl3_gu_rows(isa, f, blob.data(), xp.data(), nt, fp.data(), nf * p / parts, nf * (p + 1) / parts);
        for (int p = 0; p <= parts; ++p)
            cpu::exl3_down_rows(isa, f, blob.data(), hp.data(), nt, op.data(), ne * p / (parts + 1),
                                ne * (p + 1) / (parts + 1));
    }
};

struct Err { double max_abs = 0, rel = 0, row = 0; };
Err err_of(const std::vector<float>& a, const std::vector<double>& b, size_t row_len) {
    Err e;
    double n = 0, d = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double x = std::fabs((double) a[i] - b[i]);
        e.max_abs = std::max(e.max_abs, x);
        n += x;
        d += std::fabs(b[i]);
    }
    e.rel = n / (d + 1e-30);
    for (size_t t0 = 0; t0 < a.size(); t0 += row_len) {
        double mean = 0;
        for (size_t i = t0; i < t0 + row_len; ++i) mean += std::fabs(b[i]) / (double) row_len;
        for (size_t i = t0; i < t0 + row_len; ++i)
            e.row = std::max(e.row, std::fabs((double) a[i] - b[i]) / std::fmax(std::fabs(b[i]), mean + 1e-30));
    }
    return e;
}

void inputs(std::vector<float>& x, int nt, int n, std::mt19937& rng, float scale = 1.f) {
    std::normal_distribution<float> nd(0.f, scale);
    x.resize((size_t) nt * n);
    for (auto& v : x) v = nd(rng);
    for (int t = 0; t < nt; ++t) x[(size_t) t * n + n / 3] = scale * (60.f + (float) t);   // a dominant component
}

// One expert: every ISA against double, against scalar, in row ranges, in groups; the pool's entry points.
int parity(const char* name, int gu_type, int d_type, int ne, int nf, float cap, float x_scale, unsigned seed,
           bool groups) {
    std::mt19937 rng(seed);
    Expert ex;
    if (!ex.make(gu_type, d_type, ne, nf, cap, rng)) return 1;
    int failures = 0;
    std::vector<float> x;
    inputs(x, NT, ne, rng, x_scale);
    std::vector<double> want((size_t) NT * ne);
    for (int t = 0; t < NT; ++t) ex.ref(x.data() + (size_t) t * ne, want.data() + (size_t) t * ne);
    // a clamp that bites: some up values past the cap
    if (cap > 0.f && cap < 8.f) {
        std::vector<double> uu((size_t) nf), xd(x.begin(), x.begin() + ne);
        const uint8_t* v = ex.blob.data() + ex.f.bytes - ex.f.tail;
        matrix_d(ex.u, v, v + 2 * ne, ne, nf, xd.data(), uu.data());
        int over = 0;
        for (const double a : uu) over += a > cap;
        if (over == 0) { std::printf("  %s: no up value past the cap %.2f\n", name, cap); ++failures; }
    }
    std::vector<float> sc, got;
    ex.run(cpu::Exl3Isa::scalar, x.data(), NT, 1, sc);
    auto same = [&](const std::string& what, const float* a, const float* b, size_t n) {
        if (std::memcmp(a, b, n * sizeof(float)) != 0) {
            std::printf("  %s %s: DIFFER\n", name, what.c_str());
            ++failures;
        }
    };
    std::vector<float> pool;
    inputs(pool, cpu::kExl3MaxTokens, ne, rng, x_scale);
    std::memcpy(pool.data(), x.data(), (size_t) ne * sizeof(float));
    std::vector<float> alone;
    ex.run(cpu::Exl3Isa::scalar, pool.data(), 1, 1, alone);
    for (const cpu::Exl3Isa isa : kIsas) {
        const std::string n = cpu::exl3_isa_name(isa);
        if (!cpu::exl3_isa_ok(isa)) continue;
        ex.run(isa, x.data(), NT, 1, got);
        const Err e = err_of(got, want, (size_t) ne);
        const bool ok = e.rel < kRelTol && e.row < kRowTol;
        std::printf("%-28s %-6s vs double reference: max abs %.3e rel %.3e worst row %.3e %s\n", name, n.c_str(), e.max_abs,
                    e.rel, e.row, ok ? "ok" : "FAIL");
        failures += !ok;
        same(n + " vs scalar", got.data(), sc.data(), got.size());
        ex.run(isa, x.data(), NT, 4, got);
        same(n + " in row ranges vs whole", got.data(), sc.data(), got.size());
        if (!groups && isa == cpu::Exl3Isa::scalar) continue;
        for (int nt = 1; nt <= cpu::kExl3MaxTokens; ++nt)
            for (int p = 0; p < nt; ++p) {
                std::vector<float> grp((size_t) nt * ne);
                for (int t = 0; t < nt; ++t)
                    std::memcpy(grp.data() + (size_t) t * ne,
                                pool.data() + (size_t) (t == p ? 0 : (t < p ? t + 1 : t)) * ne, (size_t) ne * sizeof(float));
                ex.run(isa, grp.data(), nt, 1, got);
                same(n + " token alone vs at " + std::to_string(p) + " of " + std::to_string(nt),
                     got.data() + (size_t) p * ne, alone.data(), (size_t) ne);
            }
    }
    {   // the pool's entry points take the same path
        const cpu::NativeFmt& f = ex.f;
        std::vector<std::vector<uint8_t>> act(NT, std::vector<uint8_t>(f.act_bytes)), hq(NT, std::vector<uint8_t>(f.h_bytes));
        std::vector<std::vector<float>> ff(NT, std::vector<float>((size_t) nf));
        const void* a[NT];
        const void* hp[NT];
        float* fp[NT];
        float* op[NT];
        got.assign((size_t) NT * ne, 0.f);
        for (int t = 0; t < NT; ++t) {
            cpu::native_quant_act(f, x.data() + (size_t) t * ne, act[(size_t) t].data());
            a[t] = act[(size_t) t].data();
            fp[t] = ff[(size_t) t].data();
            op[t] = got.data() + (size_t) t * ne;
        }
        cpu::native_gu_rows(f, ex.blob.data(), a, NT, fp, 0, nf);
        for (int t = 0; t < NT; ++t) {
            cpu::native_quant_h(f, fp[t], hq[(size_t) t].data());
            hp[t] = hq[(size_t) t].data();
        }
        cpu::native_down_rows(f, ex.blob.data(), hp, NT, op, 0, ne);
        std::vector<float> top;
        ex.run(cpu::exl3_isa(), x.data(), NT, 1, top);
        same("native_gu_rows / native_down_rows vs the kernels", got.data(), top.data(), got.size());
    }
    return failures;
}

// All codes -128 (an all-zero trellis: state 0 is the code -128 at every bitrate) against q = +-32767 (a delta at the
// first input of each block), and a tile mixing the largest and smallest codes; 1 .. 8 tokens, alternately negated.
int extreme_checks() {
    constexpr int n_in = 1024, n_out = 64;
    int qmin = 0, qmax = 0, cmax = 0;
    for (int c = 0; c < 256; ++c) {
        const int q = cpu::exl3_i8_q((uint32_t) c * 0x0101u);
        if (q > qmax) { qmax = q; cmax = c; }
    }
    qmin = cpu::exl3_i8_q(0);
    int failures = 0;
    std::vector<uint8_t> one((size_t) 2 * n_in);
    for (int i = 0; i < n_in; ++i) put_f16(one.data() + 2 * i, 1.f);
    static cpu::Exl3Act act[2];
    for (int t = 0; t < 2; ++t) {
        std::vector<float> x((size_t) n_in, 0.f);
        for (int b = 0; b < n_in / 128; ++b) x[(size_t) 128 * b] = (t ? -1.f : 1.f) * (float) (b + 1);
        cpu::exl3_prep(cpu::Exl3Isa::scalar, x.data(), one.data(), n_in, act[t]);
        for (int b = 0; b < n_in / 128; ++b) failures += act[t].qs[b] != (t ? -1 : 1) * 128 * 32767;
    }
    const cpu::Exl3Act* ap[cpu::kExl3MaxTokens];
    for (int t = 0; t < cpu::kExl3MaxTokens; ++t) ap[t] = &act[t & 1];
    for (const int k2 : {2, 7, 8, 16}) {
        const int type = cpu::kExl3I8TypeBase + k2;
        std::vector<uint8_t> w(cpu::exl3_matrix_bytes(type, n_in, n_out));
        for (int fill = 0; fill < 2; ++fill) {
            const size_t tile = (size_t) 16 * k2;
            for (size_t i = 0; i < w.size(); ++i) w[i] = fill == 0 ? 0 : ((i / tile) & 1) ? (uint8_t) cmax : 0;
            // the scalar kernel's two tokens: every ISA and group width gives token t the output of token t % 2
            std::vector<float> ref((size_t) 2 * n_out);
            float* rp[2] = {ref.data(), ref.data() + n_out};
            cpu::exl3_rows(cpu::Exl3Isa::scalar, type, w.data(), n_in, ap, 2, rp, 0, n_out);
            for (const cpu::Exl3Isa isa : kIsas) {
                if (!cpu::exl3_isa_ok(isa)) continue;
                for (int nt = 1; nt <= cpu::kExl3MaxTokens; ++nt) {
                    std::vector<float> o((size_t) nt * n_out);
                    float* op[cpu::kExl3MaxTokens];
                    for (int t = 0; t < nt; ++t) op[t] = o.data() + (size_t) t * n_out;
                    cpu::exl3_rows(isa, type, w.data(), n_in, ap, nt, op, 0, n_out);
                    for (int t = 0; t < nt; ++t)
                        if (std::memcmp(op[t], rp[t & 1], (size_t) n_out * sizeof(float)) != 0) {
                            std::printf("  extreme %s k2 %d fill %d nt %d t %d: DIFFERS from scalar\n",
                                        cpu::exl3_isa_name(isa), k2, fill, nt, t);
                            ++failures;
                        }
                    if (fill == 0)   // every block: -128 * 32767 * 128 * d, d = (b + 1) / sqrt(128) / 32767
                        for (int t = 0; t < nt; ++t) {
                            double want = 0;
                            for (int b = 0; b < n_in / 128; ++b)
                                want += (double) qmin * 128 * (t % 2 ? -1 : 1) * (b + 1) / std::sqrt(128.0);
                            want *= (double) cpu::kExl3I8Scale;
                            for (int r = 0; r < n_out; ++r)
                                if (std::fabs(op[t][r] - want) > 1e-6 * std::fabs(want)) {
                                    std::printf("  extreme %s k2 %d nt %d t %d row %d: %.9g, expected %.9g\n",
                                                cpu::exl3_isa_name(isa), k2, nt, t, r, op[t][r], want);
                                    ++failures;
                                    break;
                                }
                        }
                }
            }
        }
    }
    std::printf("extreme codes (%d, %d) against q = +-32767, 1 .. 8 tokens: %s\n", qmin, qmax, failures ? "FAIL" : "ok");
    return failures;
}

int fmt_checks() {
    int failures = 0;
    cpu::NativeFmt f;
    std::string err;
    const int i8 = cpu::kExl3I8TypeBase + 6, m1 = cpu::kExl3TypeBase + 7;
    auto check = [&](const char* what, bool ok) {
        if (!ok) { std::printf("  %s\n", what); ++failures; }
    };
    check("native_fmt accepted an EXL3-INT8 up with a mul1 down", !cpu::native_fmt(i8, m1, 768, 4096, f, err));
    check("native_fmt accepted a mul1 up with an EXL3-INT8 down", !cpu::native_fmt(m1, i8, 768, 4096, f, err));
    check("type ids: int8 and mul1 apart",
          cpu::exl3_int8(i8) && !cpu::exl3_int8(m1) && cpu::exl3_supported(i8) && cpu::exl3_k2(i8) == 6 &&
              cpu::exl3_k2(cpu::kExl3I8TypeBase + 7) == 7 && !cpu::exl3_supported(cpu::kExl3I8TypeBase + 9) &&
              !cpu::exl3_supported(cpu::kExl3I8TypeBase + 17) && !cpu::exl3_supported(cpu::kExl3I8TypeBase + 1));
    const bool ok = cpu::native_fmt(i8, cpu::kExl3I8TypeBase + 7, 768, 4096, f, err);
    check("native_fmt refused an EXL3-INT8 layer", ok);
    if (ok) {
        cpu::native_fmt_gateless(f, 16.f);
        const size_t up = (size_t) 768 * 4096 * 6 / 16, down = (size_t) 4096 * 768 * 7 / 16;
        check("native_fmt_gateless: the blob is not [up | down | suh_u svh_u suh_d svh_d]",
              f.up_off == 0 && f.down_off == up && f.tail == (size_t) 4 * (768 + 4096) && f.bytes == up + down + f.tail &&
                  f.relu2_cap == 16.f);
    }
    std::printf("native_fmt: codebooks apart, the gateless blob: %s\n", failures ? "FAIL" : "ok");
    return failures;
}

void bench(cpu::Exl3Isa isa, int nt) {
    constexpr int ne = 8;
    std::mt19937 rng(1);
    std::vector<Expert> ex(ne);
    for (auto& e : ex) e.make(cpu::kExl3I8TypeBase + 6, cpu::kExl3I8TypeBase + 7, 768, 4096, 16.f, rng);
    std::vector<float> x, out;
    inputs(x, nt, 768, rng);
    const int it = isa == cpu::Exl3Isa::scalar ? 1 : 8;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < it; ++i)
        for (const auto& e : ex) e.run(isa, x.data(), nt, 1, out);
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / (it * ne);
    std::printf("bench Mistral 5 expert (3.0 / 3.5 bpw) %-6s %d token%s: %.1f us, %.2f GB/s of weights\n",
                cpu::exl3_isa_name(isa), nt, nt > 1 ? "s" : " ", us, (double) ex[0].f.bytes / (us * 1e3));
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--bench") {
        for (const cpu::Exl3Isa isa : kIsas)
            if (cpu::exl3_isa_ok(isa))
                for (const int nt : {1, 2, 4, 8}) bench(isa, nt);
        return 0;
    }
    int failures = decoder_checks() + extreme_checks() + fmt_checks();
    const int I8 = cpu::kExl3I8TypeBase;
    for (const int k2 : kRates) {
        const std::string n = "int8 gateless " + bpw(k2) + " bpw";
        failures += parity(n.c_str(), I8 + k2, I8 + k2, 768, 4096, 16.f, 1.f, 200 + (unsigned) k2, k2 == 6 || k2 == 7);
    }
    failures += parity("int8 gateless 3.0/3.5 bpw", I8 + 6, I8 + 7, 768, 4096, 16.f, 1.f, 300, true);
    failures += parity("int8 gateless clamped", I8 + 6, I8 + 7, 768, 4096, 0.75f, 8.f, 301, false);
    failures += parity("mul1 gateless 3.0/3.5 bpw", cpu::kExl3TypeBase + 6, cpu::kExl3TypeBase + 7, 768, 4096, 16.f, 1.f,
                       302, false);
    for (const int k2 : kRates) {   // every mul1 rate, as an ExLlamaV3 export of Mistral 5 carries them (fork-only)
        const std::string n = "mul1 gateless " + bpw(k2) + " bpw";
        failures += parity(n.c_str(), cpu::kExl3TypeBase + k2, cpu::kExl3TypeBase + k2, 768, 4096, 16.f, 1.f,
                           320 + (unsigned) k2, false);
    }
    failures += parity("int8 gated 3.0/3.5 bpw", I8 + 6, I8 + 7, 2560, 640, 0.f, 1.f, 303, false);
    std::printf("exl3_i8_cpu_parity: %d failures\n", failures);
    return failures ? 1 : 0;
}
