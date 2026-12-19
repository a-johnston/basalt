// tests/kernels/exl3_i8_gpu_parity.cpp - the EXL3-INT8 experts and the gateless (squared ReLU) EXL3 experts on the GPU
// (exl3_kernels.hpp through native_expert_grouped; fork-only).
//
//     build/exl3_i8_gpu_parity            the checks below
//     build/exl3_i8_gpu_parity --bench    the grouped decode of Mistral 5's experts: us per call, GB/s of weights
//
// Per expert form (EXL3-INT8 gateless at Mistral 5's geometry, 768 -> 4096 -> 768 at cap 16, every bitrate; EXL3-INT8
// gated at 2560 x 640; mul1 gateless at 768 x 4096, every bitrate):
// (a) native_expert_layout + native_expert_gateless agree with native_fmt + native_fmt_gateless;
// (b) native_expert_act_rows + native_expert_grouped, several experts and up to 11 entries each, within a tolerance
// of the expert in double (exl3_dequant_inner's exact codes, the transforms, the activation);
// (c) an entry's result is bit for bit the same alone as among the others, and with one block row striding over the
// groups.
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "exl3_reference.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <random>
#include <string>
#include <vector>

namespace cpu = basalt::kernels::cpu;
namespace k = basalt::kernels;
using exl3_reference::bpw;
using exl3_reference::matrix_d;
using exl3_reference::put_f16;

namespace {

#define CK(x) do { if ((x) != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(cudaGetLastError())); std::exit(1); } } while (0)

constexpr double kRelTol = 1e-4, kMaxRelTol = 1e-3;
constexpr int kRates[] = {2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16};

struct Form {
    const char* name;
    int gu_type, d_type, ne, nf;
    float cap;   // > 0: gateless
};

// G random experts of one form, on the host and the device
struct Experts {
    Form fm;
    cpu::NativeFmt f;
    k::NativeExpertLayout L;
    int G = 0;
    std::vector<uint8_t> host;
    uint8_t* dev = nullptr;
    std::vector<std::vector<float>> g, u, d;   // inner matrices per expert

    bool make(const Form& form, int n, std::mt19937& rng) {
        fm = form;
        G = n;
        std::string err;
        if (!cpu::native_fmt(fm.gu_type, fm.d_type, fm.ne, fm.nf, f, err)) {
            std::printf("  %s: native_fmt: %s\n", fm.name, err.c_str());
            return false;
        }
        L = k::native_expert_layout(fm.gu_type, fm.d_type, fm.ne, fm.nf);
        if (fm.cap > 0.f) {
            cpu::native_fmt_gateless(f, fm.cap);
            k::native_expert_gateless(L, fm.cap);
        }
        if (L.bytes != f.bytes || L.up_off != f.up_off || L.down_off != f.down_off || L.relu2_cap != f.relu2_cap) {
            std::printf("  %s: the GPU layout (%zu bytes, up %zu, down %zu) is not native_fmt's (%zu, %zu, %zu)\n", fm.name,
                        L.bytes, L.up_off, L.down_off, f.bytes, f.up_off, f.down_off);
            return false;
        }
        host.assign(f.bytes * (size_t) G, 0);
        std::uniform_real_distribution<float> su(0.004f, 0.02f), sv(0.6f, 1.6f);
        const bool gl = fm.cap > 0.f;
        const std::vector<int> nv = gl ? std::vector<int>{fm.ne, fm.nf, fm.nf, fm.ne}
                                       : std::vector<int>{fm.ne, fm.nf, fm.ne, fm.nf, fm.nf, fm.ne};
        g.resize((size_t) G);
        u.resize((size_t) G);
        d.resize((size_t) G);
        for (int e = 0; e < G; ++e) {
            uint8_t* b = host.data() + f.bytes * (size_t) e;
            for (size_t i = 0; i < f.bytes - f.tail; ++i) b[i] = (uint8_t) rng();
            uint8_t* v = b + f.bytes - f.tail;
            for (size_t m = 0; m < nv.size(); ++m)
                for (int i = 0; i < nv[m]; ++i, v += 2)
                    put_f16(v, ((rng() & 1) ? -1.f : 1.f) * (m % 2 ? sv(rng) : su(rng)));
            if (!gl) {
                g[(size_t) e].resize((size_t) fm.ne * fm.nf);
                cpu::exl3_dequant_inner(f.gu_type, b, fm.ne, fm.nf, g[(size_t) e].data());
            }
            u[(size_t) e].resize((size_t) fm.ne * fm.nf);
            d[(size_t) e].resize((size_t) fm.ne * fm.nf);
            cpu::exl3_dequant_inner(f.gu_type, b + f.up_off, fm.ne, fm.nf, u[(size_t) e].data());
            cpu::exl3_dequant_inner(f.d_type, b + f.down_off, fm.nf, fm.ne, d[(size_t) e].data());
        }
        CK(cudaMalloc(&dev, host.size()));
        CK(cudaMemcpy(dev, host.data(), host.size(), cudaMemcpyHostToDevice));
        return true;
    }
    ~Experts() { cudaFree(dev); }
    void ref(int e, const float* x, double* y) const {
        const int ne = fm.ne, nf = fm.nf;
        const uint8_t* v = host.data() + f.bytes * (size_t) e + f.bytes - f.tail;
        std::vector<double> xd(x, x + ne), uu((size_t) nf), hh((size_t) nf);
        if (fm.cap > 0.f) {
            matrix_d(u[(size_t) e], v, v + 2 * ne, ne, nf, xd.data(), uu.data());
            for (int r = 0; r < nf; ++r) {
                const double t = std::max((double) fm.cap * std::tanh(uu[(size_t) r] / fm.cap), 0.0);
                hh[(size_t) r] = t * t;
            }
            matrix_d(d[(size_t) e], v + 2 * (ne + nf), v + 2 * (ne + nf) + 2 * nf, nf, ne, hh.data(), y);
            return;
        }
        std::vector<double> gg((size_t) nf);
        matrix_d(g[(size_t) e], v, v + 2 * ne, ne, nf, xd.data(), gg.data());
        matrix_d(u[(size_t) e], v + 2 * (ne + nf), v + 2 * (2 * ne + nf), ne, nf, xd.data(), uu.data());
        for (int r = 0; r < nf; ++r) hh[(size_t) r] = gg[(size_t) r] / (1.0 + std::exp(-gg[(size_t) r])) * uu[(size_t) r];
        matrix_d(d[(size_t) e], v + 4 * (ne + nf), v + 4 * (ne + nf) + 2 * nf, nf, ne, hh.data(), y);
    }
};

using Plan = std::vector<std::pair<int, std::vector<int>>>;   // (expert, its entries' tokens); entry i writes row i

struct Run {
    const Experts& ex;
    int cap = 0, nt = 0;
    float *x = nullptr, *out = nullptr;
    void *act = nullptr, *scr = nullptr;
    unsigned long long* ptr = nullptr;
    int32_t *start = nullptr, *count = nullptr, *dst = nullptr, *tok = nullptr;
    Run(const Experts& e, int cap_, int nt_) : ex(e), cap(cap_), nt(nt_) {
        CK(cudaMalloc(&x, (size_t) nt * ex.fm.ne * 4));
        CK(cudaMalloc(&act, (size_t) nt * k::native_expert_act_bytes(ex.f)));
        CK(cudaMalloc(&scr, k::native_expert_scratch_bytes(ex.L, cap)));
        CK(cudaMalloc(&out, (size_t) cap * ex.fm.ne * 4));
        CK(cudaMalloc(&ptr, (size_t) ex.G * 8));
        CK(cudaMalloc(&start, (size_t) (ex.G + 1) * 4));
        CK(cudaMalloc(&count, 4));
        CK(cudaMalloc(&dst, (size_t) cap * 4));
        CK(cudaMalloc(&tok, (size_t) cap * 4));
    }
    ~Run() {
        for (void* p : {(void*) x, act, scr, (void*) out, (void*) ptr, (void*) start, (void*) count, (void*) dst, (void*) tok})
            cudaFree(p);
    }
    void run(const Plan& plan, const std::vector<float>& xh, std::vector<float>& res, int64_t grid_groups, cudaStream_t s) {
        std::vector<unsigned long long> hp;
        std::vector<int32_t> hs, hd, ht;
        for (const auto& [b, toks] : plan) {
            hp.push_back((unsigned long long) (ex.dev + ex.f.bytes * (size_t) b));
            hs.push_back((int32_t) ht.size());
            for (const int t : toks) { hd.push_back((int32_t) ht.size()); ht.push_back(t); }
        }
        hs.push_back((int32_t) ht.size());
        const int32_t ng = (int32_t) plan.size();
        CK(cudaMemcpy(ptr, hp.data(), hp.size() * 8, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(start, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(count, &ng, 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dst, hd.data(), hd.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(tok, ht.data(), ht.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(x, xh.data(), (size_t) nt * ex.fm.ne * 4, cudaMemcpyHostToDevice));
        CK(cudaMemset(out, 0, (size_t) cap * ex.fm.ne * 4));
        k::native_expert_act_rows(ex.f, x, nt, act, s);
        k::native_expert_grouped(ex.L, ptr, start, count, dst, tok, ex.G, cap, act, scr, out, s, grid_groups);
        res.resize(ht.size() * (size_t) ex.fm.ne);
        CK(cudaMemcpyAsync(res.data(), out, res.size() * 4, cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));
    }
};

void inputs(std::vector<float>& x, int nt, int n, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    x.resize((size_t) nt * n);
    for (auto& v : x) v = nd(rng);
    for (int t = 0; t < nt; ++t) x[(size_t) t * n + n / 3] = 60.f + (float) t;
}

int check_form(const Form& fm, unsigned seed, cudaStream_t s) {
    constexpr int G = 3, NT = 6;
    std::mt19937 rng(seed);
    Experts ex;
    if (!ex.make(fm, G, rng)) return 1;
    std::vector<float> x;
    inputs(x, NT, fm.ne, rng);
    // three experts: 11 entries (an 8-entry pass and a 3-entry one), 1, and 5; tokens repeat across experts
    Plan plan = {{0, {0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4}}, {1, {3}}, {2, {5, 4, 3, 2, 1}}};
    int cap = 0;
    for (const auto& p : plan) cap += (int) p.second.size();
    Run r(ex, cap, NT);
    std::vector<float> got, got1, alone;
    r.run(plan, x, got, 0, s);
    std::vector<double> want(got.size());
    size_t row = 0;
    for (const auto& [e, toks] : plan)
        for (const int t : toks) ex.ref(e, x.data() + (size_t) t * fm.ne, want.data() + (row++) * fm.ne);
    double n = 0, dsum = 0, max_abs = 0, max_rel = 0;
    size_t nonfinite = 0;
    for (const double v : want) dsum += std::fabs(v);
    const double floor_ = 0.05 * dsum / (double) want.size() + 1e-30;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) { ++nonfinite; continue; }
        const double a = std::fabs((double) got[i] - want[i]);
        max_abs = std::max(max_abs, a);
        max_rel = std::max(max_rel, a / std::max(std::fabs(want[i]), floor_));
        n += a;
    }
    const double rel = n / (dsum + 1e-30);
    int failures = 0;
    const bool ok = nonfinite == 0 && rel < kRelTol && max_rel < kMaxRelTol;
    std::printf("%-28s GPU vs double reference: max abs %.3e rel %.3e max rel %.3e%s %s\n", fm.name, max_abs, rel, max_rel,
                nonfinite ? " (not finite)" : "", ok ? "ok" : "FAIL");
    failures += !ok;
    // one block row striding over the groups
    r.run(plan, x, got1, 1, s);
    if (std::memcmp(got.data(), got1.data(), got.size() * 4) != 0) {
        std::printf("  %s: one block row over the groups: DIFFER\n", fm.name);
        ++failures;
    }
    // each entry alone: expert 2's third entry and expert 0's last
    row = 0;
    for (size_t gi = 0; gi < plan.size(); ++gi)
        for (size_t j = 0; j < plan[gi].second.size(); ++j, ++row) {
            if (!((gi == 2 && j == 2) || (gi == 0 && j == 10) || (gi == 1))) continue;
            r.run({{plan[gi].first, {plan[gi].second[j]}}}, x, alone, 0, s);
            if (std::memcmp(alone.data(), got.data() + row * fm.ne, (size_t) fm.ne * 4) != 0) {
                std::printf("  %s: expert %d entry %zu alone vs among the others: DIFFER\n", fm.name, plan[gi].first, j);
                ++failures;
            }
        }
    return failures;
}

void bench(cudaStream_t s) {
    // Mistral 5 decode: 10 experts of one token each, 3.0 / 3.5 bpw, the latent 768 -> 4096 -> 768
    const Form fm{"bench", cpu::kExl3I8TypeBase + 6, cpu::kExl3I8TypeBase + 7, 768, 4096, 16.f};
    constexpr int G = 64;
    std::mt19937 rng(1);
    Experts ex;
    if (!ex.make(fm, G, rng)) return;
    for (const int n_ent : {1, 10, 40}) {
        std::vector<float> x;
        inputs(x, 1, fm.ne, rng);
        Plan plan;
        for (int e = 0; e < n_ent; ++e) plan.push_back({(e * 7) % G, {0}});
        Run r(ex, n_ent, 1);
        std::vector<float> res;
        r.run(plan, x, res, 0, s);
        constexpr int it = 200;
        cudaEvent_t a, b;
        CK(cudaEventCreate(&a));
        CK(cudaEventCreate(&b));
        CK(cudaEventRecord(a, s));
        for (int i = 0; i < it; ++i)
            k::native_expert_grouped(ex.L, r.ptr, r.start, r.count, r.dst, r.tok, ex.G, r.cap, r.act, r.scr, r.out, s, 0);
        CK(cudaEventRecord(b, s));
        CK(cudaEventSynchronize(b));
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, a, b));
        const double us = 1e3 * ms / it;
        std::printf("bench %d expert%s x 1 token (3.0 / 3.5 bpw, 768 x 4096): %.1f us, %.1f GB/s of weights\n", n_ent,
                    n_ent > 1 ? "s" : "", us, (double) ex.f.bytes * n_ent / (us * 1e3));
        cudaEventDestroy(a);
        cudaEventDestroy(b);
    }
}

}  // namespace

int main(int argc, char** argv) {
    cudaStream_t s;
    CK(cudaStreamCreate(&s));
    if (argc > 1 && std::string(argv[1]) == "--bench") {
        bench(s);
        return 0;
    }
    int failures = 0;
    const int I8 = cpu::kExl3I8TypeBase;
    std::vector<std::string> names;
    for (const int k2 : kRates) names.push_back("int8 gateless " + bpw(k2) + " bpw");
    for (size_t i = 0; i < std::size(kRates); ++i)
        failures += check_form({names[i].c_str(), I8 + kRates[i], I8 + kRates[i], 768, 4096, 16.f}, 400 + (unsigned) i, s);
    failures += check_form({"int8 gateless 3.0/3.5 bpw", I8 + 6, I8 + 7, 768, 4096, 16.f}, 500, s);
    failures += check_form({"int8 gateless 3.0/3.5 c 0.75", I8 + 6, I8 + 7, 768, 4096, 0.75f}, 501, s);
    failures += check_form({"int8 gated 3.0/3.5 bpw", I8 + 6, I8 + 7, 2560, 640, 0.f}, 502, s);
    failures += check_form({"mul1 gateless 3.0/3.5 bpw", cpu::kExl3TypeBase + 6, cpu::kExl3TypeBase + 7, 768, 4096, 16.f},
                           503, s);
    std::vector<std::string> m1names;   // every mul1 rate, as an ExLlamaV3 export of Mistral 5 carries them (fork-only)
    for (const int k2 : kRates) m1names.push_back("mul1 gateless " + bpw(k2) + " bpw");
    for (size_t i = 0; i < std::size(kRates); ++i)
        failures += check_form({m1names[i].c_str(), cpu::kExl3TypeBase + kRates[i], cpu::kExl3TypeBase + kRates[i], 768,
                                4096, 16.f}, 600 + (unsigned) i, s);
    std::printf("exl3_i8_gpu_parity: %d failures\n", failures);
    return failures ? 1 : 0;
}
