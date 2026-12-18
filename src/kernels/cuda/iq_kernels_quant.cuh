// src/kernels/cuda/iq_kernels_quant.cuh - the q8_1 quantizers and the SwiGLU entries kernels of iq_kernels.cu, transcribed
// from llama.cpp (quantize.cu).
#pragma once

#include "iq_kernels_formats.cuh"
#include "iq_kernels_q81.cuh"

#include "basalt/kernels/mxfp4_scale.hpp"
#include "basalt/kernels/packed_byte.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "basalt/ggml/ggml_common.h"

#include <cstdint>

namespace basalt::kernels {
namespace {

// ---------------------------------------------------------------- q8_1 (quantize.cu)
template<bool LEAD = false>
__global__ void quantize_q8_1_kernel(const float* __restrict__ x, block_q8_1* __restrict__ y, long long n) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    q8_1_store_by<LEAD>(x[i], y, i);
}

// quantize_q8_1_kernel whose blocks past `qblocks` copy `n_words` words from src to dst instead
template<bool LEAD = false>
__global__ void quantize_q8_1_copy_kernel(const float* __restrict__ x, block_q8_1* __restrict__ y, long long n,
                                          unsigned qblocks, const uint32_t* __restrict__ src, uint32_t* __restrict__ dst,
                                          int n_words) {
    if (blockIdx.x >= qblocks) {
        const int w = (int) (blockIdx.x - qblocks) * blockDim.x + threadIdx.x;
        if (w < n_words) dst[w] = src[w];
        return;
    }
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    q8_1_store_by<LEAD>(x[i], y, i);
}

// swiglu_entries_kernel and quantize_q8_1_kernel in one pass, over the call's own entries only:
// [grp_start[0], grp_start[*n_groups]) (a call's entries are contiguous; the verify window's PCIe call starts after
// its VRAM call) instead of all cap_entries twice - nothing reads the others: the down kernel reads its groups'.
// n_ff is a multiple of 32, so a warp is one q8_1 block and the bounds are warp-uniform.  The values are the two
// kernels': the SwiGLU product is rounded on its own - it must not contract into the first add of q8_1_store's block
// sum, as it could not when it went through memory (__fmul_rn) - then q8_1_store unchanged: the same blocks, bit
// for bit.
__global__ void __launch_bounds__(256) swiglu_q8_1_entries_kernel(const float* __restrict__ gate,
                                                                  const float* __restrict__ up,
                                                                  const int32_t* __restrict__ grp_start,
                                                                  const int32_t* __restrict__ n_groups, int n_ff,
                                                                  block_q8_1* __restrict__ hq) {
    const long long lo = (long long) grp_start[0] * n_ff, hi = (long long) grp_start[*n_groups] * n_ff;
    for (long long i = lo + (long long) blockIdx.x * blockDim.x + threadIdx.x; i < hi;
         i += (long long) gridDim.x * blockDim.x) {
        const float g = gate[i];
        const float h = __fmul_rn(g / (1.0f + __expf(-g)), up[i]);
        q8_1_store(h, hq, i);
    }
}

__global__ void swiglu_entries_kernel(const float* __restrict__ gate, const float* __restrict__ up, float* __restrict__ h,
                                      long long n) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    h[i] = (g / (1.0f + __expf(-g))) * up[i];
}

// APR (prism.hadamard): y = H_block (signs * x) per block of each row, block = blockDim.x (a power of two <= 1024),
// one thread block per (row, row block): blockIdx.x the row, as prompt chunks have more rows than gridDim.y takes.
// The butterflies are the CPU's (hadamard.cpp) in the same order, so the rotated values are the same floats.
// One block's butterflies in shared memory: thread i holds value i on entry and returns its unscaled transform.
__device__ __forceinline__ float hadamard_block_sm(float v, float* hbuf, int i, int n) {
    hbuf[i] = v;
    for (int len = 1; len < n; len <<= 1) {
        __syncthreads();
        if ((i & len) == 0) {
            const float a = hbuf[i], c = hbuf[i + len];
            hbuf[i] = a + c;
            hbuf[i + len] = a - c;
        }
    }
    __syncthreads();
    return hbuf[i];
}
template<typename T> __device__ __forceinline__ float ld_f(const T* p) { return (float) *p; }
template<> __device__ __forceinline__ float ld_f<__half>(const __half* p) { return __half2float(*p); }
template<typename T> __device__ __forceinline__ void st_f(T* p, float v) { *p = v; }
template<> __device__ __forceinline__ void st_f<__half>(__half* p, float v) { *p = __float2half(v); }
template<typename T>
__global__ void hadamard_rows_kernel(const T* __restrict__ x, T* __restrict__ y, int64_t width,
                                     const float* __restrict__ signs, float scale) {
    extern __shared__ float hbuf[];
    const int n = blockDim.x, i = threadIdx.x;
    const int64_t col = (int64_t) blockIdx.y * n + i, at = (int64_t) blockIdx.x * width + col;
    float v = ld_f<T>(x + at);
    if (signs) v *= signs[col];
    st_f<T>(y + at, __fmul_rn(hadamard_block_sm(v, hbuf, i, n), scale));
}

// hadamard_rows_kernel then quantize_q8_1_kernel in one pass: a block of 32 | block values is whole q8_1 blocks.
// The rotated value is rounded on its own (__fmul_rn) before q8_1_store, as it was when it went through memory.
__global__ void hadamard_q8_1_rows_kernel(const float* __restrict__ x, int64_t width, const float* __restrict__ signs,
                                          float scale, block_q8_1* __restrict__ y) {
    extern __shared__ float hbuf[];
    const int n = blockDim.x, i = threadIdx.x;
    const int64_t col = (int64_t) blockIdx.y * n + i, at = (int64_t) blockIdx.x * width + col;
    float v = x[at];
    if (signs) v *= signs[col];
    q8_1_store(__fmul_rn(hadamard_block_sm(v, hbuf, i, n), scale), y, at);
}

// swiglu_q8_1_entries_kernel for Hadamard-folded down weights: SwiGLU, H_block (signs * h), q8_1, over the call's
// own entries (blockIdx.x: entry grp_start[0] + x; blockIdx.y: the block of n_ff).  The values are
// swiglu_entries_kernel's, hadamard_rows_kernel's and quantize_q8_1_kernel's.
__global__ void swiglu_hadamard_q8_1_entries_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                                    const int32_t* __restrict__ grp_start,
                                                    const int32_t* __restrict__ n_groups, int n_ff,
                                                    const float* __restrict__ signs, float scale,
                                                    block_q8_1* __restrict__ hq) {
    extern __shared__ float hbuf[];
    const long long e = (long long) grp_start[0] + blockIdx.x;
    if (e >= grp_start[*n_groups]) return;
    const int n = blockDim.x, i = threadIdx.x, col = (int) blockIdx.y * n + i;
    const long long at = e * n_ff + col;
    const float g = gate[at];
    float v = __fmul_rn(g / (1.0f + __expf(-g)), up[at]);
    if (signs) v *= signs[col];
    q8_1_store(__fmul_rn(hadamard_block_sm(v, hbuf, i, n), scale), hq, at);
}

}  // namespace
}  // namespace basalt::kernels
