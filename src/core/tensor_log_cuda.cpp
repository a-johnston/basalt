// src/core/tensor_log_cuda.cpp - CUDA D2D staging and D2H readback for TensorLog.
#include "basalt/core/tensor_log_cuda.hpp"

#include <cuda_runtime.h>

#include <vector>

namespace basalt::core {

bool tensor_log_stage_copy(const TensorLog* log, uint8_t* stage_dev, int max_rows, int layer, const char* name,
                           const void* src_dev, int n_rows, void* stream, std::string& err) {
    if (log == nullptr || !log->active() || stage_dev == nullptr || src_dev == nullptr || n_rows <= 0) return true;
    const int sl = log->find_slot(layer, name);
    if (sl < 0) return true;
    if (n_rows > max_rows) {
        err = "tensor_log: n_rows exceeds staging capacity";
        return false;
    }
    const size_t bytes = log->slot(sl).bytes * (size_t) n_rows;
    uint8_t* dst = stage_dev + log->slot_stage_offset(sl, max_rows);
    const cudaError_t ce = cudaMemcpyAsync(dst, src_dev, bytes, cudaMemcpyDeviceToDevice, (cudaStream_t) stream);
    if (ce != cudaSuccess) {
        err = std::string("tensor_log: staging copy failed for ") + name + ": " + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool tensor_log_flush_staged(TensorLog* log, const uint8_t* stage_dev, int max_rows, TensorPhase phase, int64_t pos0,
                             const int32_t* tokens, int committed, void* stream, std::string& err) {
    if (log == nullptr || !log->active() || stage_dev == nullptr || committed <= 0) return true;
    if (!log->wants_any_token(phase, pos0, committed)) return true;

    cudaStream_t cs = (cudaStream_t) stream;
    std::vector<uint8_t> host_buf;
    const int n_slots = log->slot_count();
    for (int sl = 0; sl < n_slots; ++sl) {
        const TensorLog::Slot& info = log->slot(sl);
        const size_t total_bytes = info.bytes * (size_t) committed;
        host_buf.resize(total_bytes);
        const uint8_t* src = stage_dev + log->slot_stage_offset(sl, max_rows);
        const cudaError_t ce = cudaMemcpyAsync(host_buf.data(), src, total_bytes, cudaMemcpyDeviceToHost, cs);
        if (ce != cudaSuccess) {
            err = std::string("tensor_log: D2H copy failed for ") + info.name + ": " + cudaGetErrorString(ce);
            return false;
        }
        const cudaError_t se = cudaStreamSynchronize(cs);
        if (se != cudaSuccess) {
            err = std::string("tensor_log: stream sync failed for ") + info.name + ": " + cudaGetErrorString(se);
            return false;
        }
        for (int t = 0; t < committed; ++t) {
            const int64_t pos = pos0 + t;
            if (!log->wants_token(phase, pos)) continue;
            const int32_t tok = tokens != nullptr ? tokens[t] : -1;
            if (!log->emit(sl, phase, pos, tok, host_buf.data() + (size_t) t * info.bytes, info.dtype, err)) {
                return false;
            }
        }
    }
    log->flush();
    return true;
}

bool tensor_log_record_direct(TensorLog* log, int layer, const char* name, TensorPhase phase, int64_t pos0,
                              const int32_t* tokens, int n_rows, const void* src_dev, TensorDType actual_dtype,
                              size_t row_stride_bytes, void* stream, std::string& err) {
    if (log == nullptr || !log->active() || src_dev == nullptr || n_rows <= 0) return true;
    const int sl = log->find_slot(layer, name);
    if (sl < 0) return true;
    if (!log->wants_any_token(phase, pos0, n_rows)) return true;

    const TensorLog::Slot& info = log->slot(sl);
    const size_t row_bytes = (size_t) info.elems * tensor_dtype_size(actual_dtype);
    const size_t stride = row_stride_bytes == 0 ? row_bytes : row_stride_bytes;
    cudaStream_t cs = (cudaStream_t) stream;

    // Find tightest contiguous span [first, last] of matching rows to minimize D2H bandwidth.
    int first = -1, last = -1;
    for (int t = 0; t < n_rows; ++t) {
        if (log->wants_token(phase, pos0 + t)) {
            if (first < 0) first = t;
            last = t;
        }
    }
    if (first < 0) return true;
    const int span_rows = last - first + 1;
    std::vector<uint8_t> host_buf((size_t) span_rows * row_bytes);
    const uint8_t* src_base = static_cast<const uint8_t*>(src_dev) + (size_t) first * stride;

    cudaError_t ce = cudaSuccess;
    if (stride == row_bytes) {
        ce = cudaMemcpyAsync(host_buf.data(), src_base, (size_t) span_rows * row_bytes, cudaMemcpyDeviceToHost, cs);
    } else {
        ce = cudaMemcpy2DAsync(host_buf.data(), row_bytes, src_base, stride, row_bytes, (size_t) span_rows,
                               cudaMemcpyDeviceToHost, cs);
    }
    if (ce != cudaSuccess) {
        err = std::string("tensor_log: direct D2H copy failed for ") + name + ": " + cudaGetErrorString(ce);
        return false;
    }
    const cudaError_t se = cudaStreamSynchronize(cs);
    if (se != cudaSuccess) {
        err = std::string("tensor_log: direct sync failed for ") + name + ": " + cudaGetErrorString(se);
        return false;
    }

    for (int t = first; t <= last; ++t) {
        const int64_t pos = pos0 + t;
        if (!log->wants_token(phase, pos)) continue;
        const int32_t tok = tokens != nullptr ? tokens[t] : -1;
        const uint8_t* row_ptr = host_buf.data() + (size_t) (t - first) * row_bytes;
        if (!log->emit(sl, phase, pos, tok, row_ptr, actual_dtype, err)) return false;
    }
    log->flush();
    return true;
}

}  // namespace basalt::core
