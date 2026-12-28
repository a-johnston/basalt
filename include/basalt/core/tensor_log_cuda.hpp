// include/basalt/core/tensor_log_cuda.hpp - CUDA staging and direct readback helpers for TensorLog.
#pragma once

#include "basalt/core/tensor_log.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace basalt::core {

/// Enqueue a device-to-device copy into the TensorLog staging buffer if (layer, name) is selected.
/// Safe inside CUDA graph capture. Returns true immediately when log is null or the tensor is not selected.
bool tensor_log_stage_copy(const TensorLog* log, uint8_t* stage_dev, int max_rows, int layer, const char* name,
                           const void* src_dev, int n_rows, void* stream, std::string& err);

/// Copy committed rows [0, committed) for each selected slot from stage_dev to host and emit matching tokens.
bool tensor_log_flush_staged(TensorLog* log, const uint8_t* stage_dev, int max_rows, TensorPhase phase, int64_t pos0,
                             const int32_t* tokens, int committed, void* stream, std::string& err);

/// Direct non-captured recording: if (layer, name) is selected and any row in [pos0, pos0 + n_rows) matches the
/// configured phase/range, copies only the matching rows D2H and emits them.
/// row_stride_bytes == 0 means tightly packed (elems * sizeof(actual_dtype)).
bool tensor_log_record_direct(TensorLog* log, int layer, const char* name, TensorPhase phase, int64_t pos0,
                              const int32_t* tokens, int n_rows, const void* src_dev, TensorDType actual_dtype,
                              size_t row_stride_bytes, void* stream, std::string& err);

}  // namespace basalt::core
