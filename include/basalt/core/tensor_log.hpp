// include/basalt/core/tensor_log.hpp - model-agnostic per-token layer/tensor logger.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <vector>

namespace basalt::core {

enum class TensorDType : uint8_t {
    F32 = 0,
    BF16 = 1,
    F16 = 2,
    I32 = 3,
};

enum class TensorPhase : uint8_t {
    Prefill = 0,
    Decode = 1,
};

size_t tensor_dtype_size(TensorDType dt);
const char* tensor_dtype_name(TensorDType dt);
const char* tensor_phase_name(TensorPhase phase);

struct TensorLogConfig {
    std::string spec;      ///< --log-tensors
    std::string out_dir;   ///< --log-tensors-out
    std::string mode;      ///< --log-tensors-mode ("raw" or "stats"; empty = default)
    std::string range;     ///< --log-tensors-range ("all", "prefill", "decode", "0-15", "decode:0-31", ...)
    bool active() const { return !spec.empty(); }
};

/// A single tap point advertised by a model.
struct TensorDesc {
    std::string name;
    TensorDType dtype = TensorDType::F32;
    std::vector<int64_t> shape;   ///< per-token shape
    bool layer_scoped = true;     ///< true: layers [0, n_layers); false: global (layer = -1)

    int64_t elems() const;
    size_t bytes() const;
};

struct TensorStats {
    double min = 0.0;
    double max = 0.0;
    double mean = 0.0;
    double rms = 0.0;
    double l2 = 0.0;
    int64_t nonfinite = 0;
};

TensorStats compute_tensor_stats(const void* data, int64_t elems, TensorDType dt);

/// Host-side per-token tensor logger: parses CLI selectors and token ranges, manages manifest/binary output,
/// and provides slot layouts for both CUDA-graph staging and direct recording.
class TensorLog {
public:
    struct Slot {
        int layer = -1;
        std::string name;
        TensorDType dtype = TensorDType::F32;
        std::vector<int64_t> shape;
        int64_t elems = 0;
        size_t bytes = 0;
    };

    struct PosRange {
        int64_t lo = 0;
        int64_t hi = -1;     ///< inclusive; <0 means unbounded
        int64_t step = 1;
    };

    TensorLog() = default;
    ~TensorLog();
    TensorLog(const TensorLog&) = delete;
    TensorLog& operator=(const TensorLog&) = delete;

    /// Validate config against the model's catalog and layer count, and open output files if configured.
    bool init(const TensorLogConfig& cfg, int n_layers, const std::vector<TensorDesc>& catalog, std::string& err);

    /// Flush buffered manifest/binary output to disk (for live inspection while serving).
    void flush();

    /// Flush and close output files, logging a summary line. Safe to call more than once.
    void finish();

    bool active() const { return active_; }
    bool raw_mode() const { return raw_mode_; }
    const std::string& out_dir() const { return out_dir_; }

    int slot_count() const { return (int) slots_.size(); }
    const Slot& slot(int id) const { return slots_[(size_t) id]; }

    /// Returns slot index >= 0 if (layer, name) is selected, else -1.
    int find_slot(int layer, const char* name) const;
    bool wants(int layer, const char* name) const { return find_slot(layer, name) >= 0; }
    bool wants_any_layer(int layer) const;
    bool wants_tensor(const char* name) const;

    bool wants_phase(TensorPhase phase) const;
    bool wants_token(TensorPhase phase, int64_t pos) const;
    bool wants_any_token(TensorPhase phase, int64_t pos0, int n_rows) const;

    /// Total device staging bytes for all selected slots at up to max_rows tokens per window.
    size_t stage_bytes(int max_rows) const;
    /// Byte offset of slot_id inside a device staging buffer sized for max_rows.
    size_t slot_stage_offset(int slot_id, int max_rows) const;

    /// Emit one token's tensor data from host memory (actual_dtype may differ from slot.dtype, e.g. BF16 prefill).
    bool emit(int slot_id, TensorPhase phase, int64_t pos, int32_t token_id, const void* host_data,
              TensorDType actual_dtype, std::string& err);

    uint64_t records_written() const { return seq_; }
    uint64_t bytes_written() const { return bin_offset_; }

private:
    bool active_ = false;
    bool raw_mode_ = false;
    bool allow_prefill_ = true;
    bool allow_decode_ = true;
    bool all_positions_ = true;
    int n_layers_ = 0;
    std::string out_dir_;
    std::vector<PosRange> pos_ranges_;
    std::vector<Slot> slots_;
    std::vector<uint8_t> layer_wanted_;
    std::unordered_map<std::string, int> name_to_id_;
    std::vector<uint8_t> name_wanted_;
    /// lookup_[(layer + 1) * n_names + name_id] -> slot index or -1
    std::vector<int> lookup_;
    int n_names_ = 0;

    std::FILE* manifest_ = nullptr;
    std::FILE* bin_ = nullptr;
    uint64_t seq_ = 0;
    uint64_t bin_offset_ = 0;
    bool finished_ = false;
};

}  // namespace basalt::core
