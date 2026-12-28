// src/core/tensor_log.cpp - host-side per-token tensor logger implementation.
#include "basalt/core/tensor_log.hpp"

#include "basalt/log.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>
#include <set>

namespace basalt::core {
namespace {

std::string trim(const std::string& s) {
    const size_t b = s.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) return {};
    const size_t e = s.find_last_not_of(" \t\r\n");
    return s.substr(b, e - b + 1);
}

std::vector<std::string> split(const std::string& s, char sep) {
    std::vector<std::string> out;
    size_t pos = 0;
    while (pos <= s.size()) {
        const size_t next = s.find(sep, pos);
        const size_t end = next == std::string::npos ? s.size() : next;
        out.push_back(trim(s.substr(pos, end - pos)));
        if (next == std::string::npos) break;
        pos = next + 1;
    }
    return out;
}

bool parse_i64(const std::string& s, int64_t& out) {
    if (s.empty()) return false;
    int64_t v = 0;
    const auto r = std::from_chars(s.data(), s.data() + s.size(), v);
    if (r.ec != std::errc{} || r.ptr != s.data() + s.size()) return false;
    out = v;
    return true;
}

float bf16_to_f32(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x03ffu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 127 - 14;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03ffu;
            u = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7f800000u | (mant << 13);
    } else {
        u = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

double elem_as_double(const void* data, int64_t idx, TensorDType dt) {
    switch (dt) {
    case TensorDType::F32: return (double) static_cast<const float*>(data)[idx];
    case TensorDType::BF16: return (double) bf16_to_f32(static_cast<const uint16_t*>(data)[idx]);
    case TensorDType::F16: return (double) f16_to_f32(static_cast<const uint16_t*>(data)[idx]);
    case TensorDType::I32: return (double) static_cast<const int32_t*>(data)[idx];
    }
    return 0.0;
}

size_t align_up(size_t n, size_t align) {
    return (n + align - 1) & ~(align - 1);
}

std::string json_num(double v) {
    if (!std::isfinite(v)) return "null";
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%.9g", v);
    return buf;
}

/// Parse one range atom: N, A-B, or A-B/S (inclusive).
bool parse_range_atom(const std::string& atom, int64_t& lo, int64_t& hi, int64_t& step, std::string& err) {
    if (atom.empty()) { err = "empty range element"; return false; }
    std::string span = atom;
    step = 1;
    const size_t slash = atom.find('/');
    if (slash != std::string::npos) {
        span = trim(atom.substr(0, slash));
        const std::string step_s = trim(atom.substr(slash + 1));
        if (!parse_i64(step_s, step) || step <= 0) {
            err = "invalid step '" + step_s + "' in '" + atom + "'";
            return false;
        }
    }
    const size_t dash = span.find('-');
    if (dash == std::string::npos) {
        if (!parse_i64(span, lo) || lo < 0) {
            err = "invalid index '" + atom + "'";
            return false;
        }
        hi = lo;
        return true;
    }
    const std::string a = trim(span.substr(0, dash));
    const std::string b = trim(span.substr(dash + 1));
    if (!parse_i64(a, lo) || lo < 0 || !parse_i64(b, hi) || hi < lo) {
        err = "invalid range '" + atom + "'";
        return false;
    }
    return true;
}

}  // namespace

size_t tensor_dtype_size(TensorDType dt) {
    switch (dt) {
    case TensorDType::F32: return 4;
    case TensorDType::BF16: return 2;
    case TensorDType::F16: return 2;
    case TensorDType::I32: return 4;
    }
    return 4;
}

const char* tensor_dtype_name(TensorDType dt) {
    switch (dt) {
    case TensorDType::F32: return "f32";
    case TensorDType::BF16: return "bf16";
    case TensorDType::F16: return "f16";
    case TensorDType::I32: return "i32";
    }
    return "f32";
}

const char* tensor_phase_name(TensorPhase phase) {
    return phase == TensorPhase::Prefill ? "prefill" : "decode";
}

int64_t TensorDesc::elems() const {
    if (shape.empty()) return 0;
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    return n;
}

size_t TensorDesc::bytes() const {
    return (size_t) elems() * tensor_dtype_size(dtype);
}

TensorStats compute_tensor_stats(const void* data, int64_t elems, TensorDType dt) {
    TensorStats st;
    if (data == nullptr || elems <= 0) return st;
    double mn = std::numeric_limits<double>::infinity();
    double mx = -std::numeric_limits<double>::infinity();
    double sum = 0.0;
    double sum2 = 0.0;
    int64_t finite = 0;
    for (int64_t i = 0; i < elems; ++i) {
        const double v = elem_as_double(data, i, dt);
        if (!std::isfinite(v)) {
            ++st.nonfinite;
            continue;
        }
        if (v < mn) mn = v;
        if (v > mx) mx = v;
        sum += v;
        sum2 += v * v;
        ++finite;
    }
    if (finite > 0) {
        st.min = mn;
        st.max = mx;
        st.mean = sum / (double) finite;
        st.rms = std::sqrt(sum2 / (double) finite);
        st.l2 = std::sqrt(sum2);
    }
    return st;
}

TensorLog::~TensorLog() {
    finish();
}

bool TensorLog::init(const TensorLogConfig& cfg, int n_layers, const std::vector<TensorDesc>& catalog,
                     std::string& err) {
    finish();
    active_ = false;
    finished_ = false;
    seq_ = 0;
    bin_offset_ = 0;
    slots_.clear();
    layer_wanted_.clear();
    name_to_id_.clear();
    name_wanted_.clear();
    lookup_.clear();
    pos_ranges_.clear();
    allow_prefill_ = true;
    allow_decode_ = true;
    all_positions_ = true;

    if (!cfg.active()) return true;
    if (n_layers <= 0) {
        err = "tensor_log: invalid layer count";
        return false;
    }
    n_layers_ = n_layers;
    out_dir_ = cfg.out_dir;

    if (cfg.mode.empty()) {
        raw_mode_ = !out_dir_.empty();
    } else if (cfg.mode == "raw") {
        if (out_dir_.empty()) {
            err = "--log-tensors-mode raw requires --log-tensors-out DIR";
            return false;
        }
        raw_mode_ = true;
    } else if (cfg.mode == "stats") {
        raw_mode_ = false;
    } else {
        err = "--log-tensors-mode: expected raw or stats";
        return false;
    }

    // Build catalog index and valid-name list for error messages.
    std::string valid_names;
    n_names_ = (int) catalog.size();
    for (int i = 0; i < n_names_; ++i) {
        name_to_id_[catalog[(size_t) i].name] = i;
        if (i > 0) valid_names += ", ";
        valid_names += catalog[(size_t) i].name;
    }

    // Parse --log-tensors-range: [phase:]positions
    if (!cfg.range.empty()) {
        const std::string r = trim(cfg.range);
        if (!r.empty() && r != "all" && r != "*") {
            std::string phase_s;
            std::string pos_s;
            const size_t colon = r.find(':');
            if (colon != std::string::npos) {
                phase_s = trim(r.substr(0, colon));
                pos_s = trim(r.substr(colon + 1));
            } else if (r == "prefill" || r == "decode" || r == "both") {
                phase_s = r;
            } else {
                pos_s = r;
            }
            if (!phase_s.empty()) {
                if (phase_s == "prefill") { allow_prefill_ = true; allow_decode_ = false; }
                else if (phase_s == "decode") { allow_prefill_ = false; allow_decode_ = true; }
                else if (phase_s == "both" || phase_s == "all" || phase_s == "*") {
                    allow_prefill_ = true; allow_decode_ = true;
                } else {
                    err = "--log-tensors-range: unknown phase '" + phase_s + "' (expected prefill, decode, or both)";
                    return false;
                }
            }
            if (!pos_s.empty() && pos_s != "all" && pos_s != "*") {
                all_positions_ = false;
                for (const std::string& atom : split(pos_s, '+')) {
                    int64_t lo = 0, hi = 0, step = 1;
                    std::string pe;
                    if (!parse_range_atom(atom, lo, hi, step, pe)) {
                        err = "--log-tensors-range: " + pe;
                        return false;
                    }
                    pos_ranges_.push_back({lo, hi, step});
                }
            }
        }
    }

    // Parse --log-tensors: comma-separated items of [layers:]tensors
    std::set<std::pair<int, int>> selected;  // (layer, name_id), layer == -1 for global
    for (const std::string& raw_item : split(cfg.spec, ',')) {
        if (raw_item.empty()) {
            err = "--log-tensors: empty selector in '" + cfg.spec + "'";
            return false;
        }
        std::string layer_spec;
        std::string tensor_spec;
        const size_t colon = raw_item.find(':');
        if (colon != std::string::npos) {
            layer_spec = trim(raw_item.substr(0, colon));
            tensor_spec = trim(raw_item.substr(colon + 1));
            if (layer_spec.empty() || tensor_spec.empty()) {
                err = "--log-tensors: malformed selector '" + raw_item + "'";
                return false;
            }
        } else {
            tensor_spec = raw_item;
        }

        // Resolve tensor name IDs.
        std::vector<int> name_ids;
        if (tensor_spec == "*" || tensor_spec == "all") {
            for (int i = 0; i < n_names_; ++i) name_ids.push_back(i);
        } else {
            for (const std::string& tn : split(tensor_spec, '+')) {
                const auto it = name_to_id_.find(tn);
                if (it == name_to_id_.end()) {
                    err = "--log-tensors: unknown tensor '" + tn + "' (available: " + valid_names + ")";
                    return false;
                }
                name_ids.push_back(it->second);
            }
        }

        // Resolve layer list.
        bool want_global = false;
        std::vector<int> layers;
        if (layer_spec.empty() || layer_spec == "*" || layer_spec == "all") {
            want_global = true;
            for (int l = 0; l < n_layers_; ++l) layers.push_back(l);
        } else if (layer_spec == "global") {
            want_global = true;
        } else {
            for (const std::string& atom : split(layer_spec, '+')) {
                if (atom == "global") { want_global = true; continue; }
                int64_t lo = 0, hi = 0, step = 1;
                std::string pe;
                if (!parse_range_atom(atom, lo, hi, step, pe)) {
                    err = "--log-tensors: " + pe;
                    return false;
                }
                if (hi >= n_layers_) {
                    err = "--log-tensors: layer " + std::to_string(hi) + " out of range 0.." +
                          std::to_string(n_layers_ - 1);
                    return false;
                }
                for (int64_t l = lo; l <= hi; l += step) layers.push_back((int) l);
            }
        }

        bool matched_any = false;
        for (int nid : name_ids) {
            const TensorDesc& td = catalog[(size_t) nid];
            if (!td.layer_scoped) {
                if (want_global) {
                    selected.insert({-1, nid});
                    matched_any = true;
                } else if (tensor_spec != "*" && tensor_spec != "all") {
                    err = "--log-tensors: '" + td.name + "' is a global tensor, not layer-scoped (omit layer prefix or use 'global:" + td.name + "')";
                    return false;
                }
            } else {
                if (!layers.empty()) {
                    for (int l : layers) selected.insert({l, nid});
                    matched_any = true;
                } else if (tensor_spec != "*" && tensor_spec != "all") {
                    err = "--log-tensors: '" + td.name + "' is layer-scoped, not a global tensor";
                    return false;
                }
            }
        }
        if (!matched_any) {
            err = "--log-tensors: selector '" + raw_item + "' matched no tensors";
            return false;
        }
    }

    if (selected.empty()) {
        err = "--log-tensors: no tensors selected";
        return false;
    }

    // Build compact slot table and O(1) lookup table.
    layer_wanted_.assign((size_t) n_layers_, 0);
    name_wanted_.assign((size_t) n_names_, 0);
    lookup_.assign((size_t) (n_layers_ + 1) * (size_t) n_names_, -1);

    for (const auto& [layer, nid] : selected) {
        const TensorDesc& td = catalog[(size_t) nid];
        const int slot_id = (int) slots_.size();
        Slot sl;
        sl.layer = layer;
        sl.name = td.name;
        sl.dtype = td.dtype;
        sl.shape = td.shape;
        sl.elems = td.elems();
        sl.bytes = td.bytes();
        slots_.push_back(std::move(sl));
        lookup_[(size_t) (layer + 1) * (size_t) n_names_ + (size_t) nid] = slot_id;
        name_wanted_[(size_t) nid] = 1;
        if (layer >= 0) layer_wanted_[(size_t) layer] = 1;
    }

    // Open output files if out_dir is set.
    if (!out_dir_.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(out_dir_, ec);
        if (ec) {
            err = "--log-tensors-out: cannot create directory '" + out_dir_ + "': " + ec.message();
            return false;
        }
        const std::string mpath = (std::filesystem::path(out_dir_) / "manifest.jsonl").string();
        manifest_ = std::fopen(mpath.c_str(), "wb");
        if (!manifest_) {
            err = "--log-tensors-out: cannot open '" + mpath + "' for writing";
            return false;
        }
        if (raw_mode_) {
            const std::string bpath = (std::filesystem::path(out_dir_) / "tensors.bin").string();
            bin_ = std::fopen(bpath.c_str(), "wb");
            if (!bin_) {
                std::fclose(manifest_);
                manifest_ = nullptr;
                err = "--log-tensors-out: cannot open '" + bpath + "' for writing";
                return false;
            }
        }
    }

    active_ = true;
    basalt::log::info("basalt tensor-log", "enabled: %zu tensor slots (%s mode%s%s)",
                      slots_.size(), raw_mode_ ? "raw" : "stats",
                      out_dir_.empty() ? ", stderr" : ", dir ",
                      out_dir_.empty() ? "" : out_dir_.c_str());
    return true;
}

void TensorLog::flush() {
    if (manifest_ != nullptr) std::fflush(manifest_);
    if (bin_ != nullptr) std::fflush(bin_);
}

void TensorLog::finish() {
    if (finished_) return;
    finished_ = true;
    if (manifest_ != nullptr) {
        std::fflush(manifest_);
        std::fclose(manifest_);
        manifest_ = nullptr;
    }
    if (bin_ != nullptr) {
        std::fflush(bin_);
        std::fclose(bin_);
        bin_ = nullptr;
    }
    if (active_) {
        if (!out_dir_.empty()) {
            basalt::log::info("basalt tensor-log", "wrote %llu records (%llu bytes raw) to %s",
                              (unsigned long long) seq_, (unsigned long long) bin_offset_, out_dir_.c_str());
        } else {
            basalt::log::info("basalt tensor-log", "logged %llu records", (unsigned long long) seq_);
        }
    }
}

int TensorLog::find_slot(int layer, const char* name) const {
    if (!active_ || name == nullptr || layer < -1 || layer >= n_layers_) return -1;
    const auto it = name_to_id_.find(name);
    if (it == name_to_id_.end()) return -1;
    return lookup_[(size_t) (layer + 1) * (size_t) n_names_ + (size_t) it->second];
}

bool TensorLog::wants_any_layer(int layer) const {
    if (!active_ || layer < 0 || layer >= n_layers_) return false;
    return layer_wanted_[(size_t) layer] != 0;
}

bool TensorLog::wants_tensor(const char* name) const {
    if (!active_ || name == nullptr) return false;
    const auto it = name_to_id_.find(name);
    if (it == name_to_id_.end()) return false;
    return name_wanted_[(size_t) it->second] != 0;
}

bool TensorLog::wants_phase(TensorPhase phase) const {
    if (!active_) return false;
    return phase == TensorPhase::Prefill ? allow_prefill_ : allow_decode_;
}

bool TensorLog::wants_token(TensorPhase phase, int64_t pos) const {
    if (!wants_phase(phase)) return false;
    if (all_positions_) return true;
    for (const PosRange& r : pos_ranges_) {
        if (pos >= r.lo && (r.hi < 0 || pos <= r.hi) && ((pos - r.lo) % r.step == 0)) return true;
    }
    return false;
}

bool TensorLog::wants_any_token(TensorPhase phase, int64_t pos0, int n_rows) const {
    if (!wants_phase(phase) || n_rows <= 0) return false;
    if (all_positions_) return true;
    for (int t = 0; t < n_rows; ++t) {
        if (wants_token(phase, pos0 + t)) return true;
    }
    return false;
}

size_t TensorLog::stage_bytes(int max_rows) const {
    if (!active_ || max_rows <= 0) return 0;
    size_t total = 0;
    for (const Slot& sl : slots_) {
        total = align_up(total, 256);
        total += sl.bytes * (size_t) max_rows;
    }
    return align_up(total, 256);
}

size_t TensorLog::slot_stage_offset(int slot_id, int max_rows) const {
    if (!active_ || slot_id < 0 || slot_id >= (int) slots_.size() || max_rows <= 0) return 0;
    size_t off = 0;
    for (int i = 0; i < slot_id; ++i) {
        off = align_up(off, 256);
        off += slots_[(size_t) i].bytes * (size_t) max_rows;
    }
    return align_up(off, 256);
}

bool TensorLog::emit(int slot_id, TensorPhase phase, int64_t pos, int32_t token_id, const void* host_data,
                     TensorDType actual_dtype, std::string& err) {
    if (!active_ || slot_id < 0 || slot_id >= (int) slots_.size() || host_data == nullptr) return true;
    if (!wants_token(phase, pos)) return true;

    const Slot& sl = slots_[(size_t) slot_id];
    const TensorStats st = compute_tensor_stats(host_data, sl.elems, actual_dtype);
    const size_t nbytes = (size_t) sl.elems * tensor_dtype_size(actual_dtype);
    const uint64_t off = bin_offset_;

    if (raw_mode_ && bin_ != nullptr) {
        if (nbytes > 0 && std::fwrite(host_data, 1, nbytes, bin_) != nbytes) {
            err = "tensor_log: failed writing tensors.bin";
            return false;
        }
        bin_offset_ += nbytes;
    }

    if (manifest_ != nullptr) {
        std::string line;
        line.reserve(256);
        line += "{\"seq\":";
        line += std::to_string(seq_);
        line += ",\"phase\":\"";
        line += tensor_phase_name(phase);
        line += "\",\"pos\":";
        line += std::to_string(pos);
        line += ",\"token\":";
        line += std::to_string(token_id);
        line += ",\"layer\":";
        line += std::to_string(sl.layer);
        line += ",\"name\":\"";
        line += sl.name;
        line += "\",\"dtype\":\"";
        line += tensor_dtype_name(actual_dtype);
        line += "\",\"shape\":[";
        for (size_t i = 0; i < sl.shape.size(); ++i) {
            if (i > 0) line += ',';
            line += std::to_string(sl.shape[i]);
        }
        line += "]";
        if (raw_mode_) {
            line += ",\"offset\":";
            line += std::to_string(off);
            line += ",\"bytes\":";
            line += std::to_string(nbytes);
        }
        line += ",\"min\":";
        line += json_num(st.min);
        line += ",\"max\":";
        line += json_num(st.max);
        line += ",\"mean\":";
        line += json_num(st.mean);
        line += ",\"rms\":";
        line += json_num(st.rms);
        line += ",\"l2\":";
        line += json_num(st.l2);
        line += ",\"nonfinite\":";
        line += std::to_string(st.nonfinite);
        if (sl.elems > 0 && sl.elems <= 16) {
            line += ",\"values\":[";
            for (int64_t i = 0; i < sl.elems; ++i) {
                if (i > 0) line += ',';
                if (actual_dtype == TensorDType::I32) {
                    line += std::to_string(static_cast<const int32_t*>(host_data)[i]);
                } else {
                    line += json_num(elem_as_double(host_data, i, actual_dtype));
                }
            }
            line += "]";
        }
        line += "}\n";
        if (std::fwrite(line.data(), 1, line.size(), manifest_) != line.size()) {
            err = "tensor_log: failed writing manifest.jsonl";
            return false;
        }
    } else {
        basalt::log::info("basalt tensor-log",
                          "%s pos=%lld tok=%d layer=%d %s (%s) min=%.4g max=%.4g mean=%.4g rms=%.4g l2=%.4g nonfinite=%lld",
                          tensor_phase_name(phase), (long long) pos, (int) token_id, sl.layer, sl.name.c_str(),
                          tensor_dtype_name(actual_dtype), st.min, st.max, st.mean, st.rms, st.l2,
                          (long long) st.nonfinite);
    }

    ++seq_;
    return true;
}

}  // namespace basalt::core
