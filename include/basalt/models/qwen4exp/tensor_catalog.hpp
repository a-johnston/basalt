// include/basalt/models/qwen4exp/tensor_catalog.hpp - tensor tap catalog for qwen4exp models (Qwen4-35B-A3B, Flash-Next).
#pragma once

#include "basalt/core/tensor_log.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"

#include <cstdint>
#include <vector>

namespace basalt::models::qwen4exp {

inline std::vector<basalt::core::TensorDesc> tensor_catalog(const basalt::core::ModelGeometry& g, int64_t n_vocab,
                                                            int64_t k) {
    using basalt::core::TensorDesc;
    using basalt::core::TensorDType;
    std::vector<TensorDesc> out = {
        {"embed", TensorDType::F32, {g.n_embd}, false},
        {"attn_in", TensorDType::F32, {g.n_embd}, true},
        {"attn_out", TensorDType::F32, {g.n_embd}, true},
        {"residual_mid", TensorDType::F32, {g.hc, g.n_embd}, true},
        {"ffn_in", TensorDType::F32, {g.n_embd}, true},
        {"ffn_out", TensorDType::F32, {g.n_embd}, true},
        {"residual_out", TensorDType::F32, {g.hc, g.n_embd}, true},
        {"head_mixed", TensorDType::F32, {g.n_embd}, false},
        {"logits", TensorDType::F32, {n_vocab}, false},
    };
    if (!g.dense()) {
        out.push_back({"routing_ids", TensorDType::I32, {k}, true});
        out.push_back({"routing_weights", TensorDType::F32, {k}, true});
        out.push_back({"shared_out", TensorDType::F32, {g.n_embd}, true});
    }
    return out;
}

}  // namespace basalt::models::qwen4exp
