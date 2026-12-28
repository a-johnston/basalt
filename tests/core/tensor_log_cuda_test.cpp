// tests/core/tensor_log_cuda_test.cpp - GPU tests for CUDA graph staging and direct readback of TensorLog.
#include "basalt/core/tensor_log_cuda.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

using namespace basalt::core;

int g_fails = 0;

#define CHECK(cond)                                                                                   \
    do {                                                                                              \
        if (!(cond)) {                                                                                \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                               \
            ++g_fails;                                                                                \
        }                                                                                             \
    } while (0)

void test_graph_staged_and_direct() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::printf("tensor_log_cuda_test: no CUDA device, skipping\n");
        return;
    }

    const std::vector<TensorDesc> catalog = {
        {"attn_out", TensorDType::F32, {4}, true},
        {"routing_ids", TensorDType::I32, {2}, true},
    };

    const auto dir = std::filesystem::temp_directory_path() / "basalt_tensor_log_cuda_test";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);

    TensorLogConfig cfg;
    cfg.spec = "0:attn_out+routing_ids";
    cfg.out_dir = dir.string();
    cfg.mode = "raw";

    TensorLog log;
    std::string err;
    CHECK(log.init(cfg, 4, catalog, err));

    constexpr int kMaxT = 4;
    constexpr int kT = 3;
    constexpr int kCommitted = 2;  // 3rd token rejected

    cudaStream_t cs = nullptr;
    CHECK(cudaStreamCreate(&cs) == cudaSuccess);

    float* d_attn = nullptr;
    int32_t* d_ids = nullptr;
    uint8_t* d_stage = nullptr;
    CHECK(cudaMalloc(&d_attn, kT * 4 * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&d_ids, kT * 2 * sizeof(int32_t)) == cudaSuccess);
    CHECK(cudaMalloc(&d_stage, log.stage_bytes(kMaxT)) == cudaSuccess);

    const float h_attn[kT * 4] = {
        1.0f, 2.0f, 3.0f, 4.0f,
        5.0f, 6.0f, 7.0f, 8.0f,
        99.0f, 99.0f, 99.0f, 99.0f,  // rejected draft
    };
    const int32_t h_ids[kT * 2] = {10, 20, 30, 40, 99, 99};
    CHECK(cudaMemcpy(d_attn, h_attn, sizeof(h_attn), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_ids, h_ids, sizeof(h_ids), cudaMemcpyHostToDevice) == cudaSuccess);

    // Capture staging copies inside a CUDA graph and replay it.
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CHECK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeGlobal) == cudaSuccess);
    CHECK(tensor_log_stage_copy(&log, d_stage, kMaxT, 0, "attn_out", d_attn, kT, cs, err));
    CHECK(tensor_log_stage_copy(&log, d_stage, kMaxT, 0, "routing_ids", d_ids, kT, cs, err));
    CHECK(cudaStreamEndCapture(cs, &graph) == cudaSuccess);
    CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess);
    CHECK(cudaGraphLaunch(exec, cs) == cudaSuccess);

    const int32_t toks[kT] = {101, 102, 103};
    CHECK(tensor_log_flush_staged(&log, d_stage, kMaxT, TensorPhase::Decode, 10, toks, kCommitted, cs, err));
    CHECK(log.records_written() == 4);  // 2 slots x 2 committed tokens

    // Also test direct recording (prefill path) with BF16 data.
    uint16_t* d_bf16 = nullptr;
    const uint16_t h_bf16[4] = {0x3f80u, 0x4000u, 0x4040u, 0x4080u};  // 1, 2, 3, 4
    CHECK(cudaMalloc(&d_bf16, sizeof(h_bf16)) == cudaSuccess);
    CHECK(cudaMemcpy(d_bf16, h_bf16, sizeof(h_bf16), cudaMemcpyHostToDevice) == cudaSuccess);
    const int32_t ptok[1] = {7};
    CHECK(tensor_log_record_direct(&log, 0, "attn_out", TensorPhase::Prefill, 0, ptok, 1, d_bf16, TensorDType::BF16,
                                   0, cs, err));
    CHECK(log.records_written() == 5);
    log.finish();

    // Verify raw bytes in tensors.bin.
    std::ifstream bf(dir / "tensors.bin", std::ios::binary);
    CHECK(bf.good());
    float out_attn[2 * 4] = {};
    int32_t out_ids[2 * 2] = {};
    uint16_t out_bf16[4] = {};
    bf.read(reinterpret_cast<char*>(out_attn), sizeof(out_attn));
    bf.read(reinterpret_cast<char*>(out_ids), sizeof(out_ids));
    bf.read(reinterpret_cast<char*>(out_bf16), sizeof(out_bf16));
    CHECK(std::memcmp(out_attn, h_attn, sizeof(out_attn)) == 0);
    CHECK(std::memcmp(out_ids, h_ids, sizeof(out_ids)) == 0);
    CHECK(std::memcmp(out_bf16, h_bf16, sizeof(out_bf16)) == 0);

    cudaFree(d_bf16);
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaFree(d_stage);
    cudaFree(d_ids);
    cudaFree(d_attn);
    cudaStreamDestroy(cs);
    std::filesystem::remove_all(dir, ec);
}

}  // namespace

int main() {
    test_graph_staged_and_direct();
    if (g_fails != 0) {
        std::printf("tensor_log_cuda_test: %d failure(s)\n", g_fails);
        return 1;
    }
    std::printf("tensor_log_cuda_test: ok\n");
    return 0;
}
