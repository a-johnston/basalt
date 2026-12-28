// tests/core/tensor_log_test.cpp - unit tests for basalt::core::TensorLog (CPU only).
#include "basalt/core/tensor_log.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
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

std::vector<TensorDesc> sample_catalog() {
    return {
        {"embed", TensorDType::F32, {4}, false},
        {"attn_in", TensorDType::F32, {4}, true},
        {"attn_out", TensorDType::F32, {4}, true},
        {"ffn_out", TensorDType::F32, {4}, true},
        {"routing_ids", TensorDType::I32, {2}, true},
        {"logits", TensorDType::F32, {8}, false},
    };
}

void test_spec_parsing() {
    TensorLogConfig cfg;
    cfg.spec = "embed,0+39:attn_out+ffn_out,3-39/4:attn_in,global:logits";
    cfg.mode = "stats";

    TensorLog log;
    std::string err;
    CHECK(log.init(cfg, 40, sample_catalog(), err));
    CHECK(err.empty());
    CHECK(log.active());
    CHECK(!log.raw_mode());

    CHECK(log.wants(-1, "embed"));
    CHECK(log.wants(-1, "logits"));
    CHECK(log.wants(0, "attn_out"));
    CHECK(log.wants(0, "ffn_out"));
    CHECK(log.wants(39, "attn_out"));
    CHECK(log.wants(39, "ffn_out"));
    CHECK(!log.wants(1, "attn_out"));
    CHECK(!log.wants(0, "attn_in"));

    // Strided QSA layers: 3, 7, 11, ..., 39 (10 layers).
    int qsa_count = 0;
    for (int l = 0; l < 40; ++l) {
        const bool expected = (l % 4) == 3;
        CHECK(log.wants(l, "attn_in") == expected);
        if (expected) ++qsa_count;
    }
    CHECK(qsa_count == 10);
    // Total slots: embed (1) + logits (1) + {0,39}x{attn_out,ffn_out} (4) + 10 attn_in = 16.
    CHECK(log.slot_count() == 16);
    CHECK(log.wants_any_layer(0));
    CHECK(log.wants_any_layer(3));
    CHECK(!log.wants_any_layer(1));
    CHECK(log.wants_tensor("attn_out"));
    CHECK(!log.wants_tensor("routing_ids"));

    // Staging layout must be 256-byte aligned and non-overlapping.
    const size_t total = log.stage_bytes(8);
    CHECK(total > 0 && (total % 256) == 0);
    for (int i = 0; i < log.slot_count(); ++i) {
        const size_t off = log.slot_stage_offset(i, 8);
        CHECK((off % 256) == 0);
        if (i + 1 < log.slot_count()) {
            const size_t next = log.slot_stage_offset(i + 1, 8);
            CHECK(off + log.slot(i).bytes * 8 <= next);
        }
    }
}

void test_validation_errors() {
    auto expect_fail = [](const TensorLogConfig& cfg, const char* substr) {
        TensorLog log;
        std::string err;
        CHECK(!log.init(cfg, 40, sample_catalog(), err));
        CHECK(err.find(substr) != std::string::npos);
    };

    expect_fail({"0:nonexistent", "", "stats", ""}, "unknown tensor");
    expect_fail({"40:attn_out", "", "stats", ""}, "out of range");
    expect_fail({"0:embed", "", "stats", ""}, "global tensor");
    expect_fail({"global:attn_out", "", "stats", ""}, "layer-scoped");
    expect_fail({"0:attn_out", "", "raw", ""}, "requires --log-tensors-out");
    expect_fail({"0:attn_out", "", "stats", "bogus:0-5"}, "unknown phase");
    expect_fail({"0:attn_out", "", "stats", "decode:5-2"}, "invalid range");
    expect_fail({"0-10/0:attn_out", "", "stats", ""}, "invalid step");
}

void test_range_filtering() {
    TensorLogConfig cfg;
    cfg.spec = "0:attn_out";
    cfg.mode = "stats";
    cfg.range = "decode:2-6/2+10";

    TensorLog log;
    std::string err;
    CHECK(log.init(cfg, 4, sample_catalog(), err));
    CHECK(!log.wants_phase(TensorPhase::Prefill));
    CHECK(log.wants_phase(TensorPhase::Decode));
    CHECK(!log.wants_token(TensorPhase::Prefill, 2));
    CHECK(!log.wants_token(TensorPhase::Decode, 1));
    CHECK(log.wants_token(TensorPhase::Decode, 2));
    CHECK(!log.wants_token(TensorPhase::Decode, 3));
    CHECK(log.wants_token(TensorPhase::Decode, 4));
    CHECK(log.wants_token(TensorPhase::Decode, 6));
    CHECK(!log.wants_token(TensorPhase::Decode, 8));
    CHECK(log.wants_token(TensorPhase::Decode, 10));
    CHECK(log.wants_any_token(TensorPhase::Decode, 0, 3));
    CHECK(!log.wants_any_token(TensorPhase::Decode, 7, 3));
}

void test_stats_all_dtypes() {
    const float f32[4] = {-2.0f, 0.0f, 2.0f, std::numeric_limits<float>::quiet_NaN()};
    const TensorStats s32 = compute_tensor_stats(f32, 4, TensorDType::F32);
    CHECK(s32.nonfinite == 1);
    CHECK(std::fabs(s32.min - (-2.0)) < 1e-6);
    CHECK(std::fabs(s32.max - 2.0) < 1e-6);
    CHECK(std::fabs(s32.mean - 0.0) < 1e-6);
    CHECK(std::fabs(s32.l2 - std::sqrt(8.0)) < 1e-5);

    // BF16: 1.0f = 0x3f80, -3.0f = 0xc040
    const uint16_t bf16[2] = {0x3f80u, 0xc040u};
    const TensorStats sbf = compute_tensor_stats(bf16, 2, TensorDType::BF16);
    CHECK(sbf.nonfinite == 0);
    CHECK(std::fabs(sbf.min - (-3.0)) < 1e-6);
    CHECK(std::fabs(sbf.max - 1.0) < 1e-6);
    CHECK(std::fabs(sbf.mean - (-1.0)) < 1e-6);

    // F16: 1.5 = 0x3e00, -0.5 = 0xb800
    const uint16_t f16[2] = {0x3e00u, 0xb800u};
    const TensorStats sf16 = compute_tensor_stats(f16, 2, TensorDType::F16);
    CHECK(sf16.nonfinite == 0);
    CHECK(std::fabs(sf16.min - (-0.5)) < 1e-6);
    CHECK(std::fabs(sf16.max - 1.5) < 1e-6);

    const int32_t i32[2] = {7, 13};
    const TensorStats si = compute_tensor_stats(i32, 2, TensorDType::I32);
    CHECK(si.nonfinite == 0);
    CHECK(std::fabs(si.min - 7.0) < 1e-6);
    CHECK(std::fabs(si.max - 13.0) < 1e-6);
    CHECK(std::fabs(si.mean - 10.0) < 1e-6);
}

void test_raw_and_stats_io() {
    const auto dir = std::filesystem::temp_directory_path() / "basalt_tensor_log_test_raw";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);

    const float v0[4] = {1.0f, -2.0f, 3.5f, 4.0f};
    const int32_t ids[2] = {12, 99};

    {
        TensorLogConfig cfg;
        cfg.spec = "0:attn_out+routing_ids";
        cfg.out_dir = dir.string();
        cfg.mode = "raw";

        TensorLog log;
        std::string err;
        CHECK(log.init(cfg, 4, sample_catalog(), err));
        const int sl_a = log.find_slot(0, "attn_out");
        const int sl_r = log.find_slot(0, "routing_ids");
        CHECK(sl_a >= 0 && sl_r >= 0);
        CHECK(log.emit(sl_a, TensorPhase::Decode, 5, 42, v0, TensorDType::F32, err));
        CHECK(log.emit(sl_r, TensorPhase::Decode, 5, 42, ids, TensorDType::I32, err));
        CHECK(log.records_written() == 2);
        CHECK(log.bytes_written() == sizeof(v0) + sizeof(ids));
        log.finish();
    }

    // Verify manifest.jsonl lines.
    std::ifstream mf(dir / "manifest.jsonl");
    CHECK(mf.good());
    std::string l0, l1;
    CHECK(static_cast<bool>(std::getline(mf, l0)));
    CHECK(static_cast<bool>(std::getline(mf, l1)));
    CHECK(l0.find("\"name\":\"attn_out\"") != std::string::npos);
    CHECK(l0.find("\"pos\":5") != std::string::npos);
    CHECK(l0.find("\"token\":42") != std::string::npos);
    CHECK(l0.find("\"offset\":0") != std::string::npos);
    CHECK(l0.find("\"bytes\":16") != std::string::npos);
    CHECK(l1.find("\"name\":\"routing_ids\"") != std::string::npos);
    CHECK(l1.find("\"offset\":16") != std::string::npos);
    CHECK(l1.find("\"values\":[12,99]") != std::string::npos);

    // Verify raw tensors.bin payload matches bitwise.
    std::ifstream bf(dir / "tensors.bin", std::ios::binary);
    CHECK(bf.good());
    float r0[4] = {};
    int32_t rids[2] = {};
    bf.read(reinterpret_cast<char*>(r0), sizeof(r0));
    bf.read(reinterpret_cast<char*>(rids), sizeof(rids));
    CHECK(std::memcmp(r0, v0, sizeof(v0)) == 0);
    CHECK(std::memcmp(rids, ids, sizeof(ids)) == 0);

    std::filesystem::remove_all(dir, ec);

    // Verify stats-only mode creates manifest.jsonl without tensors.bin.
    const auto sdir = std::filesystem::temp_directory_path() / "basalt_tensor_log_test_stats";
    std::filesystem::remove_all(sdir, ec);
    {
        TensorLogConfig cfg;
        cfg.spec = "0:attn_out";
        cfg.out_dir = sdir.string();
        cfg.mode = "stats";

        TensorLog log;
        std::string err;
        CHECK(log.init(cfg, 4, sample_catalog(), err));
        CHECK(log.emit(log.find_slot(0, "attn_out"), TensorPhase::Prefill, 0, 7, v0, TensorDType::F32, err));
        log.finish();
    }
    CHECK(std::filesystem::exists(sdir / "manifest.jsonl"));
    CHECK(!std::filesystem::exists(sdir / "tensors.bin"));
    std::filesystem::remove_all(sdir, ec);
}

}  // namespace

int main() {
    test_spec_parsing();
    test_validation_errors();
    test_range_filtering();
    test_stats_all_dtypes();
    test_raw_and_stats_io();
    if (g_fails != 0) {
        std::printf("tensor_log_test: %d failure(s)\n", g_fails);
        return 1;
    }
    std::printf("tensor_log_test: ok\n");
    return 0;
}
