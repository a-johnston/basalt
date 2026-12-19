"""Tests for tools/convert/checkpoint_mistral5_exl3.py (fork-only): transformers names of an ExLlamaV3 export of Mistral 5
read under the consolidated release's names (a mixer's FFN under the mixer's index when it is an MoE, under its own when it
is a dense MLP; the MTP block; the top-level tensors; the vision tower left out), and params.json rebuilt from config.json.
The packs themselves were checked against a real checkpoint (decoded tensors against another export, the quality suite)."""
from __future__ import annotations

import copy
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import checkpoint_mistral5 as M5  # noqa: E402
import checkpoint_mistral5_exl3 as E  # noqa: E402
import model_sections as S  # noqa: E402

PATTERN = "M-M*EMEM-"   # mixers at 0, 2, 3, 5, 7; dense MLPs at 1 and 8 (their own index); MoE after 3 and 5 (theirs)
L = "model.language_model.layers."


def config() -> dict:
    tc = {"model_type": "nemochonk_text", "hybrid_layer_pattern": PATTERN, "hidden_size": 128, "head_dim": 128,
          "intermediate_size": 256, "num_attention_heads": 2, "num_key_value_heads": 1, "rms_norm_eps": 1e-05,
          "vocab_size": 1262, "max_position_embeddings": 4096, "squared_relu_tanh_clamp_scale": 16.0,
          "ffn_type": "squared_relu", "dsa_topk": 16, "dsa_n_heads": 2, "dsa_head_dim": 128, "dsa_norm_eps": 1e-06,
          "mtp_dsa_topk": 16, "mtp_dsa_n_heads": 2, "mtp_dsa_head_dim": 128, "mtp_dsa_norm_eps": 1e-06,
          "moe_num_experts": 4, "moe_num_experts_per_tok": 2, "moe_routed_scale": 3.16, "moe_expert_hidden_dim": 128,
          "moe_num_shared_experts": 1, "moe_expert_latent_dim": 64, "moe_expert_latent_rms_norm": True,
          "moe_shortcut_pos1": True, "moe_router_bias_space": "score", "gdp_n_qk_heads": 2, "gdp_n_v_heads": 2,
          "gdp_qk_head_dim": 64, "gdp_v_head_dim": 64, "gdp_conv_kernel_size": 4, "gdp_decay_lower_bound": None,
          "gdp_num_householder": 2, "wide_residual_num_streams": 3, "wide_residual_max_forget": 0.1,
          "mtp_num_hidden_layers": 1, "mtp_depth": 3, "mtp_is_moe": True, "mtp_norm_strategy": "megatron",
          "mtp_shortcut_moe": True}
    return {"model_type": "nemochonk", "text_config": tc}


class TestReleaseName(unittest.TestCase):
    def test_places(self):
        cases = {
            L + "0.mixer.q_proj.trellis": "layers.0.attention.wq.trellis",
            L + "0.mixer.conv1d.weight": "layers.0.attention.conv1d.weight",
            L + "0.mixer.A_log": "layers.0.attention.decay.A_log",
            L + "0.attention_norm.weight": "layers.0.attention_norm.weight",
            L + "0.ffn_norm.weight": "layers.1.ffn_norm.weight",
            L + "0.ffn.w1.trellis": "layers.1.ffn.ffn.w1.trellis",
            L + "2.mixer.indexer_k_norm.weight": "layers.3.attention.indexer.k_norm.weight",
            L + "2.attention_connection.writer.retention_logit": "layers.3.attention_connection.writer.discount.retention_logit",
            L + "2.ffn_connection.reader.read_logit": "layers.3.ffn_connection.reader.read_logit",
            L + "2.ffn.experts.3.w2.svh": "layers.3.experts.3.w2.svh",
            L + "2.ffn.shared_w1.suh": "layers.3.shared_experts.w1.suh",
            L + "3.ffn.routed_expert_up_proj.mul1": "layers.5.routed_expert_up_proj.mul1",
            L + "4.ffn.w2.trellis": "layers.8.ffn.ffn.w2.trellis",
            "mtp.layers.0.mixer.q_proj.trellis": "mtp_layers.0.attention.wq.trellis",
            "mtp.layers.0.ffn.gate.weight": "mtp_layers.0.gate.weight",
            "mtp.fc.trellis": "mtp_linear.trellis",
            "mtp.pre_fc_norm_embedding.weight": "mtp_norm_e.weight",
            "lm_head.mul1": "output.mul1",
            "model.language_model.embed_tokens.signs": "tok_embeddings.signs",
            "model.language_model.wide_residual_readout.read_logit": "wide_residual_readout.read_logit",
        }
        for hf, release in cases.items():
            self.assertEqual(E.release_name(hf, PATTERN), release, hf)
        self.assertIsNone(E.release_name("model.vision_tower.transformer.layers.0.attention.q_proj.weight", PATTERN))
        self.assertIsNone(E.release_name("model.multi_modal_projector.linear_1.weight", PATTERN))

    def test_refused(self):
        for hf in (L + "1.ffn.w1.trellis",              # the mixer at 2 has a mixer after it, no FFN
                   L + "5.mixer.q_proj.trellis",         # five mixers
                   L + "0.mixer.bogus.weight", L + "2.ffn.bogus.weight", L + "0.bogus.weight",
                   "mtp.layers.1.ffn.gate.weight", "model.language_model.something.weight"):
            with self.assertRaises(S.ConvertError, msg=hf):
                E.release_name(hf, PATTERN)


class TestParams(unittest.TestCase):
    def test_geometry(self):
        prm = E.params_from_config(config())
        self.assertEqual(prm["dsa"]["sharing"], "off,off,off,full,off,off,off,off,off")
        self.assertEqual(prm["n_layers"], len(PATTERN))
        g = M5.Geometry(prm)
        self.assertEqual((g.n_embd, g.mtp["n_layers"]), (128, 1))

    def test_refused(self):
        for key, value in (("ffn_type", "swiglu"), ("moe_router_bias_space", "logit"), ("mtp_dsa_topk", 32)):
            cfg = copy.deepcopy(config())
            cfg["text_config"][key] = value
            with self.assertRaises(S.ConvertError, msg=key):
                E.params_from_config(cfg)
        with self.assertRaises(S.ConvertError):
            E.params_from_config({"model_type": "qwen3", "text_config": config()["text_config"]})


if __name__ == "__main__":
    unittest.main()
