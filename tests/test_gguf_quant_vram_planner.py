import contextlib
import io
import json
import unittest
from gguf_quant_vram_planner import GGUFVramPlanner, ModelArch
from gguf_quant_vram_planner.cli import main


class TestGGUFQuantVRAMPlanner(unittest.TestCase):
    def test_llama3_8b_q4_km_fits_on_8gb_gpu(self):
        planner = GGUFVramPlanner()
        plan = planner.plan_offload("llama3-8b", gpu_vram_gb=8.0, weight_quant="Q4_K_M", kv_quant="Q8_0", context_length=8192)
        self.assertTrue(plan.fits_fully_on_gpu)
        self.assertEqual(plan.gpu_layers, 32)
        self.assertEqual(plan.cpu_layers, 0)
        self.assertLessEqual(plan.total_gpu_used_gb, 8.0)

    def test_fp16_exceeds_8gb_and_offloads_layers_to_cpu(self):
        planner = GGUFVramPlanner()
        plan = planner.plan_offload("llama3-8b", gpu_vram_gb=8.0, weight_quant="FP16", kv_quant="FP16", context_length=4096)
        self.assertFalse(plan.fits_fully_on_gpu)
        self.assertGreater(plan.cpu_layers, 0)
        self.assertGreater(plan.gpu_layers, 0)
        self.assertEqual(len(plan.layer_allocation), 32)

    def test_kv_cache_quantization_reduces_vram(self):
        planner = GGUFVramPlanner()
        p_fp16 = planner.plan_offload("llama3-8b", gpu_vram_gb=24.0, weight_quant="Q8_0", kv_quant="FP16", context_length=32768)
        p_q8 = planner.plan_offload("llama3-8b", gpu_vram_gb=24.0, weight_quant="Q8_0", kv_quant="Q8_0", context_length=32768)
        p_q4 = planner.plan_offload("llama3-8b", gpu_vram_gb=24.0, weight_quant="Q8_0", kv_quant="Q4_0", context_length=32768)
        self.assertGreater(p_fp16.gpu_kv_cache_gb, p_q8.gpu_kv_cache_gb)
        self.assertGreater(p_q8.gpu_kv_cache_gb, p_q4.gpu_kv_cache_gb)

    def test_moe_architecture_counts_all_experts(self):
        planner = GGUFVramPlanner()
        plan = planner.plan_offload("mixtral-8x7b", gpu_vram_gb=24.0, weight_quant="IQ4_XS", kv_quant="FP8_E4M3")
        self.assertGreater(plan.total_params_b, 40.0)
        self.assertGreater(plan.cpu_layers, 0)

    def test_recommend_configs_ranks_full_gpu_fits_first(self):
        planner = GGUFVramPlanner()
        recs = planner.recommend_configs("llama3-8b", gpu_vram_gb=6.0, context_length=4096)
        self.assertTrue(recs[0].fits_fully_on_gpu)
        self.assertIn(recs[0].weight_quant, {"Q4_K_M", "IQ4_XS", "Q5_K_M", "Q2_K"})

    def test_custom_model_arch_and_cli(self):
        custom = ModelArch("tiny-1b", 16, 2048, 5632, 16, 4, 128, 32000)
        plan = GGUFVramPlanner().plan_offload(custom, gpu_vram_gb=4.0, weight_quant="FP8_E4M3")
        self.assertTrue(plan.fits_fully_on_gpu)

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = main(["--model", "llama3-8b", "--vram-gb", "8.0", "--recommend"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertGreaterEqual(len(data["recommendations"]), 5)
