"""Exact VRAM and CPU/GPU layer-offload planner for GGUF and FP8 LLM deployments."""
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union


@dataclass(frozen=True)
class QuantSpec:
    """Bit-width and super-block metadata for a quantization format."""

    name: str
    bits_per_weight: float
    block_size: int
    effective_bpw: float
    kv_supported: bool
    speed_multiplier: float
    quality_tier: str


QUANT_SPECS: Dict[str, QuantSpec] = {
    "FP32": QuantSpec("FP32", 32.0, 1, 32.0, True, 0.45, "lossless"),
    "FP16": QuantSpec("FP16", 16.0, 1, 16.0, True, 1.00, "reference"),
    "BF16": QuantSpec("BF16", 16.0, 1, 16.0, True, 1.00, "reference"),
    "FP8_E4M3": QuantSpec("FP8_E4M3", 8.0, 1, 8.0, True, 1.45, "near-lossless"),
    "Q8_0": QuantSpec("Q8_0", 8.0, 32, 8.50, True, 1.35, "near-lossless"),
    "Q6_K": QuantSpec("Q6_K", 6.0, 256, 6.56, False, 1.50, "very-high"),
    "Q5_K_M": QuantSpec("Q5_K_M", 5.0, 256, 5.69, False, 1.65, "high"),
    "Q4_K_M": QuantSpec("Q4_K_M", 4.0, 256, 4.85, False, 1.85, "balanced"),
    "Q4_0": QuantSpec("Q4_0", 4.0, 32, 4.50, True, 1.90, "compact"),
    "IQ4_XS": QuantSpec("IQ4_XS", 4.0, 256, 4.25, False, 1.80, "balanced-compact"),
    "IQ3_XS": QuantSpec("IQ3_XS", 3.0, 256, 3.30, False, 1.95, "aggressive"),
    "Q2_K": QuantSpec("Q2_K", 2.0, 256, 2.95, False, 2.05, "extreme"),
}


@dataclass(frozen=True)
class ModelArch:
    """Transformer architecture dimensions including GQA and optional MoE."""

    name: str
    num_layers: int
    hidden_dim: int
    intermediate_dim: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    vocab_size: int
    num_experts: int = 1
    active_experts: int = 1
    tie_embeddings: bool = False

    @property
    def kv_dim(self) -> int:
        return self.num_kv_heads * self.head_dim

    @property
    def q_dim(self) -> int:
        return self.num_q_heads * self.head_dim

    def layer_param_count(self) -> int:
        """Parameters in a single transformer decoder layer (attn + SwiGLU FFN + norms)."""
        # Q, K, V, O projections
        attn = (
            self.hidden_dim * self.q_dim
            + 2 * (self.hidden_dim * self.kv_dim)
            + self.q_dim * self.hidden_dim
        )
        # SwiGLU FFN: gate, up, down across all experts + router weights if MoE
        ffn_per_expert = 3 * self.hidden_dim * self.intermediate_dim
        router = self.hidden_dim * self.num_experts if self.num_experts > 1 else 0
        norms = 2 * self.hidden_dim
        return attn + (self.num_experts * ffn_per_expert) + router + norms

    def embedding_and_head_params(self) -> Tuple[int, int]:
        emb = self.vocab_size * self.hidden_dim
        head = 0 if self.tie_embeddings else self.vocab_size * self.hidden_dim
        return emb, head + self.hidden_dim

    def total_params(self) -> int:
        emb, head = self.embedding_and_head_params()
        return emb + head + (self.num_layers * self.layer_param_count())


MODEL_PRESETS: Dict[str, ModelArch] = {
    "llama3-8b": ModelArch("llama3-8b", 32, 4096, 14336, 32, 8, 128, 128256),
    "llama3-70b": ModelArch("llama3-70b", 80, 8192, 28672, 64, 8, 128, 128256),
    "qwen2.5-14b": ModelArch("qwen2.5-14b", 48, 5120, 13824, 40, 8, 128, 152064),
    "qwen2.5-32b": ModelArch("qwen2.5-32b", 64, 5120, 27648, 40, 8, 128, 152064),
    "mixtral-8x7b": ModelArch("mixtral-8x7b", 32, 4096, 14336, 32, 8, 128, 32000, num_experts=8, active_experts=2),
}


@dataclass
class OffloadPlan:
    """Detailed VRAM/RAM breakdown and layer-by-layer CPU/GPU placement plan."""

    model_name: str
    weight_quant: str
    kv_quant: str
    context_length: int
    batch_size: int
    gpu_vram_budget_gb: float
    total_layers: int
    gpu_layers: int
    cpu_layers: int
    total_params_b: float
    gpu_weights_gb: float
    cpu_weights_gb: float
    gpu_kv_cache_gb: float
    cpu_kv_cache_gb: float
    activation_scratchpad_gb: float
    runtime_overhead_gb: float
    total_gpu_used_gb: float
    total_cpu_ram_gb: float
    vram_headroom_gb: float
    fits_fully_on_gpu: bool
    estimated_tok_s_factor: float
    layer_allocation: List[str]


_GIB = float(1024 ** 3)


class GGUFVramPlanner:
    """Plans quantized LLM memory footprints and optimal CPU/GPU layer offload splits."""

    def __init__(self, runtime_overhead_mb: float = 450.0, flash_attention: bool = True) -> None:
        self.runtime_overhead_bytes = int(runtime_overhead_mb * 1024 * 1024)
        self.flash_attention = flash_attention

    @staticmethod
    def resolve_model(model: Union[str, ModelArch]) -> ModelArch:
        if isinstance(model, ModelArch):
            return model
        key = model.lower().strip()
        if key not in MODEL_PRESETS:
            raise KeyError(f"Unknown model preset: {model}. Known: {sorted(MODEL_PRESETS)}")
        return MODEL_PRESETS[key]

    @staticmethod
    def resolve_quant(quant: str, for_kv: bool = False) -> QuantSpec:
        key = quant.upper().strip()
        if key not in QUANT_SPECS:
            raise KeyError(f"Unknown quant format: {quant}. Known: {sorted(QUANT_SPECS)}")
        spec = QUANT_SPECS[key]
        if for_kv and not spec.kv_supported:
            raise ValueError(f"Quant {quant} is not supported for KV cache; use FP16, FP8_E4M3, Q8_0, or Q4_0")
        return spec

    @staticmethod
    def _quant_bytes(param_count: int, spec: QuantSpec) -> int:
        return int((param_count * spec.effective_bpw) / 8.0)

    def estimate_kv_cache_per_layer_bytes(
        self,
        arch: ModelArch,
        kv_spec: QuantSpec,
        context_length: int,
        batch_size: int = 1,
    ) -> int:
        # 2 tensors (K and V) per layer
        elements_per_layer = 2 * batch_size * context_length * arch.kv_dim
        return int((elements_per_layer * kv_spec.effective_bpw) / 8.0)

    def estimate_scratchpad_bytes(
        self,
        arch: ModelArch,
        context_length: int,
        batch_size: int = 1,
        ubatch_tokens: int = 512,
    ) -> int:
        tokens = min(context_length, ubatch_tokens) * batch_size
        # FFN gate/up/down FP16/FP32 working tensors + logits buffer
        ffn_buf = tokens * (arch.hidden_dim + arch.intermediate_dim) * 4
        logits_buf = batch_size * arch.vocab_size * 4
        if self.flash_attention:
            attn_buf = batch_size * arch.num_q_heads * tokens * 64 * 2
        else:
            attn_buf = batch_size * arch.num_q_heads * context_length * tokens * 2
        return int(ffn_buf + logits_buf + attn_buf)

    def plan_offload(
        self,
        model: Union[str, ModelArch],
        gpu_vram_gb: float,
        weight_quant: str = "Q4_K_M",
        kv_quant: str = "FP16",
        context_length: int = 8192,
        batch_size: int = 1,
    ) -> OffloadPlan:
        """Compute exact memory components and maximize GPU-resident layers within budget."""
        if gpu_vram_gb < 0.0:
            raise ValueError("gpu_vram_gb cannot be negative")
        if context_length <= 0 or batch_size <= 0:
            raise ValueError("context_length and batch_size must be positive")

        arch = self.resolve_model(model)
        w_spec = self.resolve_quant(weight_quant, for_kv=False)
        kv_spec = self.resolve_quant(kv_quant, for_kv=True)

        budget_bytes = int(gpu_vram_gb * _GIB)
        emb_params, head_params = arch.embedding_and_head_params()
        # Output head & norms are placed on GPU whenever any layers run on GPU; embeddings stay CPU if tight
        head_bytes = self._quant_bytes(head_params, QUANT_SPECS["Q6_K"] if w_spec.effective_bpw < 6 else w_spec)
        emb_bytes = self._quant_bytes(emb_params, w_spec)
        layer_bytes = self._quant_bytes(arch.layer_param_count(), w_spec)
        kv_layer_bytes = self.estimate_kv_cache_per_layer_bytes(arch, kv_spec, context_length, batch_size)
        scratch_bytes = self.estimate_scratchpad_bytes(arch, context_length, batch_size)

        fixed_gpu_bytes = self.runtime_overhead_bytes + scratch_bytes + head_bytes
        per_gpu_layer_cost = layer_bytes + kv_layer_bytes

        # Try fitting embeddings + all layers on GPU first
        full_gpu_bytes = fixed_gpu_bytes + emb_bytes + arch.num_layers * per_gpu_layer_cost
        if full_gpu_bytes <= budget_bytes:
            gpu_layers = arch.num_layers
            emb_on_gpu = True
        else:
            emb_on_gpu = False
            avail = max(0, budget_bytes - fixed_gpu_bytes)
            gpu_layers = min(arch.num_layers, avail // max(1, per_gpu_layer_cost))
            if gpu_layers == 0 and budget_bytes < fixed_gpu_bytes:
                # Pure CPU fallback when GPU budget cannot even hold runtime/scratchpad
                fixed_gpu_bytes = 0

        cpu_layers = arch.num_layers - gpu_layers
        gpu_weights = (gpu_layers * layer_bytes) + (head_bytes if gpu_layers > 0 else 0) + (emb_bytes if emb_on_gpu else 0)
        cpu_weights = (cpu_layers * layer_bytes) + (0 if gpu_layers > 0 else head_bytes) + (0 if emb_on_gpu else emb_bytes)
        gpu_kv = gpu_layers * kv_layer_bytes
        cpu_kv = cpu_layers * kv_layer_bytes

        total_gpu_used = (gpu_weights + gpu_kv + scratch_bytes + self.runtime_overhead_bytes) if gpu_layers > 0 else 0
        total_cpu_ram = cpu_weights + cpu_kv + (scratch_bytes if gpu_layers == 0 else 0)
        headroom = budget_bytes - total_gpu_used

        gpu_frac = gpu_layers / float(arch.num_layers)
        # PCIe/CPU bottleneck penalizes partial offload sharply
        if gpu_layers == arch.num_layers:
            tok_factor = w_spec.speed_multiplier
        else:
            tok_factor = w_spec.speed_multiplier * (0.08 + 0.32 * (gpu_frac ** 1.5))

        allocation = ["GPU" if i < gpu_layers else "CPU" for i in range(arch.num_layers)]

        return OffloadPlan(
            model_name=arch.name,
            weight_quant=w_spec.name,
            kv_quant=kv_spec.name,
            context_length=context_length,
            batch_size=batch_size,
            gpu_vram_budget_gb=round(gpu_vram_gb, 3),
            total_layers=arch.num_layers,
            gpu_layers=gpu_layers,
            cpu_layers=cpu_layers,
            total_params_b=round(arch.total_params() / 1e9, 2),
            gpu_weights_gb=round(gpu_weights / _GIB, 3),
            cpu_weights_gb=round(cpu_weights / _GIB, 3),
            gpu_kv_cache_gb=round(gpu_kv / _GIB, 3),
            cpu_kv_cache_gb=round(cpu_kv / _GIB, 3),
            activation_scratchpad_gb=round((scratch_bytes if gpu_layers > 0 else 0) / _GIB, 3),
            runtime_overhead_gb=round((self.runtime_overhead_bytes if gpu_layers > 0 else 0) / _GIB, 3),
            total_gpu_used_gb=round(total_gpu_used / _GIB, 3),
            total_cpu_ram_gb=round(total_cpu_ram / _GIB, 3),
            vram_headroom_gb=round(headroom / _GIB, 3),
            fits_fully_on_gpu=(gpu_layers == arch.num_layers and headroom >= 0),
            estimated_tok_s_factor=round(tok_factor, 3),
            layer_allocation=allocation,
        )

    def recommend_configs(
        self,
        model: Union[str, ModelArch],
        gpu_vram_gb: float,
        context_length: int = 8192,
        candidate_quants: Optional[List[str]] = None,
        kv_quant: str = "Q8_0",
    ) -> List[OffloadPlan]:
        """Sweep candidate quantizations and rank by full GPU fit and speed."""
        quants = candidate_quants or ["FP16", "FP8_E4M3", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "IQ4_XS", "Q2_K"]
        plans = [
            self.plan_offload(model, gpu_vram_gb, weight_quant=q, kv_quant=kv_quant, context_length=context_length)
            for q in quants
        ]
        plans.sort(key=lambda p: (not p.fits_fully_on_gpu, -p.gpu_layers, -QUANT_SPECS[p.weight_quant].effective_bpw))
        return plans
