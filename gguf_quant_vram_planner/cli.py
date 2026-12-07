"""CLI for GGUF Quant VRAM Planner."""
import argparse
import json
from dataclasses import asdict
from typing import List, Optional
from .core import GGUFVramPlanner, MODEL_PRESETS, QUANT_SPECS


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Plan GGUF quantization and CPU/GPU VRAM offload")
    parser.add_argument("--model", default="llama3-8b", choices=sorted(MODEL_PRESETS), help="Model preset")
    parser.add_argument("--vram-gb", type=float, default=8.0, help="Available GPU VRAM in GiB")
    parser.add_argument("--quant", default="Q4_K_M", choices=sorted(QUANT_SPECS), help="Weight quantization")
    parser.add_argument("--kv-quant", default="Q8_0", help="KV cache quantization (FP16, FP8_E4M3, Q8_0, Q4_0)")
    parser.add_argument("--ctx", type=int, default=8192, help="Context length in tokens")
    parser.add_argument("--batch", type=int, default=1, help="Batch size")
    parser.add_argument("--recommend", action="store_true", help="Sweep and rank candidate quantizations")
    args = parser.parse_args(argv)

    planner = GGUFVramPlanner()
    if args.recommend:
        plans = planner.recommend_configs(args.model, args.vram_gb, context_length=args.ctx, kv_quant=args.kv_quant)
        payload = {"recommendations": [asdict(p) for p in plans]}
    else:
        plan = planner.plan_offload(
            args.model,
            args.vram_gb,
            weight_quant=args.quant,
            kv_quant=args.kv_quant,
            context_length=args.ctx,
            batch_size=args.batch,
        )
        payload = asdict(plan)
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
