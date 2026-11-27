#!/usr/bin/env python3
"""Stage A Entrypoint: Reference-Strength-Perturbed Flow-GRPO Post-Training."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.backbone.flux_makeup_engine import FluxMakeupEngine
from src.metrics.evaluator import MakeupEvaluator
from src.posttrain.grpo_trainer import FlowGRPOTrainer, GRPOConfig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=ROOT / "data" / "splits" / "manifest.json")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "stage_a_grpo")
    parser.add_argument("--updates", type=int, default=40)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--w-id", type=float, default=1.5)
    parser.add_argument("--w-makeup", type=float, default=1.2)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--kl-beta", type=float, default=0.04)
    parser.add_argument("--sde-noise", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    engine = FluxMakeupEngine(
        flux_kontext_dir=ROOT / "weights" / "FLUX.1-Kontext-dev",
        flux_makeup_dir=ROOT / "weights" / "FLUX-Makeup",
        prompt_cache_path=ROOT / "data" / "cache" / "prompt_makeup_embeds.pt",
        dit_device="cuda:0",
        aux_device="cuda:1",
        quantization="nf4",
    )
    evaluator = MakeupEvaluator(engine.face_parser, device="cuda:1", use_insightface=True)

    cfg = GRPOConfig(
        total_updates=args.updates,
        eval_every=args.eval_every,
        w_id=args.w_id,
        w_makeup=args.w_makeup,
        lr=args.lr,
        kl_beta=args.kl_beta,
        sde_noise_scale=args.sde_noise,
        seed=args.seed,
    )
    trainer = FlowGRPOTrainer(engine, evaluator, cfg, args.out_dir)
    ckpt = trainer.train(manifest["pairs"]["train"], manifest["pairs"]["val"])
    print(f"[Stage A GRPO] Finished! Checkpoint saved -> {ckpt}", flush=True)


if __name__ == "__main__":
    main()
