#!/usr/bin/env python3
"""Stage B3 Entrypoint: Differentiable Multi-Reward ReFL Post-Training (ID/Geom/Bg + Learned Makeup-RM)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from src.backbone.flux_makeup_engine import FluxMakeupEngine
from src.metrics.evaluator import MakeupEvaluator
from src.posttrain.refl_trainer import ReFLConfig, ReFLTrainer
from src.reward.differentiable_id_reward import DifferentiableIdentityGeomReward
from src.reward.makeup_rm import MakeupContrastiveEncoder, MakeupRewardModel


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=ROOT / "data" / "splits" / "manifest.json")
    parser.add_argument("--rm-ckpt", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "stage_b_refl")
    parser.add_argument("--updates", type=int, default=60)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--w-makeup", type=float, default=1.0)
    parser.add_argument("--w-id", type=float, default=2.0)
    parser.add_argument("--w-geom", type=float, default=0.5)
    parser.add_argument("--w-bg", type=float, default=1.2)
    parser.add_argument("--w-anchor", type=float, default=0.25)
    parser.add_argument("--lr", type=float, default=3e-5)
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
    id_reward = DifferentiableIdentityGeomReward(engine.face_parser, device="cuda:1")

    rm_payload = torch.load(str(args.rm_ckpt), map_location="cuda:1", weights_only=False)
    enc = MakeupContrastiveEncoder(backbone_name=rm_payload["backbone_name"]).to("cuda:1")
    makeup_rm = MakeupRewardModel(enc, compact_head=bool(rm_payload.get("compact_head", False))).to("cuda:1")
    makeup_rm.load_state_dict(rm_payload["state_dict"])
    makeup_rm.eval()

    cfg = ReFLConfig(
        total_updates=args.updates,
        grad_accum=args.grad_accum,
        eval_every=args.eval_every,
        w_makeup_rm=args.w_makeup,
        w_id=args.w_id,
        w_geom=args.w_geom,
        w_bg=args.w_bg,
        w_anchor=args.w_anchor,
        lr=args.lr,
        seed=args.seed,
    )
    trainer = ReFLTrainer(engine, id_reward, makeup_rm, evaluator, cfg, args.out_dir)
    ckpt = trainer.train(manifest["pairs"]["train"], manifest["pairs"]["val"])
    print(f"[Stage B ReFL] Finished! Checkpoint saved -> {ckpt}", flush=True)


if __name__ == "__main__":
    main()
