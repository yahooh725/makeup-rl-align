#!/usr/bin/env python3
"""Phase 1 Smoke Test & Verification:
1. Load FluxMakeupEngine (NF4 DiT on GPU 0, VAE + BiSeNet on GPU 1) and report exact VRAM usage.
2. Run deterministic baseline inference on official vendor/FLUX-Makeup/eval_img pairs across
   reference condition injection strength alpha in {0.0, 0.4, 0.7, 1.0, 1.3, 1.6}.
3. Save side-by-side comparison grids and quantitative 4D metrics.
4. Verify non-zero gradients on trainable post-LoRA for BOTH:
   - Flow-GRPO step log-probability backward
   - Single-step x0_hat ReFL differentiable backward through checkpointed VAE + Differentiable ID Reward.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from PIL import Image, ImageDraw

from src.backbone.flux_makeup_engine import FluxMakeupEngine
from src.metrics.evaluator import MakeupEvaluator
from src.reward.differentiable_id_reward import DifferentiableIdentityGeomReward


def make_labeled_strip(items: list[tuple[str, Image.Image]], tile_size: int = 384) -> Image.Image:
    header = 34
    canvas = Image.new("RGB", (tile_size * len(items), tile_size + header), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    for idx, (label, img) in enumerate(items):
        tile = img.convert("RGB").resize((tile_size, tile_size), Image.BICUBIC)
        x0 = idx * tile_size
        canvas.paste(tile, (x0, header))
        draw.text((x0 + 10, 8), label, fill=(245, 245, 248))
    return canvas


def vram_mb(dev_idx: int) -> dict:
    return {
        "allocated_mb": round(torch.cuda.memory_allocated(dev_idx) / 1048576, 1),
        "reserved_mb": round(torch.cuda.memory_reserved(dev_idx) / 1048576, 1),
        "max_allocated_mb": round(torch.cuda.max_memory_allocated(dev_idx) / 1048576, 1),
    }


def main() -> None:
    out_dir = ROOT / "runs" / "phase1_smoke"
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    engine = FluxMakeupEngine(
        flux_kontext_dir=ROOT / "weights" / "FLUX.1-Kontext-dev",
        flux_makeup_dir=ROOT / "weights" / "FLUX-Makeup",
        prompt_cache_path=ROOT / "data" / "cache" / "prompt_makeup_embeds.pt",
        dit_device="cuda:0",
        aux_device="cuda:1",
        quantization="nf4",
    )
    load_sec = time.time() - t0
    print(f"[Phase1] Loaded engine in {load_sec:.1f}s | GPU0={vram_mb(0)} | GPU1={vram_mb(1)}", flush=True)

    evaluator = MakeupEvaluator(engine.face_parser, device="cuda:1", use_insightface=True)

    # Test 2 official FLUX-Makeup eval_img pairs across reference injection strengths
    eval_src_dir = ROOT / "vendor" / "FLUX-Makeup" / "eval_img" / "src"
    eval_ref_dir = ROOT / "vendor" / "FLUX-Makeup" / "eval_img" / "ref"
    sample_names = sorted(p.name for p in eval_src_dir.glob("*.png"))[:2]
    alphas = [0.0, 0.4, 0.7, 1.0, 1.3, 1.6]

    sweep_records = []
    for name in sample_names:
        src_pil = Image.open(eval_src_dir / name).convert("RGB")
        ref_pil = Image.open(eval_ref_dir / name).convert("RGB")
        cond = engine.encode_conditions(src_pil, ref_pil, height=512, width=512)

        strip_items = [("Source", src_pil), ("Reference", ref_pil)]
        for alpha in alphas:
            t_inf = time.time()
            gen = engine.infer(
                src_pil,
                ref_pil,
                ref_strength=alpha,
                ref_strength_mode="attn_bias",
                height=512,
                width=512,
                num_inference_steps=20,
                guidance_scale=2.5,
                seed=42,
                cond=cond,
            )
            dt = time.time() - t_inf
            m = evaluator.evaluate_single(src_pil, ref_pil, gen, eval_size=512)
            m.update({"sample": name, "alpha": alpha, "infer_sec": round(dt, 2)})
            sweep_records.append(m)
            strip_items.append((f"a={alpha:.1f} ID={m['id_arcface']:.2f} MK={m['makeup_fidelity_heuristic']:.2f}", gen))
            print(
                f"  [{name}] alpha={alpha:.1f} | {dt:.2f}s | ID={m['id_arcface']:.3f} "
                f"| RefLeak={m['id_ref_leakage']:.3f} | MK={m['makeup_fidelity_heuristic']:.3f} | BgL1={m['bg_l1']:.4f}",
                flush=True,
            )

        strip = make_labeled_strip(strip_items, tile_size=384)
        strip.save(out_dir / f"alpha_sweep_{Path(name).stem}.jpg", quality=92)

    # Verify gradient flow for both GRPO & ReFL on 2x 3090
    print("\n[Phase1] Verifying GRPO & ReFL gradient flow on 2x3090...", flush=True)
    params = engine.attach_post_lora(rank=16, alpha=16.0, adapt_query=True)

    src_pil = Image.open(eval_src_dir / sample_names[0]).convert("RGB")
    ref_pil = Image.open(eval_ref_dir / sample_names[0]).convert("RGB")
    cond = engine.encode_conditions(src_pil, ref_pil, height=512, width=512)

    # 1) GRPO rollout + step logprob backward
    torch.cuda.reset_peak_memory_stats(0)
    torch.cuda.reset_peak_memory_stats(1)
    rollout = engine.sample_grpo_rollout(cond, ref_strength=1.0, num_steps=8, sde_noise_scale=0.7, seed=101)
    lp, kl_vel = engine.eval_grpo_step_logprob(
        cond,
        rollout["traj_x"][3],
        rollout["traj_x"][4],
        rollout["sigmas"][3],
        rollout["sigmas"][4],
        ref_strength=1.0,
        sde_noise_scale=0.7,
    )
    grpo_loss = -lp + 0.04 * kl_vel
    grpo_loss.backward()
    grpo_grad_nonzero = sum(1 for p in params if p.grad is not None and p.grad.abs().sum().item() > 0)
    grpo_vram = {"gpu0": vram_mb(0), "gpu1": vram_mb(1)}
    for p in params:
        p.grad = None
    print(
        f"  [GRPO Grad Check] loss={grpo_loss.item():.4f} | nonzero_grad_tensors={grpo_grad_nonzero}/{len(params)} | VRAM={grpo_vram}",
        flush=True,
    )

    # 2) ReFL single-step x0_hat -> checkpointed VAE -> Differentiable ID/Geom/Bg Reward backward
    torch.cuda.reset_peak_memory_stats(0)
    torch.cuda.reset_peak_memory_stats(1)
    id_reward = DifferentiableIdentityGeomReward(engine.face_parser, device="cuda:1")
    src_targets = id_reward.prepare_source_targets(src_pil, size=512)
    pred_img, anchor_loss, sigma_t = engine.refl_forward_x0_image(cond, step_idx=6, num_steps=10, ref_strength=1.0, seed=42)
    r_out = id_reward(pred_img, src_targets)
    refl_loss = -1.5 * r_out["r_id"] + 0.3 * r_out["l_geom"] + 0.8 * r_out["l_bg"] + 0.2 * anchor_loss.to(pred_img.device)
    refl_loss.backward()
    refl_grad_nonzero = sum(1 for p in params if p.grad is not None and p.grad.abs().sum().item() > 0)
    refl_vram = {"gpu0": vram_mb(0), "gpu1": vram_mb(1)}
    print(
        f"  [ReFL Grad Check] sigma={sigma_t:.3f} | r_id={r_out['r_id'].item():.4f} | l_bg={r_out['l_bg'].item():.4f} "
        f"| nonzero_grad_tensors={refl_grad_nonzero}/{len(params)} | VRAM={refl_vram}",
        flush=True,
    )

    report = {
        "load_sec": round(load_sec, 2),
        "sweep_records": sweep_records,
        "grpo_check": {
            "loss": float(grpo_loss.item()),
            "nonzero_grad_tensors": grpo_grad_nonzero,
            "total_param_tensors": len(params),
            "vram": grpo_vram,
        },
        "refl_check": {
            "sigma_t": float(sigma_t),
            "r_id": float(r_out["r_id"].item()),
            "l_geom": float(r_out["l_geom"].item()),
            "l_bg": float(r_out["l_bg"].item()),
            "nonzero_grad_tensors": refl_grad_nonzero,
            "total_param_tensors": len(params),
            "vram": refl_vram,
        },
    }
    (out_dir / "phase1_smoke_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    assert grpo_grad_nonzero > 0, "GRPO gradient flow failed!"
    assert refl_grad_nonzero > 0, "ReFL gradient flow failed!"
    print(f"\n[Phase1] ALL CHECKS PASSED! Report saved to {out_dir / 'phase1_smoke_report.json'}", flush=True)


if __name__ == "__main__":
    main()
