"""Stage A: Reference-Strength-Perturbed Flow-GRPO Trainer for FLUX-Makeup.

Perturbs reference condition injection strength alpha across G=4 group rollouts
combined with Flow-GRPO SDE exploration, computes group-relative advantages over
multi-objective rewards (ID + Heuristic Makeup - Bg L1 - Ref ID Leakage), and
updates residual post-LoRA via clipped GRPO surrogate + velocity KL anchor.
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from PIL import Image

from src.backbone.flux_makeup_engine import FluxMakeupEngine
from src.metrics.evaluator import MakeupEvaluator


@dataclass
class GRPOConfig:
    group_size: int = 4
    ref_strength_grid: tuple[float, ...] = (0.15, 0.55, 1.05, 2.00)
    alpha_jitter: float = 0.04
    ref_strength_mode: str = "attn_bias"
    num_steps: int = 12
    sde_noise_scale: float = 0.7
    guidance_scale: float = 2.5
    resolution: int = 512
    train_steps_per_rollout: int = 3
    clip_eps: float = 0.2
    kl_beta: float = 0.04
    lr: float = 8e-5
    weight_decay: float = 1e-2
    max_grad_norm: float = 1.0
    lora_rank: int = 16
    lora_alpha: float = 16.0
    # Stage A heuristic reward weights (explicitly configurable for Pareto weight sweep)
    w_id: float = 1.5
    w_makeup: float = 1.2
    w_bg_l1: float = 2.0
    w_ref_leak: float = 0.8
    w_sat_overshoot: float = 0.5
    total_updates: int = 60
    eval_every: int = 20
    seed: int = 42


def compute_stage_a_reward(metrics: Dict[str, float], cfg: GRPOConfig) -> float:
    """Scalar reward for Stage A GRPO (intentionally using heuristic/generic metrics prior to Makeup-RM)."""
    id_sim = metrics.get("id_arcface", float("nan"))
    mk_sim = metrics.get("makeup_fidelity_heuristic", float("nan"))
    bg_l1 = metrics.get("bg_l1", 0.0)
    ref_leak = metrics.get("id_ref_leakage", 0.0)
    sat_ov = metrics.get("sat_overshoot", 0.0)

    if math.isnan(id_sim) or math.isnan(mk_sim):
        return -1.0
    leak_pen = max(0.0, (0.0 if math.isnan(ref_leak) else ref_leak) - 0.35)
    return float(
        cfg.w_id * id_sim
        + cfg.w_makeup * mk_sim
        - cfg.w_bg_l1 * bg_l1
        - cfg.w_ref_leak * leak_pen
        - cfg.w_sat_overshoot * sat_ov
    )


class FlowGRPOTrainer:
    """Flow-GRPO trainer with reference condition strength perturbation."""

    def __init__(
        self,
        engine: FluxMakeupEngine,
        evaluator: MakeupEvaluator,
        cfg: GRPOConfig,
        output_dir: str | Path,
        makeup_rm=None,
    ):
        self.engine = engine
        self.evaluator = evaluator
        self.cfg = cfg
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.makeup_rm = makeup_rm

        self.params = self.engine.attach_post_lora(
            rank=cfg.lora_rank, alpha=cfg.lora_alpha, adapt_query=True
        )
        try:
            import bitsandbytes as bnb

            self.optimizer = bnb.optim.AdamW8bit(self.params, lr=cfg.lr, weight_decay=cfg.weight_decay)
        except Exception:
            self.optimizer = torch.optim.AdamW(self.params, lr=cfg.lr, weight_decay=cfg.weight_decay)

        self.history: List[dict] = []

    def train(
        self,
        train_pairs: List[dict],
        val_pairs: Optional[List[dict]] = None,
    ) -> Path:
        rng = random.Random(self.cfg.seed)
        np.random.seed(self.cfg.seed)
        torch.manual_seed(self.cfg.seed)

        print(
            f"[FlowGRPO] Starting training | updates={self.cfg.total_updates} | G={self.cfg.group_size} "
            f"| alpha_grid={self.cfg.ref_strength_grid} | w_id={self.cfg.w_id} | w_mk={self.cfg.w_makeup}",
            flush=True,
        )

        # Active SDE timesteps (skip final deterministic step where std=0)
        active_indices = list(range(1, self.cfg.num_steps - 1))

        for step in range(1, self.cfg.total_updates + 1):
            t0 = time.time()
            pair = train_pairs[(step - 1) % len(train_pairs)]
            src_pil = Image.open(pair["src_path"]).convert("RGB")
            ref_pil = Image.open(pair["ref_path"]).convert("RGB")
            cond = self.engine.encode_conditions(
                src_pil, ref_pil, height=self.cfg.resolution, width=self.cfg.resolution
            )

            # Shared initial latent noise across group members to reduce variance (DanceGRPO/Flow-GRPO)
            lh, lw = 2 * (self.cfg.resolution // 16), 2 * (self.cfg.resolution // 16)
            init_gen = torch.Generator(device=self.engine.dit_device).manual_seed(self.cfg.seed + step * 997)
            init_lat = self.engine._pack_latents(
                torch.randn((1, 16, lh, lw), generator=init_gen, device=self.engine.dit_device, dtype=self.engine.dtype)
            )

            # 1. Sample G rollouts in ONE batched NF4 DiT pass with geometrically perturbed reference strength alpha
            alphas_g = [
                max(0.05, self.cfg.ref_strength_grid[g % len(self.cfg.ref_strength_grid)] + rng.uniform(-self.cfg.alpha_jitter, self.cfg.alpha_jitter))
                for g in range(self.cfg.group_size)
            ]
            seeds_g = [self.cfg.seed + step * 31 + g for g in range(self.cfg.group_size)]
            rollouts = self.engine.sample_grpo_rollout_group(
                cond=cond,
                alphas=alphas_g,
                ref_strength_mode=self.cfg.ref_strength_mode,
                num_steps=self.cfg.num_steps,
                guidance_scale=self.cfg.guidance_scale,
                sde_noise_scale=self.cfg.sde_noise_scale,
                seeds=seeds_g,
                init_latents=init_lat,
            )
            rewards = []
            metrics_list = []
            for ro in rollouts:
                m = self.evaluator.evaluate_single(src_pil, ref_pil, ro["pil"], eval_size=self.cfg.resolution)
                r = compute_stage_a_reward(m, self.cfg)
                rewards.append(r)
                metrics_list.append(m)

            r_arr = np.array(rewards, dtype=np.float64)
            r_mean, r_std = float(r_arr.mean()), float(r_arr.std())
            if r_std < 1e-4:
                print(f"[FlowGRPO] step={step} skipped (near-zero reward std={r_std:.6f})", flush=True)
                continue
            advantages = ((r_arr - r_mean) / (r_std + 1e-5)).tolist()

            # 2. Clipped GRPO policy update over sampled SDE steps
            self.optimizer.zero_grad(set_to_none=True)
            chosen_steps = rng.sample(active_indices, k=min(self.cfg.train_steps_per_rollout, len(active_indices)))
            denom = float(self.cfg.group_size * len(chosen_steps))

            total_pg_loss = 0.0
            total_kl_loss = 0.0
            total_ratio = 0.0

            for g, (ro, adv) in enumerate(zip(rollouts, advantages)):
                sigmas = ro["sigmas"]
                for t_idx in chosen_steps:
                    lp_new, kl_vel = self.engine.eval_grpo_step_logprob(
                        cond=cond,
                        x_t=ro["traj_x"][t_idx],
                        x_next=ro["traj_x"][t_idx + 1],
                        sigma_t=sigmas[t_idx],
                        sigma_next=sigmas[t_idx + 1],
                        ref_strength=ro["ref_strength"],
                        ref_strength_mode=self.cfg.ref_strength_mode,
                        guidance_scale=self.cfg.guidance_scale,
                        sde_noise_scale=self.cfg.sde_noise_scale,
                    )
                    lp_old = torch.tensor(ro["old_logprobs"][t_idx], device=lp_new.device, dtype=lp_new.dtype)
                    # Guard exponent against rare extreme jumps
                    log_ratio = (lp_new - lp_old).clamp(-2.0, 2.0)
                    ratio = torch.exp(log_ratio)
                    adv_t = torch.tensor(adv, device=lp_new.device, dtype=lp_new.dtype)

                    surr1 = ratio * adv_t
                    surr2 = torch.clamp(ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * adv_t
                    pg_loss = -torch.min(surr1, surr2)
                    loss = (pg_loss + self.cfg.kl_beta * kl_vel) / denom
                    loss.backward()

                    total_pg_loss += float(pg_loss.item()) / denom
                    total_kl_loss += float(kl_vel.item()) / denom
                    total_ratio += float(ratio.item()) / denom

            grad_norm = float(torch.nn.utils.clip_grad_norm_(self.params, self.cfg.max_grad_norm).item())
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)

            # Clear rollout tensors promptly
            del rollouts
            torch.cuda.empty_cache()

            dt = time.time() - t0
            mean_id = float(np.nanmean([m["id_arcface"] for m in metrics_list]))
            mean_mk = float(np.nanmean([m["makeup_fidelity_heuristic"] for m in metrics_list]))
            mean_bg = float(np.nanmean([m["bg_l1"] for m in metrics_list]))

            rec = {
                "step": step,
                "pair_id": pair.get("pair_id", str(step)),
                "reward_mean": round(r_mean, 4),
                "reward_std": round(r_std, 4),
                "group_rewards": [round(x, 4) for x in rewards],
                "pg_loss": round(total_pg_loss, 5),
                "kl_vel": round(total_kl_loss, 5),
                "mean_ratio": round(total_ratio, 4),
                "grad_norm": round(grad_norm, 4),
                "mean_id": round(mean_id, 4),
                "mean_mk": round(mean_mk, 4),
                "mean_bg_l1": round(mean_bg, 4),
                "step_sec": round(dt, 2),
            }
            self.history.append(rec)
            print(
                f"[FlowGRPO] step={step:03d}/{self.cfg.total_updates} | R={r_mean:.3f}±{r_std:.3f} "
                f"| ID={mean_id:.3f} | MK={mean_mk:.3f} | BgL1={mean_bg:.4f} "
                f"| KL={total_kl_loss:.4f} | gnorm={grad_norm:.2f} | {dt:.1f}s",
                flush=True,
            )

            if step % self.cfg.eval_every == 0 or step == self.cfg.total_updates:
                ckpt_path = self.output_dir / f"grpo_step_{step:03d}.pt"
                self.engine.save_post_lora(ckpt_path, metadata={"step": step, "cfg": self.cfg.__dict__})
                if val_pairs:
                    val_summary = self._evaluate_val(val_pairs[:10], step)
                    rec["val_summary"] = val_summary
                (self.output_dir / "grpo_train_log.json").write_text(
                    json.dumps(self.history, indent=2), encoding="utf-8"
                )

        final_ckpt = self.output_dir / "grpo_final.pt"
        self.engine.save_post_lora(final_ckpt, metadata={"step": self.cfg.total_updates, "cfg": self.cfg.__dict__})
        return final_ckpt

    @torch.no_grad()
    def _evaluate_val(self, val_pairs: List[dict], step: int) -> dict:
        rows = []
        for idx, pair in enumerate(val_pairs):
            src_pil = Image.open(pair["src_path"]).convert("RGB")
            ref_pil = Image.open(pair["ref_path"]).convert("RGB")
            gen = self.engine.infer(
                src_pil,
                ref_pil,
                ref_strength=1.0,
                ref_strength_mode=self.cfg.ref_strength_mode,
                height=self.cfg.resolution,
                width=self.cfg.resolution,
                num_inference_steps=16,
                guidance_scale=self.cfg.guidance_scale,
                seed=42 + idx,
            )
            rows.append(self.evaluator.evaluate_single(src_pil, ref_pil, gen, eval_size=self.cfg.resolution))

        summary = {
            k: round(float(np.nanmean([r[k] for r in rows])), 4)
            for k in ("id_arcface", "id_ref_leakage", "geom_lmk_nme", "bg_l1", "makeup_fidelity_heuristic", "sat_overshoot")
        }
        print(f"  [FlowGRPO VAL @ step={step}] {summary}", flush=True)
        return summary
