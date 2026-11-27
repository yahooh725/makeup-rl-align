"""Stage B3: Differentiable Multi-Reward ReFL (Reward Feedback Learning) Trainer for FLUX-Makeup.

Backpropagates joint gradients from:
  1. Learned Differentiable Makeup Reward Model (Stage B1+B2: Same-Makeup-Diff-ID Contrastive + Pairwise Ranking)
  2. Differentiable Identity + Facial Geometry + Non-Makeup Background Preservation Reward
     (open-source transparent alternative for R15's unspecified MICCA module)
  3. Reference-Policy Velocity Anchor Regularization (prevents drift & reward hacking)
through Rectified Flow single-step x0_hat prediction and checkpointed VAE decode into GPU 0 post-LoRA.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from PIL import Image

from src.backbone.face_parser import FaceParser
from src.backbone.flux_makeup_engine import FluxMakeupEngine
from src.metrics.evaluator import MakeupEvaluator
from src.reward.differentiable_id_reward import DifferentiableIdentityGeomReward
from src.reward.makeup_rm import MakeupRewardModel


@dataclass
class ReFLConfig:
    num_steps: int = 12
    min_step_idx: int = 6  # Late-stage steps where x0_hat is crisp (sigma ~ 0.15..0.45)
    max_step_idx: int = 10
    guidance_scale: float = 2.5
    resolution: int = 512
    ref_strength: float = 1.0
    ref_strength_mode: str = "attn_bias"
    # Multi-reward weights
    w_makeup_rm: float = 1.0
    w_id: float = 2.0
    w_geom: float = 0.5
    w_bg: float = 1.2
    w_anchor: float = 0.25
    rm_soft_cap: float = 4.0  # Soft tanh bounding to guard against reward hacking
    # Optimization
    lr: float = 3e-5
    weight_decay: float = 1e-2
    grad_accum: int = 4
    max_grad_norm: float = 1.0
    lora_rank: int = 16
    lora_alpha: float = 16.0
    total_updates: int = 80
    eval_every: int = 20
    seed: int = 42


class ReFLTrainer:
    """Two-GPU Differentiable ReFL trainer (GPU 0: DiT + post-LoRA; GPU 1: Checkpointed VAE + ID/Geom + Makeup-RM)."""

    def __init__(
        self,
        engine: FluxMakeupEngine,
        id_reward: DifferentiableIdentityGeomReward,
        makeup_rm: MakeupRewardModel,
        evaluator: MakeupEvaluator,
        cfg: ReFLConfig,
        output_dir: str | Path,
    ):
        self.engine = engine
        self.id_reward = id_reward.eval()
        self.makeup_rm = makeup_rm.eval()
        self.evaluator = evaluator
        self.cfg = cfg
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Ensure reward models are strictly frozen (gradients flow through inputs, not RM weights)
        for p in self.id_reward.parameters():
            p.requires_grad_(False)
        for p in self.makeup_rm.parameters():
            p.requires_grad_(False)

        self.params = self.engine.attach_post_lora(
            rank=cfg.lora_rank, alpha=cfg.lora_alpha, adapt_query=True
        )
        try:
            import bitsandbytes as bnb

            self.optimizer = bnb.optim.AdamW8bit(self.params, lr=cfg.lr, weight_decay=cfg.weight_decay)
        except Exception:
            self.optimizer = torch.optim.AdamW(self.params, lr=cfg.lr, weight_decay=cfg.weight_decay)

        self.history: List[dict] = []

    @torch.no_grad()
    def _prepare_ref_rm_targets(self, ref_pil: Image.Image) -> tuple:
        ref_im = ref_pil.convert("RGB").resize((self.cfg.resolution, self.cfg.resolution), Image.BICUBIC)
        ref_t = (
            torch.from_numpy(np.array(ref_im, dtype=np.float32) / 255.0)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(self.engine.aux_device)
        )
        ref_parsing = self.engine.face_parser.parse(ref_im)
        ref_masks_np = FaceParser.extract_region_masks(ref_parsing)
        ref_masks_t = {
            k: v.to(self.engine.aux_device)
            for k, v in FaceParser.masks_to_tensor(ref_masks_np).items()
        }
        return self.makeup_rm.encode_reference(ref_t, ref_masks_t)

    def train(
        self,
        train_pairs: List[dict],
        val_pairs: Optional[List[dict]] = None,
    ) -> Path:
        rng = random.Random(self.cfg.seed)
        np.random.seed(self.cfg.seed)
        torch.manual_seed(self.cfg.seed)

        print(
            f"[ReFL] Starting training | updates={self.cfg.total_updates} | grad_accum={self.cfg.grad_accum} "
            f"| step_idx in [{self.cfg.min_step_idx}, {self.cfg.max_step_idx}] "
            f"| w_mk={self.cfg.w_makeup_rm} | w_id={self.cfg.w_id} | w_bg={self.cfg.w_bg}",
            flush=True,
        )

        best_val_score = -1e9
        best_ckpt = self.output_dir / "refl_best.pt"
        pair_cursor = 0

        for update in range(1, self.cfg.total_updates + 1):
            t0 = time.time()
            self.optimizer.zero_grad(set_to_none=True)

            acc_logs = {
                "loss": 0.0,
                "r_makeup": 0.0,
                "r_id": 0.0,
                "l_geom": 0.0,
                "l_bg": 0.0,
                "l_anchor": 0.0,
                "sigma_t": 0.0,
            }

            for micro in range(self.cfg.grad_accum):
                pair = train_pairs[pair_cursor % len(train_pairs)]
                pair_cursor += 1

                src_pil = Image.open(pair["src_path"]).convert("RGB")
                ref_pil = Image.open(pair["ref_path"]).convert("RGB")

                cond = self.engine.encode_conditions(
                    src_pil, ref_pil, height=self.cfg.resolution, width=self.cfg.resolution
                )
                src_targets = self.id_reward.prepare_source_targets(src_pil, size=self.cfg.resolution)
                src_region_masks = {
                    k: v.to(self.engine.aux_device)
                    for k, v in FaceParser.masks_to_tensor(src_targets["masks_np"]).items()
                }
                ref_feats = self._prepare_ref_rm_targets(ref_pil)

                step_idx = rng.randint(self.cfg.min_step_idx, self.cfg.max_step_idx)
                pred_img, anchor_loss, sigma_t = self.engine.refl_forward_x0_image(
                    cond=cond,
                    step_idx=step_idx,
                    num_steps=self.cfg.num_steps,
                    ref_strength=self.cfg.ref_strength,
                    ref_strength_mode=self.cfg.ref_strength_mode,
                    guidance_scale=self.cfg.guidance_scale,
                    seed=self.cfg.seed + update * 97 + micro,
                )

                # Differentiable Identity + Geometry + Background Reward on GPU 1
                id_out = self.id_reward(pred_img, src_targets)
                # Differentiable Makeup Reward Model on GPU 1 (using source facial region layout)
                r_mk_raw = self.makeup_rm.score_with_cached_ref(pred_img, src_region_masks, ref_feats).mean()
                r_mk_bounded = self.cfg.rm_soft_cap * torch.tanh(r_mk_raw / self.cfg.rm_soft_cap)

                anchor_aux = anchor_loss.to(pred_img.device)
                loss = (
                    -self.cfg.w_makeup_rm * r_mk_bounded
                    - self.cfg.w_id * id_out["r_id"]
                    + self.cfg.w_geom * id_out["l_geom"]
                    + self.cfg.w_bg * id_out["l_bg"]
                    + self.cfg.w_anchor * anchor_aux
                ) / float(self.cfg.grad_accum)
                loss.backward()

                acc_logs["loss"] += float(loss.item())
                acc_logs["r_makeup"] += float(r_mk_raw.item()) / self.cfg.grad_accum
                acc_logs["r_id"] += float(id_out["r_id"].item()) / self.cfg.grad_accum
                acc_logs["l_geom"] += float(id_out["l_geom"].item()) / self.cfg.grad_accum
                acc_logs["l_bg"] += float(id_out["l_bg"].item()) / self.cfg.grad_accum
                acc_logs["l_anchor"] += float(anchor_aux.item()) / self.cfg.grad_accum
                acc_logs["sigma_t"] += float(sigma_t) / self.cfg.grad_accum

            grad_norm = float(torch.nn.utils.clip_grad_norm_(self.params, self.cfg.max_grad_norm).item())
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()

            dt = time.time() - t0
            rec = {
                "update": update,
                **{k: round(v, 4) for k, v in acc_logs.items()},
                "grad_norm": round(grad_norm, 4),
                "update_sec": round(dt, 2),
            }
            self.history.append(rec)
            print(
                f"[ReFL] upd={update:03d}/{self.cfg.total_updates} | loss={acc_logs['loss']:.3f} "
                f"| R_mk={acc_logs['r_makeup']:.3f} | R_id={acc_logs['r_id']:.3f} "
                f"| L_bg={acc_logs['l_bg']:.4f} | L_anc={acc_logs['l_anchor']:.4f} "
                f"| gnorm={grad_norm:.2f} | {dt:.1f}s",
                flush=True,
            )

            if update % self.cfg.eval_every == 0 or update == self.cfg.total_updates:
                ckpt_path = self.output_dir / f"refl_step_{update:03d}.pt"
                self.engine.save_post_lora(ckpt_path, metadata={"update": update, "cfg": self.cfg.__dict__})
                if val_pairs:
                    val_summary = self._evaluate_val(val_pairs[:10], update)
                    rec["val_summary"] = val_summary
                    # Balanced Pareto selection score on independent evaluator
                    val_score = (
                        1.5 * val_summary["id_arcface"]
                        + 1.5 * val_summary["makeup_fidelity_heuristic"]
                        + 0.3 * val_summary["makeup_rm_score"]
                        - 2.0 * val_summary["bg_l1"]
                        - 0.8 * val_summary["sat_overshoot"]
                    )
                    if val_score > best_val_score:
                        best_val_score = val_score
                        self.engine.save_post_lora(
                            best_ckpt,
                            metadata={"update": update, "val_summary": val_summary, "cfg": self.cfg.__dict__},
                        )
                (self.output_dir / "refl_train_log.json").write_text(
                    json.dumps(self.history, indent=2), encoding="utf-8"
                )

        final_ckpt = self.output_dir / "refl_final.pt"
        self.engine.save_post_lora(final_ckpt, metadata={"update": self.cfg.total_updates, "cfg": self.cfg.__dict__})
        return best_ckpt if best_ckpt.exists() else final_ckpt

    @torch.no_grad()
    def _evaluate_val(self, val_pairs: List[dict], update: int) -> dict:
        rows = []
        rm_scores = []
        for idx, pair in enumerate(val_pairs):
            src_pil = Image.open(pair["src_path"]).convert("RGB")
            ref_pil = Image.open(pair["ref_path"]).convert("RGB")
            gen = self.engine.infer(
                src_pil,
                ref_pil,
                ref_strength=self.cfg.ref_strength,
                ref_strength_mode=self.cfg.ref_strength_mode,
                height=self.cfg.resolution,
                width=self.cfg.resolution,
                num_inference_steps=16,
                guidance_scale=self.cfg.guidance_scale,
                seed=42 + idx,
            )
            rows.append(self.evaluator.evaluate_single(src_pil, ref_pil, gen, eval_size=self.cfg.resolution))

            # Also score with Makeup-RM
            gen_im = gen.convert("RGB").resize((self.cfg.resolution, self.cfg.resolution), Image.BICUBIC)
            gen_t = (
                torch.from_numpy(np.array(gen_im, dtype=np.float32) / 255.0)
                .permute(2, 0, 1)
                .unsqueeze(0)
                .to(self.engine.aux_device)
            )
            gen_masks = {
                k: v.to(self.engine.aux_device)
                for k, v in FaceParser.masks_to_tensor(
                    FaceParser.extract_region_masks(self.engine.face_parser.parse(gen_im))
                ).items()
            }
            ref_feats = self._prepare_ref_rm_targets(ref_pil)
            rm_val = float(self.makeup_rm.score_with_cached_ref(gen_t, gen_masks, ref_feats).item())
            rm_scores.append(rm_val)

        summary = {
            k: round(float(np.nanmean([r[k] for r in rows])), 4)
            for k in ("id_arcface", "id_ref_leakage", "geom_lmk_nme", "bg_l1", "makeup_fidelity_heuristic", "sat_overshoot")
        }
        summary["makeup_rm_score"] = round(float(np.mean(rm_scores)), 4)
        print(f"  [ReFL VAL @ upd={update}] {summary}", flush=True)
        return summary
