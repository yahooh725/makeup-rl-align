"""Differentiable Makeup Reward Model (Stage B1 + B2):
1. Stage B1 (Same-Makeup Different-ID Contrastive Encoder):
   - Vision backbone (CLIP/SigLIP ViT with lightweight LoRA on top layers) extracting dense patch tokens.
   - Differentiable BiSeNet region-masked pooling over 5 regions (face_all, lips, eye_ring, cheeks, brows)
     fused with differentiable RGB->Lab per-region color moments (mean & std).
   - Trained with Hard-Negative-Weighted InfoNCE:
       Positives: Same makeup style across DIFFERENT person IDs
       Hard Negatives: Same person ID wearing bare face or DIFFERENT makeup style
       -> Explicitly suppresses identity features and isolates pure makeup style!

2. Stage B2 (Pairwise Ranking Reward Head):
   - Computes cross-image alignment features between f_makeup(I_gen) and f_makeup(I_ref) + regional Lab
     alignment + residual cosine anchor, predicting scalar preference score r_phi(I_gen, I_ref).
   - Trained with Bradley-Terry pairwise ranking loss on 4-output preference groups.
   - End-to-end differentiable w.r.t. gen_img_01 (B, 3, H, W) in [0, 1] for ReFL backpropagation!
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, CLIPVisionModel

MAKEUP_REGIONS = ("face_all", "lips", "eye_ring", "cheeks", "brows")


def differentiable_rgb_to_lab(rgb: torch.Tensor) -> torch.Tensor:
    """Differentiable sRGB [0, 1] -> normalized CIE-Lab approximation (B, 3, H, W) in approx [-1, 1]."""
    rgb = rgb.clamp(1e-5, 1.0)
    # Approximate sRGB -> linear RGB
    lin = torch.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055).clamp(min=1e-5) ** 2.4)
    r, g, b = lin[:, 0:1], lin[:, 1:2], lin[:, 2:3]
    # D65 XYZ normalized by white point (0.95047, 1.0, 1.08883)
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883

    eps = 0.008856
    kappa = 903.3
    fx = torch.where(x > eps, x.clamp(min=1e-6) ** (1.0 / 3.0), (kappa * x + 16.0) / 116.0)
    fy = torch.where(y > eps, y.clamp(min=1e-6) ** (1.0 / 3.0), (kappa * y + 16.0) / 116.0)
    fz = torch.where(z > eps, z.clamp(min=1e-6) ** (1.0 / 3.0), (kappa * z + 16.0) / 116.0)

    L = (116.0 * fy - 16.0) / 100.0  # [0, 1]
    a = (500.0 * (fx - fy)) / 128.0  # approx [-1, 1]
    b_ch = (200.0 * (fy - fz)) / 128.0  # approx [-1, 1]
    return torch.cat([L, a, b_ch], dim=1)


def region_color_moments(img_01: torch.Tensor, masks: Dict[str, torch.Tensor]) -> torch.Tensor:
    """Differentiable per-region CIE-Lab mean & std vector of shape (B, 5 * 6 = 30)."""
    lab = differentiable_rgb_to_lab(img_01)
    bsz, _, h, w = lab.shape
    feats = []
    for reg in MAKEUP_REGIONS:
        m = masks[reg].to(device=img_01.device, dtype=img_01.dtype)
        if m.shape[0] == 1 and bsz > 1:
            m = m.expand(bsz, -1, -1, -1)
        if m.shape[-2:] != (h, w):
            m = F.interpolate(m, size=(h, w), mode="bilinear", align_corners=False)
        denom = m.sum(dim=(2, 3), keepdim=True).clamp(min=1e-4)
        mu = (lab * m).sum(dim=(2, 3), keepdim=True) / denom
        var = (((lab - mu) ** 2) * m).sum(dim=(2, 3), keepdim=True) / denom
        std = torch.sqrt(var + 1e-5)
        feats.append(mu.squeeze(-1).squeeze(-1))
        feats.append(std.squeeze(-1).squeeze(-1))
    return torch.cat(feats, dim=-1)  # (B, 30)


class LoRALinear(nn.Module):
    """Lightweight differentiable LoRA wrapper for ViT attention projections."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.scale = alpha / float(rank)
        self.down = nn.Linear(base.in_features, rank, bias=False)
        self.up = nn.Linear(rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scale * self.up(self.down(x))


class MakeupContrastiveEncoder(nn.Module):
    """ID-decoupled region-aware makeup encoder built on CLIP/SigLIP ViT + Lab color moments."""

    def __init__(
        self,
        backbone_name: str = "openai/clip-vit-base-patch32",
        embed_dim: int = 256,
        lora_rank: int = 8,
        lora_last_n_layers: int = 4,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        if "siglip" in backbone_name.lower():
            try:
                full = AutoModel.from_pretrained(backbone_name, local_files_only=True)
            except Exception:
                full = AutoModel.from_pretrained(backbone_name)
            self.vision = full.vision_model
            self.img_size = int(self.vision.config.image_size)
            self.has_cls = False
            self.register_buffer("mean", torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1))
        else:
            try:
                self.vision = CLIPVisionModel.from_pretrained(backbone_name, local_files_only=True)
            except Exception:
                self.vision = CLIPVisionModel.from_pretrained(backbone_name)
            self.img_size = int(self.vision.config.image_size)
            self.has_cls = True
            self.register_buffer("mean", torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1))

        # Freeze entire ViT backbone first
        for p in self.vision.parameters():
            p.requires_grad_(False)

        # Attach trainable LoRA to top N encoder layers (q_proj, v_proj, out_proj)
        layers = self.vision.vision_model.encoder.layers if hasattr(self.vision, "vision_model") else self.vision.encoder.layers
        for layer in layers[-lora_last_n_layers:]:
            attn = layer.self_attn
            for attr in ("q_proj", "v_proj", "out_proj"):
                if hasattr(attn, attr) and isinstance(getattr(attn, attr), nn.Linear):
                    setattr(attn, attr, LoRALinear(getattr(attn, attr), rank=lora_rank, alpha=lora_rank * 2.0))

        hidden_dim = int(self.vision.config.hidden_size)
        self.hidden_dim = hidden_dim
        self.region_proj = nn.Sequential(
            nn.Linear(hidden_dim * len(MAKEUP_REGIONS) + 30, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(512, embed_dim),
        )
        self.per_region_head = nn.ModuleDict(
            {reg: nn.Linear(hidden_dim + 6, 64) for reg in MAKEUP_REGIONS}
        )

    def forward(
        self, img_01: torch.Tensor, masks: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], torch.Tensor]:
        """Return (global_makeup_emb [B, D] L2-normed, per_region_embs dict, raw_lab_moments [B, 30])."""
        bsz = img_01.shape[0]
        # Differentiable resize & normalize for ViT
        x = F.interpolate(img_01, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
        x = (x - self.mean) / self.std

        out = self.vision(pixel_values=x)
        tokens = out.last_hidden_state  # (B, 1+N, C) for CLIP or (B, N, C) for SigLIP
        patch_tokens = tokens[:, 1:, :] if self.has_cls else tokens
        grid = int(round(math.sqrt(patch_tokens.shape[1])))
        fmap = patch_tokens.transpose(1, 2).reshape(bsz, self.hidden_dim, grid, grid)  # (B, C, g, g)

        lab_moments = region_color_moments(img_01, masks)  # (B, 30)

        pooled_list = []
        reg_embs: Dict[str, torch.Tensor] = {}
        for idx, reg in enumerate(MAKEUP_REGIONS):
            m = masks[reg].to(device=img_01.device, dtype=fmap.dtype)
            if m.shape[0] == 1 and bsz > 1:
                m = m.expand(bsz, -1, -1, -1)
            m_low = F.interpolate(m, size=(grid, grid), mode="area")
            denom = m_low.sum(dim=(2, 3), keepdim=True).clamp(min=1e-4)
            p_vec = (fmap * m_low).sum(dim=(2, 3), keepdim=True) / denom
            p_vec = p_vec.squeeze(-1).squeeze(-1)  # (B, C)
            pooled_list.append(p_vec)

            reg_lab = lab_moments[:, idx * 6 : (idx + 1) * 6]
            reg_embs[reg] = F.normalize(self.per_region_head[reg](torch.cat([p_vec, reg_lab], dim=-1)), p=2, dim=-1)

        fused = torch.cat(pooled_list + [lab_moments], dim=-1)
        global_emb = F.normalize(self.region_proj(fused), p=2, dim=-1)
        return global_emb, reg_embs, lab_moments


class MakeupRewardModel(nn.Module):
    """Pairwise-ranking Makeup Reward Model built on top of MakeupContrastiveEncoder."""

    def __init__(self, encoder: MakeupContrastiveEncoder, compact_head: bool = True):
        super().__init__()
        self.encoder = encoder
        self.compact_head = compact_head
        if compact_head:
            # Compact low-variance invariant pair features (prevents overfitting on ~100-500 preference pairs):
            #   global cosine (1) + 5 per-region cosines (5) + 5 per-region Lab L1/L2 diffs (10)
            #   + 5 per-region chroma overshoot (chroma_gen - chroma_ref)+ (5) = 21 dims
            in_dim = 1 + len(MAKEUP_REGIONS) + len(MAKEUP_REGIONS) * 2 + len(MAKEUP_REGIONS)
            self.scorer = nn.Sequential(
                nn.Linear(in_dim, 32),
                nn.LayerNorm(32),
                nn.GELU(),
                nn.Dropout(0.25),
                nn.Linear(32, 16),
                nn.GELU(),
                nn.Linear(16, 1),
            )
        else:
            # Legacy 528-d MLP head (kept for ablation comparison against compact_head)
            in_dim = 1 + len(MAKEUP_REGIONS) + len(MAKEUP_REGIONS) * 2 + 256 * 2
            self.scorer = nn.Sequential(
                nn.Linear(in_dim, 256),
                nn.LayerNorm(256),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(256, 64),
                nn.GELU(),
                nn.Linear(64, 1),
            )
        # Residual learnable weight on direct contrastive cosine similarity
        self.cosine_weight = nn.Parameter(torch.tensor(2.0))

    def encode_reference(
        self, ref_img_01: torch.Tensor, ref_masks: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], torch.Tensor]:
        return self.encoder(ref_img_01, ref_masks)

    def score_with_cached_ref(
        self,
        gen_img_01: torch.Tensor,
        gen_masks: Dict[str, torch.Tensor],
        ref_feats: Tuple[torch.Tensor, Dict[str, torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        """Differentiable scalar makeup preference reward r_phi(I_gen, I_ref) of shape (B,)."""
        z_g, reg_g, lab_g = self.encoder(gen_img_01, gen_masks)
        z_r, reg_r, lab_r = ref_feats
        bsz = z_g.shape[0]
        if z_r.shape[0] == 1 and bsz > 1:
            z_r = z_r.expand(bsz, -1)
            lab_r = lab_r.expand(bsz, -1)
            reg_r = {k: v.expand(bsz, -1) for k, v in reg_r.items()}

        g_cos = (z_g * z_r).sum(dim=-1, keepdim=True)  # (B, 1)
        r_cos = torch.cat([(reg_g[reg] * reg_r[reg]).sum(dim=-1, keepdim=True) for reg in MAKEUP_REGIONS], dim=-1)

        lab_diffs = []
        chroma_overshoots = []
        for idx in range(len(MAKEUP_REGIONS)):
            dg = lab_g[:, idx * 6 : (idx + 1) * 6]
            dr = lab_r[:, idx * 6 : (idx + 1) * 6]
            diff = dg - dr
            lab_diffs.append(diff.abs().mean(dim=-1, keepdim=True))
            lab_diffs.append(torch.sqrt((diff ** 2).mean(dim=-1, keepdim=True) + 1e-6))
            # Differentiable CIE-Lab chroma magnitude: sqrt(a^2 + b^2) overshoot penalizes neon over-transfer
            cg = torch.sqrt(dg[:, 1:2] ** 2 + dg[:, 2:3] ** 2 + 1e-6)
            cr = torch.sqrt(dr[:, 1:2] ** 2 + dr[:, 2:3] ** 2 + 1e-6)
            chroma_overshoots.append(F.relu(cg - cr))
        lab_diff_feat = torch.cat(lab_diffs, dim=-1)  # (B, 10)

        if self.compact_head:
            chroma_ov_feat = torch.cat(chroma_overshoots, dim=-1)  # (B, 5)
            pair_feat = torch.cat([g_cos, r_cos, lab_diff_feat, chroma_ov_feat], dim=-1)  # (B, 21)
        else:
            pair_feat = torch.cat([g_cos, r_cos, lab_diff_feat, (z_g - z_r).abs(), z_g * z_r], dim=-1)
        delta = self.scorer(pair_feat).squeeze(-1)
        return self.cosine_weight * g_cos.squeeze(-1) + delta

    def forward(
        self,
        gen_img_01: torch.Tensor,
        gen_masks: Dict[str, torch.Tensor],
        ref_img_01: torch.Tensor,
        ref_masks: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        ref_feats = self.encode_reference(ref_img_01, ref_masks)
        return self.score_with_cached_ref(gen_img_01, gen_masks, ref_feats)


def hard_negative_infonce_loss(
    z_anchor: torch.Tensor,
    z_pos: torch.Tensor,
    z_hard_neg: torch.Tensor,
    temperature: float = 0.07,
    hard_neg_weight: float = 2.0,
) -> torch.Tensor:
    """InfoNCE with explicit Same-ID Different-Makeup hard negatives (weighted higher to strip ID)."""
    bsz = z_anchor.shape[0]
    # Positives + in-batch negatives: (B, B) where diagonal is positive
    logits_inbatch = torch.matmul(z_anchor, z_pos.T) / temperature
    # Hard negatives: (B, B) where each row includes same-ID bare/other-makeup
    logits_hard = torch.matmul(z_anchor, z_hard_neg.T) / temperature
    # Apply log(hard_neg_weight) bias to diagonal hard negatives (same-ID pairs!)
    diag_bias = torch.eye(bsz, device=z_anchor.device, dtype=z_anchor.dtype) * math.log(max(hard_neg_weight, 1.0))
    logits_hard = logits_hard + diag_bias

    logits = torch.cat([logits_inbatch, logits_hard], dim=1)  # (B, 2B)
    labels = torch.arange(bsz, device=z_anchor.device)
    return F.cross_entropy(logits, labels)


def bradley_terry_ranking_loss(
    score_win: torch.Tensor,
    score_lose: torch.Tensor,
    reg_weight: float = 1e-3,
    margin: float = 0.0,
) -> torch.Tensor:
    """Bradley-Terry pairwise preference loss with mild L2 score regularization."""
    bt = -F.logsigmoid((score_win - score_lose) - margin).mean()
    reg = reg_weight * (score_win.pow(2).mean() + score_lose.pow(2).mean())
    return bt + reg
