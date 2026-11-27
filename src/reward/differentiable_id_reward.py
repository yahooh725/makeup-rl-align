"""Differentiable Identity, Facial Geometry, and Non-Makeup Background Preservation Reward.

Transparency note:
  In R15 source notes, "MICCA" has no publicly released general AIGC reward checkpoint
  (likely a typo for MICA 3D facial identity reconstruction or an internal model).
  This module provides a fully open-source, end-to-end differentiable composite preservation reward:
    1) Differentiable Face Identity Cosine Similarity (VGGFace2 InceptionResnetV1 via differentiable
       grid_sample alignment precomputed from source landmarks — zero non-differentiable crop breakage).
    2) Differentiable Facial Structure & Ocular/Mouth Protection (Sobel structural edge L1 on face
       + direct pixel preservation on eyeballs/inner-mouth so reference gaze/teeth never leak).
    3) Differentiable Non-Makeup Background Fidelity (masked L1 + masked AlexNet LPIPS).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import cv2
import lpips
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from facenet_pytorch import InceptionResnetV1, MTCNN
from PIL import Image

from src.backbone.face_parser import FaceParser


def _sobel_grad(img: torch.Tensor) -> torch.Tensor:
    """Compute Sobel gradient magnitude for (B, 3, H, W) tensor in [0, 1]."""
    gray = 0.299 * img[:, 0:1] + 0.587 * img[:, 1:2] + 0.114 * img[:, 2:3]
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=img.device, dtype=img.dtype).view(1, 1, 3, 3)
    ky = kx.transpose(2, 3)
    gx = F.conv2d(gray, kx, padding=1)
    gy = F.conv2d(gray, ky, padding=1)
    return torch.sqrt(gx * gx + gy * gy + 1e-6)


class DifferentiableIdentityGeomReward(nn.Module):
    """Differentiable ID + Geometry + Background preservation reward module residing on GPU 1."""

    def __init__(self, face_parser: FaceParser, device: str | torch.device = "cuda:1"):
        super().__init__()
        self.device = torch.device(device)
        self.face_parser = face_parser

        # Differentiable PyTorch face recognition backbone
        self.id_net = InceptionResnetV1(pretrained="vggface2").to(self.device).eval()
        for p in self.id_net.parameters():
            p.requires_grad_(False)

        # Face detector used ONLY offline on source image to precompute differentiable crop grid
        self.mtcnn = MTCNN(keep_all=False, device=self.device)

        # Differentiable LPIPS for background & structural naturalness
        self.lpips_fn = lpips.LPIPS(net="alex").to(self.device).eval()
        for p in self.lpips_fn.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def prepare_source_targets(self, src_pil: Image.Image, size: int = 512) -> Dict[str, torch.Tensor]:
        """Precompute source image tensor, face alignment sampling grid, ID embedding, Sobel edges, and masks."""
        src_im = src_pil.convert("RGB").resize((size, size), Image.BICUBIC)
        src_np = np.array(src_im, dtype=np.float32) / 255.0
        src_t = torch.from_numpy(src_np).permute(2, 0, 1).unsqueeze(0).to(self.device)  # (1, 3, H, W)

        # Detect face bbox on source image once -> build differentiable grid_sample grid for 160x160 crop
        boxes, _ = self.mtcnn.detect(src_im)
        if boxes is not None and len(boxes) > 0:
            x1, y1, x2, y2 = boxes[0]
            bw, bh = x2 - x1, y2 - y1
            # Slight margin matching MTCNN face alignment
            pad_x, pad_y = 0.12 * bw, 0.12 * bh
            x1 = max(0.0, float(x1 - pad_x))
            y1 = max(0.0, float(y1 - pad_y))
            x2 = min(float(size), float(x2 + pad_x))
            y2 = min(float(size), float(y2 + pad_y))
        else:
            # Fallback center crop if detector misses extreme angle
            x1, y1, x2, y2 = size * 0.15, size * 0.12, size * 0.85, size * 0.88

        # Build normalized [-1, 1] grid for F.grid_sample -> (1, 160, 160, 2)
        xs = torch.linspace(x1 / size * 2.0 - 1.0, x2 / size * 2.0 - 1.0, 160, device=self.device)
        ys = torch.linspace(y1 / size * 2.0 - 1.0, y2 / size * 2.0 - 1.0, 160, device=self.device)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        crop_grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)  # (1, 160, 160, 2)

        src_emb = self._differentiable_id_embed(src_t, crop_grid).detach()
        parsing = self.face_parser.parse(src_im)
        masks_np = FaceParser.extract_region_masks(parsing)

        bg_mask = torch.from_numpy(masks_np["background"]).float().unsqueeze(0).unsqueeze(0).to(self.device)
        face_mask = torch.from_numpy(masks_np["face_all"]).float().unsqueeze(0).unsqueeze(0).to(self.device)
        # Eyeballs (4, 5) + inner mouth (11): should stay faithful to source person
        eye_mouth = np.isin(parsing, [4, 5, 11]).astype(np.float32)
        eye_mouth_mask = torch.from_numpy(eye_mouth).float().unsqueeze(0).unsqueeze(0).to(self.device)

        src_grad = _sobel_grad(src_t).detach()
        return {
            "src_tensor": src_t,
            "crop_grid": crop_grid,
            "src_id_emb": src_emb,
            "bg_mask": bg_mask,
            "face_mask": face_mask,
            "eye_mouth_mask": eye_mouth_mask,
            "src_grad": src_grad,
            "masks_np": masks_np,
        }

    def _differentiable_id_embed(self, img_01: torch.Tensor, crop_grid: torch.Tensor) -> torch.Tensor:
        """Extract L2-normalized face identity embedding differentiably from [0, 1] RGB tensor."""
        bsz = img_01.shape[0]
        grid = crop_grid.expand(bsz, -1, -1, -1)
        crop = F.grid_sample(img_01, grid, mode="bilinear", padding_mode="border", align_corners=True)
        # InceptionResnetV1 expects (x - 0.5) / 0.5 == 2*x - 1 (fixed_image_standardization)
        crop_norm = (crop - 0.5) * 2.0
        emb = self.id_net(crop_norm)
        return F.normalize(emb, p=2, dim=-1)

    def forward(
        self,
        gen_img_01: torch.Tensor,
        src_targets: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """Compute differentiable identity similarity, geometry consistency, and background losses.

        Args:
            gen_img_01: (B, 3, H, W) float32 tensor in [0, 1] on self.device, with grad_fn enabled.
            src_targets: dict returned by prepare_source_targets().
        Returns:
            dict of scalar differentiable tensors:
              - r_id: cosine similarity in [-1, 1] (higher is better)
              - l_geom: structural Sobel + eyeball/mouth L1 penalty (lower is better)
              - l_bg: masked background L1 + 0.25 * masked LPIPS (lower is better)
        """
        src_t = src_targets["src_tensor"].expand_as(gen_img_01)
        bg_m = src_targets["bg_mask"].expand(gen_img_01.shape[0], -1, -1, -1)
        face_m = src_targets["face_mask"].expand(gen_img_01.shape[0], -1, -1, -1)
        em_m = src_targets["eye_mouth_mask"].expand(gen_img_01.shape[0], -1, -1, -1)

        # 1. Differentiable ID cosine similarity
        gen_emb = self._differentiable_id_embed(gen_img_01, src_targets["crop_grid"])
        r_id = (gen_emb * src_targets["src_id_emb"]).sum(dim=-1).mean()

        # 2. Structural geometry + eye/mouth preservation
        gen_grad = _sobel_grad(gen_img_01)
        src_grad = src_targets["src_grad"].expand_as(gen_grad)
        l_edge = (torch.abs(gen_grad - src_grad) * face_m).sum() / face_m.sum().clamp(min=1.0)
        l_em = (torch.abs(gen_img_01 - src_t) * em_m).sum() / (em_m.sum().clamp(min=1.0) * 3.0)
        l_geom = l_edge + 1.5 * l_em

        # 3. Non-makeup background L1 + LPIPS
        l_bg_l1 = (torch.abs(gen_img_01 - src_t) * bg_m).sum() / (bg_m.sum().clamp(min=1.0) * 3.0)
        gen_bg_norm = (gen_img_01 * 2.0 - 1.0) * bg_m
        src_bg_norm = (src_t * 2.0 - 1.0) * bg_m
        l_bg_lpips = self.lpips_fn(gen_bg_norm, src_bg_norm).mean()
        l_bg = l_bg_l1 + 0.25 * l_bg_lpips

        return {
            "r_id": r_id,
            "l_geom": l_geom,
            "l_bg": l_bg,
            "l_bg_l1": l_bg_l1,
            "l_bg_lpips": l_bg_lpips,
        }
