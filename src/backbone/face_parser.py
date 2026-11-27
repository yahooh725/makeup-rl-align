"""BiSeNet 19-class face parser wrapper providing FLUX-Makeup input masking and regional makeup masks."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

VENDOR_DIR = Path(__file__).resolve().parents[2] / "vendor" / "FLUX-Makeup"
if str(VENDOR_DIR) not in sys.path:
    sys.path.insert(0, str(VENDOR_DIR))

import resnet as _vendor_resnet  # noqa: E402
from mask_model import BiSeNet  # noqa: E402

# 79999_iter.pth contains the complete trained BiSeNet+ResNet18 weights; skip redundant online resnet18 download.
_vendor_resnet.Resnet18.init_weight = lambda self: None

# Upstream FLUX-Makeup reference face mask classes (excludes eyeballs 4,5 to reduce ID/gaze leakage)
FLUX_MAKEUP_FACE_IDS = (1, 2, 3, 6, 7, 8, 10, 11, 12, 13)

# CelebAMask-HQ 19-class label map
CLASS_NAMES = {
    0: "background",
    1: "skin",
    2: "l_brow",
    3: "r_brow",
    4: "l_eye",
    5: "r_eye",
    6: "eye_g",
    7: "l_ear",
    8: "r_ear",
    9: "ear_r",
    10: "nose",
    11: "mouth",
    12: "u_lip",
    13: "l_lip",
    14: "neck",
    15: "neck_l",
    16: "cloth",
    17: "hair",
    18: "hat",
}


class FaceParser:
    """Wrapper around pretrained CelebAMask-HQ BiSeNet (79999_iter.pth)."""

    def __init__(self, weights_path: str | Path, device: str | torch.device = "cuda:1"):
        self.device = torch.device(device)
        self.net = BiSeNet(n_classes=19).to(self.device)
        state = torch.load(str(weights_path), map_location=self.device, weights_only=True)
        self.net.load_state_dict(state)
        self.net.eval()
        for p in self.net.parameters():
            p.requires_grad_(False)

        self._tfm = transforms.Compose(
            [
                transforms.Resize((512, 512)),
                transforms.ToTensor(),
                transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
            ]
        )

    @torch.no_grad()
    def parse(self, pil_img: Image.Image) -> np.ndarray:
        """Return uint8 class map of shape (H, W) matching pil_img size."""
        w, h = pil_img.size
        x = self._tfm(pil_img.convert("RGB")).unsqueeze(0).to(self.device)
        out = self.net(x)
        if isinstance(out, (list, tuple)):
            out = out[0]
        pred = out.argmax(1).squeeze(0).cpu().numpy().astype(np.uint8)
        if (w, h) != (512, 512):
            pred = np.array(Image.fromarray(pred).resize((w, h), Image.NEAREST), dtype=np.uint8)
        return pred

    def mask_ref_for_flux_makeup(self, pil_img: Image.Image) -> Tuple[np.ndarray, Image.Image]:
        """Apply exact upstream FLUX-Makeup face masking to reference image."""
        parsing = self.parse(pil_img)
        face_mask = np.isin(parsing, FLUX_MAKEUP_FACE_IDS).astype(np.uint8)
        img_np = np.array(pil_img.convert("RGB"), dtype=np.uint8)
        masked = (img_np * face_mask[..., None]).astype(np.uint8)
        return parsing, Image.fromarray(masked)

    @staticmethod
    def extract_region_masks(parsing: np.ndarray) -> Dict[str, np.ndarray]:
        """Derive float32 [0, 1] masks for makeup & preservation regions from a 19-class parsing map."""
        h, w = parsing.shape
        skin = (parsing == 1).astype(np.uint8)
        brows = np.isin(parsing, [2, 3]).astype(np.uint8)
        eyes = np.isin(parsing, [4, 5]).astype(np.uint8)
        nose = (parsing == 10).astype(np.uint8)
        lips = np.isin(parsing, [12, 13]).astype(np.uint8)
        face_all = np.isin(parsing, [1, 2, 3, 4, 5, 10, 11, 12, 13]).astype(np.uint8)
        background = (1 - face_all).astype(np.uint8)

        # Eye-shadow / eyeliner ring: dilated eyes minus eyeballs, intersected with skin
        k_eye = max(7, int(round(min(h, w) * 0.045)) | 1)
        eye_dil = cv2.dilate(eyes, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_eye, k_eye)))
        eye_ring = ((eye_dil > 0) & (eyes == 0) & (skin > 0)).astype(np.uint8)

        # Cheek / blush zone: skin located below eyes, above lip center, lateral to nose
        cheeks = np.zeros((h, w), dtype=np.uint8)
        ys_eye, xs_eye = np.where(eyes > 0)
        ys_lip, _ = np.where(lips > 0)
        ys_nose, xs_nose = np.where(nose > 0)
        if len(ys_eye) > 0 and len(ys_lip) > 0 and len(xs_nose) > 0:
            y_top = int(np.percentile(ys_eye, 85))
            y_bot = int(np.percentile(ys_lip, 35))
            x_n_min, x_n_max = int(np.percentile(xs_nose, 10)), int(np.percentile(xs_nose, 90))
            if y_bot > y_top + 4:
                band = np.zeros((h, w), dtype=np.uint8)
                band[y_top:y_bot, :] = 1
                band[:, x_n_min:x_n_max] = 0
                cheeks = ((band > 0) & (skin > 0) & (eye_ring == 0)).astype(np.uint8)
        if cheeks.sum() < 20:
            cheeks = ((skin > 0) & (eye_ring == 0)).astype(np.uint8)

        return {
            "lips": lips.astype(np.float32),
            "brows": brows.astype(np.float32),
            "eye_ring": eye_ring.astype(np.float32),
            "cheeks": cheeks.astype(np.float32),
            "skin": skin.astype(np.float32),
            "face_all": face_all.astype(np.float32),
            "background": background.astype(np.float32),
        }

    @staticmethod
    def masks_to_tensor(masks: Dict[str, np.ndarray], size: Tuple[int, int] | None = None) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        for k, m in masks.items():
            t = torch.from_numpy(m).float().unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
            if size is not None and (m.shape[0], m.shape[1]) != size:
                t = F.interpolate(t, size=size, mode="nearest")
            out[k] = t
        return out
