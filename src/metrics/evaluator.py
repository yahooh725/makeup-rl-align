"""Four-dimensional quantitative makeup transfer evaluator (zero conflation across metrics):
1. Identity & Geometry Preservation (InsightFace/ArcFace cosine ID sim, Ref ID leakage, 5-pt landmark NME)
2. Non-Makeup / Background Preservation (Bg L1, Bg PSNR, Bg LPIPS)
3. Region-Aware Makeup Fidelity (BiSeNet lips / eye_ring / cheeks / brows Lab histogram & mean alignment)
4. Visual Realism / Artifact Guard (HSV saturation overshoot, facial sharpness ratio)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import cv2
import lpips
import numpy as np
import torch
from PIL import Image

from src.backbone.face_parser import FaceParser


def _rgb_to_lab(img_u8: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img_u8, cv2.COLOR_RGB2LAB).astype(np.float32)


def _hist_bhattacharyya_sim(lab_a: np.ndarray, mask_a: np.ndarray, lab_b: np.ndarray, mask_b: np.ndarray) -> float:
    """Compute 1 - Bhattacharyya distance averaged over CIE-Lab a*, b* (chroma) and L* (lightness) histograms."""
    pa = lab_a[mask_a > 0.5]
    pb = lab_b[mask_b > 0.5]
    if len(pa) < 16 or len(pb) < 16:
        return float("nan")

    sims = []
    # Emphasize chroma (a*, b*) over illumination (L*)
    weights = [0.2, 0.4, 0.4]
    for ch, w in enumerate(weights):
        ha, _ = np.histogram(pa[:, ch], bins=32, range=(0.0, 256.0), density=False)
        hb, _ = np.histogram(pb[:, ch], bins=32, range=(0.0, 256.0), density=False)
        ha = ha.astype(np.float64) / max(ha.sum(), 1.0)
        hb = hb.astype(np.float64) / max(hb.sum(), 1.0)
        bc = float(np.sum(np.sqrt(ha * hb)))  # Bhattacharyya coefficient in [0, 1]
        sims.append(w * bc)
    return float(sum(sims))


def _delta_e_mean_sim(
    lab_gen: np.ndarray,
    lab_ref: np.ndarray,
    mask_gen: np.ndarray,
    mask_ref: np.ndarray,
    scale: float = 35.0,
) -> float:
    """Smooth similarity exp(-||mu_gen - mu_ref|| / scale) in Lab (weighted toward chroma a,b)."""
    pg = lab_gen[mask_gen > 0.5]
    pr = lab_ref[mask_ref > 0.5]
    if len(pg) < 16 or len(pr) < 16:
        return float("nan")
    w = np.array([0.5, 1.2, 1.2], dtype=np.float32)
    diff = (pg.mean(axis=0) - pr.mean(axis=0)) * w
    dist = float(np.linalg.norm(diff))
    return float(np.exp(-dist / scale))


def _makeup_delta_cosine(
    lab_src: np.ndarray,
    lab_gen: np.ndarray,
    lab_ref: np.ndarray,
    mask_src: np.ndarray,
    mask_ref: np.ndarray,
) -> float:
    """Measure how much (gen - src) moves toward (ref - src) in chroma+lightness space."""
    ps = lab_src[mask_src > 0.5]
    pg = lab_gen[mask_src > 0.5]
    pr = lab_ref[mask_ref > 0.5]
    if len(ps) < 16 or len(pr) < 16:
        return float("nan")
    target = pr.mean(axis=0) - ps.mean(axis=0)
    actual = pg.mean(axis=0) - ps.mean(axis=0)
    t_norm = float(np.linalg.norm(target))
    if t_norm < 2.0:
        # Reference and source already have very close tone in this region
        return float(np.exp(-np.linalg.norm(actual) / 20.0))
    proj = float(np.dot(actual, target) / (t_norm * t_norm))
    # Ideal proj = 1.0; penalize both under-transfer (<1) and overshoot (>1)
    return float(np.exp(-abs(1.0 - proj)))


class MakeupEvaluator:
    """Standalone four-dimensional evaluator for baseline, Pareto sweeps, GRPO, and ReFL."""

    def __init__(
        self,
        face_parser: FaceParser,
        device: str = "cuda:1",
        use_insightface: bool = True,
    ):
        self.face_parser = face_parser
        self.device = torch.device(device)
        self.lpips_fn = lpips.LPIPS(net="alex").to(self.device).eval()
        for p in self.lpips_fn.parameters():
            p.requires_grad_(False)

        self.face_app = None
        if use_insightface:
            try:
                from insightface.app import FaceAnalysis

                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
                self.face_app = FaceAnalysis(name="buffalo_l", providers=providers)
                ctx_id = self.device.index if self.device.type == "cuda" else -1
                self.face_app.prepare(ctx_id=ctx_id, det_size=(512, 512))
            except Exception as e:
                print(f"[MakeupEvaluator] InsightFace unavailable ({e}); falling back to facenet-pytorch.", flush=True)
                self.face_app = None

        self.facenet = None
        if self.face_app is None:
            from facenet_pytorch import InceptionResnetV1, MTCNN

            self.mtcnn = MTCNN(image_size=160, margin=16, device=self.device)
            self.facenet = InceptionResnetV1(pretrained="vggface2").to(self.device).eval()

    def _extract_id_and_kps(self, img_u8: np.ndarray) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if self.face_app is not None:
            bgr = cv2.cvtColor(img_u8, cv2.COLOR_RGB2BGR)
            faces = self.face_app.get(bgr)
            if not faces:
                return None, None
            # Largest face
            face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            emb = face.normed_embedding.astype(np.float32)
            kps = face.kps.astype(np.float32) if getattr(face, "kps", None) is not None else None
            return emb, kps

        # Fallback: facenet-pytorch
        pil = Image.fromarray(img_u8)
        boxes, _, points = self.mtcnn.detect(pil, landmarks=True)
        crop = self.mtcnn(pil)
        if crop is None:
            return None, None
        with torch.no_grad():
            emb = self.facenet(crop.unsqueeze(0).to(self.device)).squeeze(0).cpu().numpy()
        emb = emb / max(np.linalg.norm(emb), 1e-8)
        kps = points[0].astype(np.float32) if points is not None else None
        return emb, kps

    @torch.no_grad()
    def _masked_lpips(self, img_a: np.ndarray, img_b: np.ndarray, mask: np.ndarray) -> float:
        m = mask[..., None].astype(np.float32)
        ta = torch.from_numpy((img_a.astype(np.float32) / 127.5 - 1.0) * m).permute(2, 0, 1).unsqueeze(0).to(self.device)
        tb = torch.from_numpy((img_b.astype(np.float32) / 127.5 - 1.0) * m).permute(2, 0, 1).unsqueeze(0).to(self.device)
        return float(self.lpips_fn(ta, tb).item())

    def evaluate_single(
        self,
        src_pil: Image.Image,
        ref_pil: Image.Image,
        gen_pil: Image.Image,
        eval_size: int = 512,
    ) -> Dict[str, float]:
        src_im = src_pil.convert("RGB").resize((eval_size, eval_size), Image.BICUBIC)
        ref_im = ref_pil.convert("RGB").resize((eval_size, eval_size), Image.BICUBIC)
        gen_im = gen_pil.convert("RGB").resize((eval_size, eval_size), Image.BICUBIC)

        src_np = np.array(src_im, dtype=np.uint8)
        ref_np = np.array(ref_im, dtype=np.uint8)
        gen_np = np.array(gen_im, dtype=np.uint8)

        # 1. Identity & Geometry
        emb_src, kps_src = self._extract_id_and_kps(src_np)
        emb_ref, _ = self._extract_id_and_kps(ref_np)
        emb_gen, kps_gen = self._extract_id_and_kps(gen_np)

        id_src_sim = float(np.dot(emb_gen, emb_src)) if (emb_gen is not None and emb_src is not None) else float("nan")
        id_ref_leak = float(np.dot(emb_gen, emb_ref)) if (emb_gen is not None and emb_ref is not None) else float("nan")
        geom_nme = float("nan")
        if kps_src is not None and kps_gen is not None and len(kps_src) >= 2 and len(kps_gen) >= 2:
            iod = max(float(np.linalg.norm(kps_src[0] - kps_src[1])), 1.0)
            geom_nme = float(np.linalg.norm(kps_gen - kps_src, axis=1).mean() / iod)

        # 2. Face parsing masks
        src_masks = FaceParser.extract_region_masks(self.face_parser.parse(src_im))
        ref_masks = FaceParser.extract_region_masks(self.face_parser.parse(ref_im))
        gen_masks = FaceParser.extract_region_masks(self.face_parser.parse(gen_im))

        bg_m = src_masks["background"]
        bg_denom = max(float(bg_m.sum()) * 3.0, 1.0)
        bg_diff = np.abs(gen_np.astype(np.float32) - src_np.astype(np.float32)) / 255.0
        bg_l1 = float((bg_diff * bg_m[..., None]).sum() / bg_denom)
        bg_mse = float((((gen_np.astype(np.float32) - src_np.astype(np.float32)) / 255.0) ** 2 * bg_m[..., None]).sum() / bg_denom)
        bg_psnr = float(10.0 * np.log10(1.0 / max(bg_mse, 1e-8)))
        bg_lpips = self._masked_lpips(gen_np, src_np, bg_m)

        # 3. Region-aware Makeup Fidelity
        lab_src = _rgb_to_lab(src_np)
        lab_ref = _rgb_to_lab(ref_np)
        lab_gen = _rgb_to_lab(gen_np)

        region_weights = {"lips": 0.35, "eye_ring": 0.30, "cheeks": 0.20, "brows": 0.15}
        metrics: Dict[str, float] = {
            "id_arcface": id_src_sim,
            "id_ref_leakage": id_ref_leak,
            "geom_lmk_nme": geom_nme,
            "bg_l1": bg_l1,
            "bg_psnr": bg_psnr,
            "bg_lpips": bg_lpips,
        }

        weighted_hist, weighted_mean, weighted_delta, w_sum = 0.0, 0.0, 0.0, 0.0
        for reg, w in region_weights.items():
            h_sim = _hist_bhattacharyya_sim(lab_gen, gen_masks[reg], lab_ref, ref_masks[reg])
            m_sim = _delta_e_mean_sim(lab_gen, lab_ref, gen_masks[reg], ref_masks[reg])
            d_sim = _makeup_delta_cosine(lab_src, lab_gen, lab_ref, src_masks[reg], ref_masks[reg])
            metrics[f"mk_{reg}_hist"] = h_sim
            metrics[f"mk_{reg}_mean"] = m_sim
            metrics[f"mk_{reg}_delta"] = d_sim
            if not (np.isnan(h_sim) or np.isnan(m_sim) or np.isnan(d_sim)):
                weighted_hist += w * h_sim
                weighted_mean += w * m_sim
                weighted_delta += w * d_sim
                w_sum += w

        if w_sum > 0:
            metrics["makeup_hist_sim"] = weighted_hist / w_sum
            metrics["makeup_mean_sim"] = weighted_mean / w_sum
            metrics["makeup_delta_align"] = weighted_delta / w_sum
            metrics["makeup_fidelity_heuristic"] = (
                0.45 * metrics["makeup_hist_sim"]
                + 0.35 * metrics["makeup_mean_sim"]
                + 0.20 * metrics["makeup_delta_align"]
            )
        else:
            metrics["makeup_hist_sim"] = float("nan")
            metrics["makeup_mean_sim"] = float("nan")
            metrics["makeup_delta_align"] = float("nan")
            metrics["makeup_fidelity_heuristic"] = float("nan")

        # 4. Visual Realism / Artifact Guards
        hsv_gen = cv2.cvtColor(gen_np, cv2.COLOR_RGB2HSV).astype(np.float32)[..., 1] / 255.0
        hsv_ref = cv2.cvtColor(ref_np, cv2.COLOR_RGB2HSV).astype(np.float32)[..., 1] / 255.0
        face_m = gen_masks["face_all"] > 0.5
        ref_face_m = ref_masks["face_all"] > 0.5
        if face_m.sum() > 50 and ref_face_m.sum() > 50:
            sat_gen = float(np.percentile(hsv_gen[face_m], 95))
            sat_ref = float(np.percentile(hsv_ref[ref_face_m], 95))
            metrics["sat_overshoot"] = max(0.0, sat_gen - sat_ref)
        else:
            metrics["sat_overshoot"] = 0.0

        gray_src = cv2.cvtColor(src_np, cv2.COLOR_RGB2GRAY)
        gray_gen = cv2.cvtColor(gen_np, cv2.COLOR_RGB2GRAY)
        lap_src = cv2.Laplacian(gray_src, cv2.CV_32F)[src_masks["skin"] > 0.5]
        lap_gen = cv2.Laplacian(gray_gen, cv2.CV_32F)[gen_masks["skin"] > 0.5]
        if len(lap_src) > 50 and len(lap_gen) > 50:
            metrics["skin_sharpness_ratio"] = float(np.var(lap_gen) / max(np.var(lap_src), 1e-4))
        else:
            metrics["skin_sharpness_ratio"] = 1.0

        return metrics
