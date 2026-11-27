"""Two-stage training & comprehensive evaluation for Makeup Reward Model (Stage B1 + B2):
  Stage B1: Same-Makeup Different-ID Contrastive Pretraining (Hard-Negative InfoNCE)
            + Quantitative Disentanglement Audit (Cross-ID Makeup Retrieval Recall@1/5 vs CLIP baseline,
              ID-leakage probe, t-SNE coordinates export)
  Stage B2: Bradley-Terry Pairwise Ranking Fine-tuning on 4-output Preference Groups
            + Pairwise Ranking Accuracy Benchmark on Val & Human Gold Test Set
              (comparing Zero-Shot CLIP vs Region Lab Heuristic vs Contrastive-Only vs Full Makeup-RM)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader, Dataset
from transformers import CLIPVisionModel

from src.backbone.face_parser import FaceParser
from src.reward.makeup_rm import (
    MAKEUP_REGIONS,
    MakeupContrastiveEncoder,
    MakeupRewardModel,
    bradley_terry_ranking_loss,
    hard_negative_infonce_loss,
)


class MaskCache:
    """On-disk/in-memory cache of downsampled BiSeNet region masks to make RM training super fast."""

    def __init__(self, face_parser: FaceParser, cache_dir: Path, img_size: int = 224):
        self.face_parser = face_parser
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.img_size = img_size
        self._mem: Dict[str, Dict[str, torch.Tensor]] = {}

    def load_img_and_masks(self, path: str | Path) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        p = Path(path)
        im = Image.open(p).convert("RGB").resize((self.img_size, self.img_size), Image.BICUBIC)
        img_t = torch.from_numpy(np.array(im, dtype=np.float32) / 255.0).permute(2, 0, 1)  # (3, H, W)

        key = str(p.resolve())
        if key not in self._mem:
            digest = hashlib.md5(key.encode("utf-8")).hexdigest()[:12]
            mask_file = self.cache_dir / f"{digest}_{p.stem}_m{self.img_size}.npz"
            if mask_file.exists():
                npz = np.load(mask_file)
                masks = {reg: torch.from_numpy(npz[reg]).float().unsqueeze(0) for reg in MAKEUP_REGIONS}
            else:
                parsing = self.face_parser.parse(im)
                raw = FaceParser.extract_region_masks(parsing)
                np.savez_compressed(mask_file, **{reg: raw[reg].astype(np.float16) for reg in MAKEUP_REGIONS})
                masks = {reg: torch.from_numpy(raw[reg]).float().unsqueeze(0) for reg in MAKEUP_REGIONS}
            self._mem[key] = masks
        return img_t, self._mem[key]


class ContrastiveTripletDataset(Dataset):
    """Dataset yielding (anchor=transferred_A_M, positive=ref_or_B_M, hard_neg=bare_or_other_A)."""

    def __init__(self, items: List[dict], cache: MaskCache):
        self.items = items
        self.cache = cache

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        it = self.items[idx]
        a_img, a_m = self.cache.load_img_and_masks(it["anchor_path"])
        p_img, p_m = self.cache.load_img_and_masks(it["pos_path"])
        n_img, n_m = self.cache.load_img_and_masks(it["hard_neg_path"])
        return {
            "anchor_img": a_img,
            "anchor_masks": a_m,
            "pos_img": p_img,
            "pos_masks": p_m,
            "neg_img": n_img,
            "neg_masks": n_m,
            "style_id": it["style_id"],
            "person_id": it["anchor_pid"],
        }


class PairwisePreferenceDataset(Dataset):
    """Dataset yielding (ref, win, lose) preference pairs from 4-output groups."""

    def __init__(self, pairs: List[dict], cache: MaskCache):
        self.pairs = pairs
        self.cache = cache

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> dict:
        it = self.pairs[idx]
        r_img, r_m = self.cache.load_img_and_masks(it["ref_path"])
        w_img, w_m = self.cache.load_img_and_masks(it["win_path"])
        l_img, l_m = self.cache.load_img_and_masks(it["lose_path"])
        return {
            "ref_img": r_img,
            "ref_masks": r_m,
            "win_img": w_img,
            "win_masks": w_m,
            "lose_img": l_img,
            "lose_masks": l_m,
        }


def _collate_masked(batch: List[dict]) -> dict:
    out: dict = {}
    for k in batch[0].keys():
        v0 = batch[0][k]
        if isinstance(v0, torch.Tensor):
            out[k] = torch.stack([b[k] for b in batch], dim=0)
        elif isinstance(v0, dict):
            out[k] = {reg: torch.stack([b[k][reg] for b in batch], dim=0) for reg in v0.keys()}
        else:
            out[k] = [b[k] for b in batch]
    return out


@torch.no_grad()
def evaluate_contrastive_disentanglement(
    encoder: MakeupContrastiveEncoder,
    eval_items: List[dict],
    cache: MaskCache,
    device: torch.device,
    raw_clip_backbone: str = "openai/clip-vit-base-patch32",
) -> dict:
    """Evaluate:
    1. Same-Makeup Different-ID Retrieval Recall@1 and Recall@5 (vs raw CLIP baseline).
    2. Same-ID Hard-Negative Margin: sim(same_makeup_diff_ID) - sim(same_ID_diff_makeup).
    3. Export 2D t-SNE coordinates for portfolio visualization.
    """
    encoder.eval()
    try:
        raw_clip = CLIPVisionModel.from_pretrained(raw_clip_backbone, local_files_only=True).to(device).eval()
    except Exception:
        raw_clip = CLIPVisionModel.from_pretrained(raw_clip_backbone).to(device).eval()
    c_mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1, 3, 1, 1)
    c_std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1, 3, 1, 1)

    def _raw_clip_emb(img_b: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(img_b, size=(224, 224), mode="bilinear", align_corners=False)
        x = (x - c_mean) / c_std
        feat = raw_clip(pixel_values=x).pooler_output
        return F.normalize(feat, p=2, dim=-1)

    anchors_mk, pos_mk, neg_mk = [], [], []
    anchors_cl, pos_cl, neg_cl = [], [], []
    style_labels, pid_labels = [], []

    for it in eval_items:
        a_img, a_m = cache.load_img_and_masks(it["anchor_path"])
        p_img, p_m = cache.load_img_and_masks(it["pos_path"])
        n_img, n_m = cache.load_img_and_masks(it["hard_neg_path"])

        a_img_d = a_img.unsqueeze(0).to(device)
        p_img_d = p_img.unsqueeze(0).to(device)
        n_img_d = n_img.unsqueeze(0).to(device)
        a_m_d = {k: v.unsqueeze(0).to(device) for k, v in a_m.items()}
        p_m_d = {k: v.unsqueeze(0).to(device) for k, v in p_m.items()}
        n_m_d = {k: v.unsqueeze(0).to(device) for k, v in n_m.items()}

        za, _, _ = encoder(a_img_d, a_m_d)
        zp, _, _ = encoder(p_img_d, p_m_d)
        zn, _, _ = encoder(n_img_d, n_m_d)
        anchors_mk.append(za.cpu())
        pos_mk.append(zp.cpu())
        neg_mk.append(zn.cpu())

        anchors_cl.append(_raw_clip_emb(a_img_d).cpu())
        pos_cl.append(_raw_clip_emb(p_img_d).cpu())
        neg_cl.append(_raw_clip_emb(n_img_d).cpu())
        style_labels.append(it["style_id"])
        pid_labels.append(it["anchor_pid"])

    def _metrics(A: torch.Tensor, P: torch.Tensor, N: torch.Tensor, styles: List[str]) -> dict:
        A = torch.cat(A, dim=0)
        P = torch.cat(P, dim=0)
        N = torch.cat(N, dim=0)
        # Retrieval over unique style gallery (one pos per unique style)
        uniq_styles = sorted(set(styles))
        gal_idx = [styles.index(s) for s in uniq_styles]
        gallery = P[gal_idx]  # (S, D)
        sim_gal = torch.matmul(A, gallery.T)  # (N_q, S)
        gt = torch.tensor([uniq_styles.index(s) for s in styles])
        top1 = (sim_gal.argmax(dim=1) == gt).float().mean().item()
        k5 = min(5, len(uniq_styles))
        top5 = (sim_gal.topk(k5, dim=1).indices == gt.unsqueeze(1)).any(dim=1).float().mean().item()

        pos_sim = (A * P).sum(dim=-1).mean().item()
        hard_neg_sim = (A * N).sum(dim=-1).mean().item()
        # Pairwise separation: P(sim(same_makeup_diff_ID) > sim(same_ID_diff_makeup))
        disentangle_acc = ((A * P).sum(dim=-1) > (A * N).sum(dim=-1)).float().mean().item()
        return {
            "recall_at_1": round(top1, 4),
            "recall_at_5": round(top5, 4),
            "same_makeup_diff_id_sim": round(pos_sim, 4),
            "same_id_diff_makeup_sim": round(hard_neg_sim, 4),
            "disentanglement_margin": round(pos_sim - hard_neg_sim, 4),
            "disentanglement_acc": round(disentangle_acc, 4),
        }

    mk_stats = _metrics(anchors_mk, pos_mk, neg_mk, style_labels)
    cl_stats = _metrics(anchors_cl, pos_cl, neg_cl, style_labels)

    # Export t-SNE on makeup encoder embeddings for visualization
    tsne_points = []
    if len(anchors_mk) >= 12:
        all_emb = torch.cat(anchors_mk, dim=0).numpy()
        perp = min(15, max(5, len(all_emb) // 4))
        coords = TSNE(n_components=2, perplexity=perp, random_state=42).fit_transform(all_emb)
        for (x, y), sid, pid in zip(coords.tolist(), style_labels, pid_labels):
            tsne_points.append({"x": round(x, 3), "y": round(y, 3), "style_id": sid, "person_id": pid})

    del raw_clip
    torch.cuda.empty_cache()
    return {"makeup_encoder": mk_stats, "raw_clip_baseline": cl_stats, "tsne_points": tsne_points}


@torch.no_grad()
def evaluate_pairwise_accuracy(
    model: MakeupRewardModel,
    pairs: List[dict],
    cache: MaskCache,
    device: torch.device,
) -> dict:
    """Evaluate pairwise accuracy of (1) full Makeup-RM, (2) contrastive cosine only, (3) raw CLIP cosine."""
    model.eval()
    try:
        raw_clip = CLIPVisionModel.from_pretrained(model.encoder.backbone_name, local_files_only=True).to(device).eval()
    except Exception:
        raw_clip = CLIPVisionModel.from_pretrained(model.encoder.backbone_name).to(device).eval()
    c_mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1, 3, 1, 1)
    c_std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1, 3, 1, 1)

    def _clip_emb(img_b: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(img_b, size=(224, 224), mode="bilinear", align_corners=False)
        x = (x - c_mean) / c_std
        return F.normalize(raw_clip(pixel_values=x).pooler_output, p=2, dim=-1)

    hits_rm, hits_cos, hits_clip, hits_heur = [], [], [], []
    margins_rm = []

    for it in pairs:
        r_img, r_m = cache.load_img_and_masks(it["ref_path"])
        w_img, w_m = cache.load_img_and_masks(it["win_path"])
        l_img, l_m = cache.load_img_and_masks(it["lose_path"])

        r_img_d = r_img.unsqueeze(0).to(device)
        w_img_d = w_img.unsqueeze(0).to(device)
        l_img_d = l_img.unsqueeze(0).to(device)
        r_m_d = {k: v.unsqueeze(0).to(device) for k, v in r_m.items()}
        w_m_d = {k: v.unsqueeze(0).to(device) for k, v in w_m.items()}
        l_m_d = {k: v.unsqueeze(0).to(device) for k, v in l_m.items()}

        ref_feats = model.encode_reference(r_img_d, r_m_d)
        sw = float(model.score_with_cached_ref(w_img_d, w_m_d, ref_feats).item())
        sl = float(model.score_with_cached_ref(l_img_d, l_m_d, ref_feats).item())
        hits_rm.append(1.0 if sw > sl else 0.0)
        margins_rm.append(sw - sl)

        zw, _, _ = model.encoder(w_img_d, w_m_d)
        zl, _, _ = model.encoder(l_img_d, l_m_d)
        zr = ref_feats[0]
        hits_cos.append(1.0 if float((zw * zr).sum()) > float((zl * zr).sum()) else 0.0)

        cr, cw, cl = _clip_emb(r_img_d), _clip_emb(w_img_d), _clip_emb(l_img_d)
        hits_clip.append(1.0 if float((cw * cr).sum()) > float((cl * cr).sum()) else 0.0)

        if "win_heuristic" in it and "lose_heuristic" in it:
            hits_heur.append(1.0 if it["win_heuristic"] > it["lose_heuristic"] else 0.0)

    del raw_clip
    torch.cuda.empty_cache()
    res = {
        "n_pairs": len(pairs),
        "raw_clip_pairwise_acc": round(float(np.mean(hits_clip)), 4) if hits_clip else 0.0,
        "contrastive_cos_pairwise_acc": round(float(np.mean(hits_cos)), 4) if hits_cos else 0.0,
        "makeup_rm_pairwise_acc": round(float(np.mean(hits_rm)), 4) if hits_rm else 0.0,
        "makeup_rm_mean_margin": round(float(np.mean(margins_rm)), 4) if margins_rm else 0.0,
    }
    if hits_heur:
        res["region_lab_heuristic_acc"] = round(float(np.mean(hits_heur)), 4)
    return res


def train_two_stage_rm(
    contrastive_json: Path,
    pairwise_json: Path,
    output_dir: Path,
    backbone_name: str = "openai/clip-vit-base-patch32",
    device_str: str = "cuda:1",
    epochs_contrastive: int = 12,
    epochs_pairwise: int = 25,
    batch_size: int = 16,
    lr_contrastive: float = 3e-4,
    lr_pairwise: float = 8e-4,
    compact_head: bool = True,
    freeze_encoder_b2: bool = True,
    init_encoder_ckpt: Path | None = None,
    seed: int = 42,
) -> Path:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(device_str)
    face_parser = FaceParser(ROOT / "weights" / "FLUX-Makeup" / "79999_iter.pth", device=device)
    cache = MaskCache(face_parser, ROOT / "data" / "cache" / "rm_masks", img_size=224)

    c_data = json.loads(contrastive_json.read_text(encoding="utf-8"))
    p_data = json.loads(pairwise_json.read_text(encoding="utf-8"))

    # ---------- Stage B1: Same-Makeup Different-ID Contrastive Pretraining ----------
    encoder = MakeupContrastiveEncoder(
        backbone_name=backbone_name, embed_dim=256, lora_rank=8, lora_last_n_layers=4
    ).to(device)

    train_c_ds = ContrastiveTripletDataset(c_data["train"], cache)
    train_c_loader = DataLoader(train_c_ds, batch_size=batch_size, shuffle=True, drop_last=True, collate_fn=_collate_masked)
    opt_c = torch.optim.AdamW([p for p in encoder.parameters() if p.requires_grad], lr=lr_contrastive, weight_decay=1e-2)
    sched_c = torch.optim.lr_scheduler.CosineAnnealingLR(opt_c, T_max=max(epochs_contrastive, 1))

    print(f"[MakeupRM Stage B1] Contrastive training | train={len(train_c_ds)} | val={len(c_data['val'])}", flush=True)
    best_disentangle = -1e9
    best_enc_path = output_dir / "contrastive_encoder_best.pt"
    c_history = []

    if init_encoder_ckpt and init_encoder_ckpt.exists():
        print(f"[MakeupRM Stage B1] Loading pretrained Stage B1 encoder from {init_encoder_ckpt}", flush=True)
        encoder.load_state_dict(torch.load(str(init_encoder_ckpt), map_location=device, weights_only=True))
        torch.save(encoder.state_dict(), str(best_enc_path))
    else:
        for ep in range(1, epochs_contrastive + 1):
            encoder.train()
            losses = []
            for batch in train_c_loader:
                opt_c.zero_grad(set_to_none=True)
                a_img = batch["anchor_img"].to(device)
                p_img = batch["pos_img"].to(device)
                n_img = batch["neg_img"].to(device)
                a_m = {k: v.to(device) for k, v in batch["anchor_masks"].items()}
                p_m = {k: v.to(device) for k, v in batch["pos_masks"].items()}
                n_m = {k: v.to(device) for k, v in batch["neg_masks"].items()}

                za, reg_a, _ = encoder(a_img, a_m)
                zp, reg_p, _ = encoder(p_img, p_m)
                zn, reg_n, _ = encoder(n_img, n_m)

                loss_global = hard_negative_infonce_loss(za, zp, zn, temperature=0.07, hard_neg_weight=2.0)
                loss_reg = sum(
                    hard_negative_infonce_loss(reg_a[r], reg_p[r], reg_n[r], temperature=0.10, hard_neg_weight=1.5)
                    for r in ("lips", "eye_ring", "cheeks")
                ) / 3.0
                loss = loss_global + 0.35 * loss_reg
                loss.backward()
                torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
                opt_c.step()
                losses.append(float(loss.item()))
            sched_c.step()

            eval_res = evaluate_contrastive_disentanglement(encoder, c_data["val"], cache, device, backbone_name)
            mk_val = eval_res["makeup_encoder"]
            rec = {"epoch": ep, "loss": round(float(np.mean(losses)), 4), "val": mk_val}
            c_history.append(rec)
            print(
                f"  [B1 ep={ep:02d}] loss={rec['loss']:.4f} | R@1={mk_val['recall_at_1']:.3f} "
                f"| R@5={mk_val['recall_at_5']:.3f} | DisAcc={mk_val['disentanglement_acc']:.3f} "
                f"| Margin={mk_val['disentanglement_margin']:.3f}",
                flush=True,
            )
            score = mk_val["disentanglement_acc"] + 0.5 * mk_val["recall_at_1"]
            if score > best_disentangle:
                best_disentangle = score
                torch.save(encoder.state_dict(), str(best_enc_path))

    encoder.load_state_dict(torch.load(str(best_enc_path), map_location=device, weights_only=True))
    final_c_eval = evaluate_contrastive_disentanglement(
        encoder, c_data.get("test", c_data["val"]), cache, device, backbone_name
    )
    print(f"[MakeupRM Stage B1 TEST] MakeupEncoder={final_c_eval['makeup_encoder']} vs CLIP={final_c_eval['raw_clip_baseline']}", flush=True)

    # ---------- Stage B2: Pairwise Ranking Reward Model ----------
    model = MakeupRewardModel(encoder, compact_head=compact_head).to(device)
    train_p_ds = PairwisePreferenceDataset(p_data["train"], cache)
    train_p_loader = DataLoader(train_p_ds, batch_size=batch_size, shuffle=True, collate_fn=_collate_masked)

    if freeze_encoder_b2:
        for p in model.encoder.parameters():
            p.requires_grad_(False)
        head_params = list(model.scorer.parameters()) + [model.cosine_weight]
        opt_p = torch.optim.AdamW(head_params, lr=lr_pairwise, weight_decay=5e-2)
    else:
        enc_params = [p for p in model.encoder.parameters() if p.requires_grad]
        head_params = list(model.scorer.parameters()) + [model.cosine_weight]
        opt_p = torch.optim.AdamW(
            [{"params": enc_params, "lr": lr_pairwise * 0.15}, {"params": head_params, "lr": lr_pairwise}],
            weight_decay=5e-2,
        )
    sched_p = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p, T_max=max(epochs_pairwise, 1))

    print(
        f"[MakeupRM Stage B2] Pairwise training | compact_head={compact_head} | freeze_enc={freeze_encoder_b2} "
        f"| train_pairs={len(train_p_ds)} | val_pairs={len(p_data['val'])}",
        flush=True,
    )
    best_val_acc = -1.0
    best_rm_path = output_dir / "makeup_rm_best.pt"
    p_history = []

    for ep in range(1, epochs_pairwise + 1):
        model.train()
        if freeze_encoder_b2:
            model.encoder.eval()
        losses = []
        for batch in train_p_loader:
            opt_p.zero_grad(set_to_none=True)
            r_img = batch["ref_img"].to(device)
            w_img = batch["win_img"].to(device)
            l_img = batch["lose_img"].to(device)
            r_m = {k: v.to(device) for k, v in batch["ref_masks"].items()}
            w_m = {k: v.to(device) for k, v in batch["win_masks"].items()}
            l_m = {k: v.to(device) for k, v in batch["lose_masks"].items()}

            ref_feats = model.encode_reference(r_img, r_m)
            sw = model.score_with_cached_ref(w_img, w_m, ref_feats)
            sl = model.score_with_cached_ref(l_img, l_m, ref_feats)
            loss = bradley_terry_ranking_loss(sw, sl, reg_weight=5e-3, margin=0.05)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_p.step()
            losses.append(float(loss.item()))
        sched_p.step()

        val_res = evaluate_pairwise_accuracy(model, p_data["val"], cache, device)
        rec = {"epoch": ep, "loss": round(float(np.mean(losses)), 4), "val": val_res}
        p_history.append(rec)
        print(
            f"  [B2 ep={ep:02d}] loss={rec['loss']:.4f} | RM_Acc={val_res['makeup_rm_pairwise_acc']:.3f} "
            f"| ContrastCos={val_res['contrastive_cos_pairwise_acc']:.3f} | CLIP={val_res['raw_clip_pairwise_acc']:.3f}",
            flush=True,
        )
        if val_res["makeup_rm_pairwise_acc"] >= best_val_acc:
            best_val_acc = val_res["makeup_rm_pairwise_acc"]
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "backbone_name": backbone_name,
                    "compact_head": compact_head,
                    "val_metrics": val_res,
                },
                str(best_rm_path),
            )

    # Final evaluation on held-out test / human gold pairs
    best_payload = torch.load(str(best_rm_path), map_location=device, weights_only=False)
    model.load_state_dict(best_payload["state_dict"])
    test_eval = evaluate_pairwise_accuracy(model, p_data.get("test", p_data["val"]), cache, device)
    gold_eval = (
        evaluate_pairwise_accuracy(model, p_data["gold_human"], cache, device)
        if p_data.get("gold_human")
        else None
    )

    summary = {
        "backbone_name": backbone_name,
        "stage_b1_contrastive_history": c_history,
        "stage_b1_disentanglement_eval": final_c_eval,
        "stage_b2_pairwise_history": p_history,
        "stage_b2_test_eval": test_eval,
        "stage_b2_gold_human_eval": gold_eval,
        "best_checkpoint": str(best_rm_path),
    }
    (output_dir / "makeup_rm_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[MakeupRM DONE] Saved report -> {output_dir / 'makeup_rm_report.json'}", flush=True)
    return best_rm_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--contrastive-json", type=Path, required=True)
    parser.add_argument("--pairwise-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs" / "makeup_rm_v1")
    parser.add_argument("--backbone", type=str, default="openai/clip-vit-base-patch32")
    parser.add_argument("--device", type=str, default="cuda:1")
    parser.add_argument("--epochs-contrastive", type=int, default=12)
    parser.add_argument("--epochs-pairwise", type=int, default=25)
    parser.add_argument("--lr-pairwise", type=float, default=8e-4)
    parser.add_argument("--legacy-head", action="store_true")
    parser.add_argument("--unfreeze-encoder-b2", action="store_true")
    parser.add_argument("--init-encoder", type=Path, default=None)
    args = parser.parse_args()
    train_two_stage_rm(
        args.contrastive_json,
        args.pairwise_json,
        args.output_dir,
        backbone_name=args.backbone,
        device_str=args.device,
        epochs_contrastive=args.epochs_contrastive,
        epochs_pairwise=args.epochs_pairwise,
        lr_pairwise=args.lr_pairwise,
        compact_head=not args.legacy_head,
        freeze_encoder_b2=not args.unfreeze_encoder_b2,
        init_encoder_ckpt=args.init_encoder,
    )


if __name__ == "__main__":
    main()
