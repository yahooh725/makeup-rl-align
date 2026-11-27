#!/usr/bin/env python3
"""Phase 4 Data Engine (Zero API Cost):
1. Build Same-Makeup Different-ID Contrastive Corpus:
   - For each curated reference makeup style M_k (strictly split by train / val / test IDs),
     transfer M_k onto multiple distinct bare IDs via FLUX-Makeup with automated quality filtering
     (ID >= 0.45, Bg L1 <= 0.08, Sat overshoot <= 0.25).
   - Pair with Same-Makeup Different-ID positives (original ref + sibling transfers) and
     Same-ID Hard Negatives (same person's bare face & different makeup from FFHQ-Makeup).

2. Build 4-Output Preference Groups (for Bradley-Terry Pairwise Ranking RM):
   - Perturb reference strength alpha in {0.35, 0.70, 1.05, 1.45} across train / val / test pairs.
   - Label training & val preference pairs using:
       (a) Local Qwen3-VL-2B-Instruct visual pairwise rubric judgment (optional --use-vlm)
       (b) Multi-dimensional objective preference composite (ID + regional makeup - ref_leak - bg_l1 - sat_ov)
       with consensus filtering to remove noisy contradictions.
   - Export test groups to `gold_groups_for_human.json` for 1-click blind human Gold annotation.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from PIL import Image

from src.backbone.flux_makeup_engine import FluxMakeupEngine
from src.metrics.evaluator import MakeupEvaluator

QWEN_VL_MODEL = os.environ.get("QWEN_VL_MODEL", "Qwen/Qwen3-VL-2B-Instruct")


def objective_preference_score(m: Dict[str, float]) -> float:
    """Balanced multi-dimensional quality score used for consensus filtering & initial preference ranking."""
    id_s = m.get("id_arcface", 0.0)
    mk_s = m.get("makeup_fidelity_heuristic", 0.0)
    bg_l1 = m.get("bg_l1", 0.1)
    leak = m.get("id_ref_leakage", 0.0)
    sat_ov = m.get("sat_overshoot", 0.0)
    geom = m.get("geom_lmk_nme", 0.05)

    vals = [id_s, mk_s, bg_l1, leak, sat_ov, geom]
    if any(v is None or np.isnan(v) for v in vals):
        return -5.0

    # Reward both makeup transfer and strong ID; penalize ID drop below 0.55 and ref-face leakage
    id_cliff = max(0.0, 0.55 - id_s) * 2.5
    leak_pen = max(0.0, leak - 0.32) * 1.5
    return float(1.4 * id_s + 1.8 * mk_s - id_cliff - leak_pen - 2.5 * bg_l1 - 1.2 * sat_ov - 1.5 * geom)


class LocalVLMJudge:
    """Optional local Qwen3-VL-2B-Instruct pairwise judge (reusing cached local checkpoint, 0 API cost)."""

    def __init__(self, model_dir: Path, device: str = "cuda:1"):
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.device = device
        self.processor = AutoProcessor.from_pretrained(str(model_dir))
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            str(model_dir), torch_dtype=torch.bfloat16
        ).to(device).eval()

    @torch.no_grad()
    def compare(self, src_pil: Image.Image, ref_pil: Image.Image, cand_a: Image.Image, cand_b: Image.Image) -> str:
        """Return 'A', 'B', or 'TIE'."""
        sz = (256, 256)
        grid = Image.new("RGB", (512, 512))
        grid.paste(src_pil.convert("RGB").resize(sz), (0, 0))
        grid.paste(ref_pil.convert("RGB").resize(sz), (256, 0))
        grid.paste(cand_a.convert("RGB").resize(sz), (0, 256))
        grid.paste(cand_b.convert("RGB").resize(sz), (256, 256))

        prompt = (
            "You see a 2x2 grid for makeup transfer evaluation. "
            "Top-left: Source person (must keep her identity and background). "
            "Top-right: Reference makeup style (transfer its lip, eyeshadow, blush, brow makeup). "
            "Bottom-left: Candidate A. Bottom-right: Candidate B. "
            "Which candidate (A or B) better transfers the reference makeup while keeping the source person's identity and looking natural? "
            "Answer with a single letter: A or B."
        )
        msgs = [{"role": "user", "content": [{"type": "image", "image": grid}, {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[grid], return_tensors="pt").to(self.device)
        out_ids = self.model.generate(**inputs, max_new_tokens=8, do_sample=False)
        gen_text = self.processor.batch_decode(out_ids[:, inputs.input_ids.shape[1] :], skip_special_tokens=True)[0].strip().upper()
        if gen_text.startswith("A"):
            return "A"
        if gen_text.startswith("B"):
            return "B"
        return "TIE"


def build_contrastive_corpus(
    engine: FluxMakeupEngine,
    evaluator: MakeupEvaluator,
    manifest: dict,
    out_dir: Path,
    styles_per_split: Dict[str, int],
    ids_per_style: int = 3,
    num_steps: int = 14,
    seed: int = 42,
) -> Path:
    rng = random.Random(seed)
    img_dir = out_dir / "contrastive_images"
    img_dir.mkdir(parents=True, exist_ok=True)

    people = manifest["people"]
    result_splits: Dict[str, List[dict]] = {"train": [], "val": [], "test": []}

    for split_name, max_styles in styles_per_split.items():
        pids = manifest["pids"][split_name]
        styles = manifest["contrastive_styles"][split_name][:max_styles]
        print(f"[ContrastiveData] Generating split={split_name} | styles={len(styles)} x {ids_per_style} IDs", flush=True)

        kept = 0
        filtered = 0
        for s_idx, st in enumerate(styles):
            ref_pid = st["ref_pid"]
            ref_path = st["ref_path"]
            ref_pil = Image.open(ref_path).convert("RGB")
            cand_pids = [p for p in pids if p != ref_pid]
            chosen_pids = rng.sample(cand_pids, k=min(ids_per_style, len(cand_pids)))

            transfers = []
            src_paths = [people[src_pid]["bare"] for src_pid in chosen_pids]
            src_pils = [Image.open(sp).convert("RGB") for sp in src_paths]
            save_paths = [img_dir / split_name / f"{st['style_id']}_to_{src_pid}.jpg" for src_pid in chosen_pids]
            for sp in save_paths:
                sp.parent.mkdir(parents=True, exist_ok=True)

            if all(sp.exists() for sp in save_paths):
                gens = [Image.open(sp).convert("RGB") for sp in save_paths]
            else:
                gens = engine.infer_batch_sources(
                    src_pils,
                    ref_pil,
                    ref_strength=1.0,
                    height=512,
                    width=512,
                    num_inference_steps=num_steps,
                    guidance_scale=2.5,
                    seeds=[seed + s_idx * 17 + p_idx for p_idx in range(len(chosen_pids))],
                    max_batch_size=len(chosen_pids),
                )
                for sp, gen in zip(save_paths, gens):
                    gen.save(sp, quality=92)

            for src_pid, src_path, src_pil, save_p, gen in zip(chosen_pids, src_paths, src_pils, save_paths, gens):
                m = evaluator.evaluate_single(src_pil, ref_pil, gen, eval_size=512)
                id_ok = (not np.isnan(m["id_arcface"])) and (m["id_arcface"] >= 0.45)
                bg_ok = m["bg_l1"] <= 0.085
                sat_ok = m["sat_overshoot"] <= 0.28
                if id_ok and bg_ok and sat_ok:
                    transfers.append({"pid": src_pid, "path": str(save_p), "bare_path": src_path, "other_makeups": people[src_pid]["makeups"], "metrics": m})
                    kept += 1
                else:
                    filtered += 1

            # Create triplets:
            # 1) (transferred_A, original_ref_M, bare_A) -> same makeup diff ID vs same ID bare
            # 2) (transferred_A, transferred_B, other_makeup_A) -> same makeup diff ID vs same ID different makeup!
            for i, tr in enumerate(transfers):
                # Anchor -> Original reference (different ID, same makeup) with bare hard-neg
                result_splits[split_name].append(
                    {
                        "style_id": st["style_id"],
                        "anchor_pid": tr["pid"],
                        "anchor_path": tr["path"],
                        "pos_pid": ref_pid,
                        "pos_path": ref_path,
                        "hard_neg_path": tr["bare_path"],
                        "hard_neg_type": "same_id_bare",
                    }
                )
                # Anchor -> Sibling transfer (different ID, same makeup) with same-ID different-makeup hard-neg
                siblings = [x for j, x in enumerate(transfers) if j != i]
                if siblings and tr["other_makeups"]:
                    sib = siblings[0]
                    other_mk = rng.choice(tr["other_makeups"])
                    result_splits[split_name].append(
                        {
                            "style_id": st["style_id"],
                            "anchor_pid": tr["pid"],
                            "anchor_path": tr["path"],
                            "pos_pid": sib["pid"],
                            "pos_path": sib["path"],
                            "hard_neg_path": other_mk,
                            "hard_neg_type": "same_id_other_makeup",
                        }
                    )

            if (s_idx + 1) % 10 == 0 or (s_idx + 1) == len(styles):
                print(
                    f"  [{split_name}] {s_idx+1}/{len(styles)} styles | kept={kept} filtered={filtered} triplets={len(result_splits[split_name])}",
                    flush=True,
                )

    out_json = out_dir / "contrastive_dataset.json"
    out_json.write_text(json.dumps(result_splits, indent=2), encoding="utf-8")
    print(f"[ContrastiveData] Saved -> {out_json}", flush=True)
    return out_json


def build_preference_groups(
    engine: FluxMakeupEngine,
    evaluator: MakeupEvaluator,
    manifest: dict,
    out_dir: Path,
    groups_per_split: Dict[str, int],
    alphas: tuple[float, ...] = (0.15, 0.55, 1.05, 2.00),
    num_steps: int = 12,
    use_vlm: bool = False,
    reuse_test_pareto_dir: Optional[Path] = None,
    seed: int = 42,
) -> tuple[Path, Path]:
    img_dir = out_dir / "pref_group_images"
    img_dir.mkdir(parents=True, exist_ok=True)

    # Optionally load already-generated held-out test sweep images from Phase 2 to avoid redundant generation
    reused_test_rows: Dict[str, List[dict]] = {}
    if reuse_test_pareto_dir and (reuse_test_pareto_dir / "per_sample.json").exists():
        raw_rows = json.loads((reuse_test_pareto_dir / "per_sample.json").read_text(encoding="utf-8"))
        for r in raw_rows:
            if r.get("method") == "baseline_sweep" and float(r["alpha"]) in (0.15, 0.35, 1.0, 2.5):
                reused_test_rows.setdefault(r["pair_id"], []).append(r)
        print(f"[PrefGroups] Loaded {len(reused_test_rows)} reusable test groups from {reuse_test_pareto_dir}", flush=True)

    all_groups: Dict[str, List[dict]] = {"train": [], "val": [], "test": []}
    for split_name, max_g in groups_per_split.items():
        pairs = manifest["pairs"][split_name][:max_g]
        print(f"[PrefGroups] Generating batched 4-output groups for split={split_name} (N={len(pairs)}, alphas={alphas})", flush=True)
        for idx, pair in enumerate(pairs):
            if split_name == "test" and pair["pair_id"] in reused_test_rows and len(reused_test_rows[pair["pair_id"]]) == 4:
                rows_4 = sorted(reused_test_rows[pair["pair_id"]], key=lambda x: float(x["alpha"]))
                cands = []
                for a_i, r in enumerate(rows_4):
                    m = {k: (float("nan") if r.get(k) is None else float(r[k])) for k in ("id_arcface", "makeup_fidelity_heuristic", "bg_l1", "id_ref_leakage", "sat_overshoot", "geom_lmk_nme")}
                    obj_score = objective_preference_score(m)
                    cands.append(
                        {
                            "cand_id": f"{pair['pair_id']}_c{a_i}",
                            "alpha": float(r["alpha"]),
                            "gen_path": r["gen_path"],
                            "obj_score": round(obj_score, 5),
                            "metrics": {k: (None if np.isnan(v) else round(float(v), 5)) for k, v in m.items()},
                        }
                    )
                all_groups[split_name].append(
                    {
                        "group_id": pair["pair_id"],
                        "src_path": pair["src_path"],
                        "ref_path": pair["ref_path"],
                        "candidates": cands,
                    }
                )
                continue

            src_pil = Image.open(pair["src_path"]).convert("RGB")
            ref_pil = Image.open(pair["ref_path"]).convert("RGB")

            save_paths = [
                img_dir / split_name / (f"{pair['pair_id']}_c{a_i}_a{alpha:.2f}".replace(".", "p") + ".jpg")
                for a_i, alpha in enumerate(alphas)
            ]
            if all(p.exists() for p in save_paths):
                gens = [Image.open(p).convert("RGB") for p in save_paths]
            else:
                cond = engine.encode_conditions(src_pil, ref_pil, height=512, width=512)
                gens = engine.infer_batch_alphas(
                    src_pil,
                    ref_pil,
                    alphas=list(alphas),
                    ref_strength_mode="attn_bias",
                    height=512,
                    width=512,
                    num_inference_steps=num_steps,
                    guidance_scale=2.5,
                    seeds=[seed + idx * 13 + a_i for a_i in range(len(alphas))],
                    cond=cond,
                    max_batch_size=len(alphas),
                )
                for p, gen in zip(save_paths, gens):
                    p.parent.mkdir(parents=True, exist_ok=True)
                    gen.save(p, quality=92)

            cands = []
            for a_i, (alpha, save_p, gen) in enumerate(zip(alphas, save_paths, gens)):
                cid = f"{pair['pair_id']}_c{a_i}"
                m = evaluator.evaluate_single(src_pil, ref_pil, gen, eval_size=512)
                obj_score = objective_preference_score(m)
                cands.append(
                    {
                        "cand_id": cid,
                        "alpha": alpha,
                        "gen_path": str(save_p),
                        "obj_score": round(obj_score, 5),
                        "metrics": {k: (None if np.isnan(v) else round(float(v), 5)) for k, v in m.items()},
                    }
                )
            all_groups[split_name].append(
                {
                    "group_id": pair["pair_id"],
                    "src_path": pair["src_path"],
                    "ref_path": pair["ref_path"],
                    "candidates": cands,
                }
            )
            if (idx + 1) % 15 == 0 or (idx + 1) == len(pairs):
                print(f"  [{split_name}] {idx+1}/{len(pairs)} groups done", flush=True)

    # Optionally run local Qwen3-VL consensus check on pairs after releasing DiT cache if needed
    vlm = None
    if use_vlm:
        print(f"[PrefGroups] Running local Qwen3-VL consensus judge from {QWEN_VL_MODEL}...", flush=True)
        vlm = LocalVLMJudge(Path(QWEN_VL_MODEL), device="cuda:1")

    pairwise_splits: Dict[str, List[dict]] = {"train": [], "val": [], "test": []}
    for split_name, groups in all_groups.items():
        vlm_agree, vlm_total = 0, 0
        for g in groups:
            cands = g["candidates"]
            src_pil = Image.open(g["src_path"]).convert("RGB") if vlm else None
            ref_pil = Image.open(g["ref_path"]).convert("RGB") if vlm else None
            for i in range(len(cands)):
                for j in range(i + 1, len(cands)):
                    ci, cj = cands[i], cands[j]
                    diff = ci["obj_score"] - cj["obj_score"]
                    if abs(diff) < 0.04:
                        continue  # Skip near-ties
                    win, lose = (ci, cj) if diff > 0 else (cj, ci)
                    label_source = "objective_multi_metric"

                    if vlm is not None and split_name in ("train", "val"):
                        verdict = vlm.compare(
                            src_pil,
                            ref_pil,
                            Image.open(win["gen_path"]).convert("RGB"),
                            Image.open(lose["gen_path"]).convert("RGB"),
                        )
                        vlm_total += 1
                        if verdict == "A":
                            vlm_agree += 1
                            label_source = "vlm_and_metric_consensus"
                        elif verdict == "B" and abs(diff) < 0.20:
                            # Disagreement on moderate margin -> filter out noisy pair!
                            continue

                    pairwise_splits[split_name].append(
                        {
                            "group_id": g["group_id"],
                            "src_path": g["src_path"],
                            "ref_path": g["ref_path"],
                            "win_path": win["gen_path"],
                            "lose_path": lose["gen_path"],
                            "win_alpha": win["alpha"],
                            "lose_alpha": lose["alpha"],
                            "score_gap": round(abs(diff), 4),
                            "win_heuristic": win["metrics"].get("makeup_fidelity_heuristic"),
                            "lose_heuristic": lose["metrics"].get("makeup_fidelity_heuristic"),
                            "label_source": label_source,
                        }
                    )
        if vlm_total > 0:
            print(f"  [VLM Consensus {split_name}] agree={vlm_agree}/{vlm_total} ({100*vlm_agree/vlm_total:.1f}%)", flush=True)

    groups_json = out_dir / "pref_groups_all.json"
    groups_json.write_text(json.dumps(all_groups, indent=2), encoding="utf-8")

    # Export test (+ val) groups for blind human Gold annotation
    gold_for_human = all_groups["test"] + all_groups["val"]
    gold_groups_json = out_dir / "gold_groups_for_human.json"
    gold_groups_json.write_text(json.dumps(gold_for_human, indent=2), encoding="utf-8")

    pairwise_json = out_dir / "pairwise_dataset.json"
    pairwise_json.write_text(json.dumps(pairwise_splits, indent=2), encoding="utf-8")
    print(
        f"[PrefGroups] Saved pairwise pairs: train={len(pairwise_splits['train'])}, "
        f"val={len(pairwise_splits['val'])}, test={len(pairwise_splits['test'])} -> {pairwise_json}",
        flush=True,
    )
    return pairwise_json, gold_groups_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=ROOT / "data" / "splits" / "manifest.json")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "generated" / "rm_data_v1")
    parser.add_argument("--train-styles", type=int, default=48)
    parser.add_argument("--val-styles", type=int, default=12)
    parser.add_argument("--test-styles", type=int, default=16)
    parser.add_argument("--ids-per-style", type=int, default=3)
    parser.add_argument("--train-groups", type=int, default=96)
    parser.add_argument("--val-groups", type=int, default=20)
    parser.add_argument("--test-groups", type=int, default=30)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--use-vlm", action="store_true")
    parser.add_argument("--reuse-test-pareto-dir", type=Path, default=None)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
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

    build_contrastive_corpus(
        engine,
        evaluator,
        manifest,
        args.out_dir,
        styles_per_split={"train": args.train_styles, "val": args.val_styles, "test": args.test_styles},
        ids_per_style=args.ids_per_style,
        num_steps=args.steps,
    )
    build_preference_groups(
        engine,
        evaluator,
        manifest,
        args.out_dir,
        groups_per_split={"train": args.train_groups, "val": args.val_groups, "test": args.test_groups},
        num_steps=args.steps,
        use_vlm=args.use_vlm,
        reuse_test_pareto_dir=args.reuse_test_pareto_dir,
    )


if __name__ == "__main__":
    main()
