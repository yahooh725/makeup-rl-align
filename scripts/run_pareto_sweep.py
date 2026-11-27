#!/usr/bin/env python3
"""Phase 2 & Unified Evaluator: Run alpha-sweep Pareto baseline (and optionally compare GRPO & ReFL checkpoints)
on strictly held-out val or test pairs, saving per-sample metrics, visual grids, and Pareto plots."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw

from src.backbone.face_parser import FaceParser
from src.backbone.flux_makeup_engine import FluxMakeupEngine
from src.metrics.evaluator import MakeupEvaluator
from src.reward.makeup_rm import MakeupContrastiveEncoder, MakeupRewardModel


def make_strip(items: list[tuple[str, Image.Image]], tile: int = 320) -> Image.Image:
    hdr = 32
    canvas = Image.new("RGB", (tile * len(items), tile + hdr), (20, 22, 28))
    draw = ImageDraw.Draw(canvas)
    for i, (label, im) in enumerate(items):
        canvas.paste(im.convert("RGB").resize((tile, tile), Image.BICUBIC), (i * tile, hdr))
        draw.text((i * tile + 8, 8), label, fill=(242, 245, 250))
    return canvas


def plot_pareto(summary_points: List[dict], out_png: Path, title: str = "ID Preservation vs Makeup Fidelity Pareto") -> None:
    has_rm = any(p.get("makeup_rm_score") is not None for p in summary_points)
    ncols = 2 if has_rm else 1
    fig, axes = plt.subplots(1, ncols, figsize=(7.2 * ncols, 5.2), dpi=160)
    if ncols == 1:
        axes = [axes]

    specs = [("makeup_fidelity_heuristic", "Region-Aware Makeup Fidelity (Lab, higher ↑)")]
    if has_rm:
        specs.append(("makeup_rm_score", "Learned Makeup-RM v2 Preference Score (higher ↑)"))

    base_pts = sorted([p for p in summary_points if p["method"] == "baseline_sweep"], key=lambda x: x["alpha"])
    palette = {"grpo": ("#f59e0b", "s"), "grpo_mk": ("#ef4444", "D"), "refl": ("#10b981", "*")}

    for ax, (x_key, x_label) in zip(axes, specs):
        if base_pts:
            xs = [p[x_key] for p in base_pts]
            ys = [p["id_arcface"] for p in base_pts]
            ax.plot(xs, ys, "-o", color="#4f8ef7", linewidth=2.2, markersize=7, label="FLUX-Makeup Baseline (α sweep)")
            for p in base_pts:
                ax.annotate(
                    f"α={p['alpha']:g}",
                    (p[x_key], p["id_arcface"]),
                    textcoords="offset points",
                    xytext=(6, 4),
                    fontsize=8.5,
                    color="#2b5bb5",
                )

        for p in summary_points:
            if p["method"] == "baseline_sweep":
                continue
            color, marker = palette.get(p["method"], ("#ef4444", "D"))
            ms = 16 if marker == "*" else 9
            ax.scatter([p[x_key]], [p["id_arcface"]], color=color, marker=marker, s=ms * 12, zorder=6, label=p["label"])
            offset = (8, 6) if p["method"] == "refl" else (8, -12)
            ax.annotate(
                p["label"],
                (p[x_key], p["id_arcface"]),
                textcoords="offset points",
                xytext=offset,
                fontsize=8.5,
                fontweight="bold",
                color=color,
            )

        ax.set_xlabel(x_label, fontsize=10.5)
        ax.set_ylabel("Identity Preservation — ArcFace Cosine (higher ↑)", fontsize=10.5)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="lower left", fontsize=8.5)

    fig.suptitle(title, fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png)
    plt.close(fig)


@torch.no_grad()
def score_rm_optional(
    rm_model: Optional[MakeupRewardModel],
    face_parser: FaceParser,
    gen_pil: Image.Image,
    ref_pil: Image.Image,
    device: torch.device,
) -> Optional[float]:
    if rm_model is None:
        return None
    g_im = gen_pil.convert("RGB").resize((224, 224), Image.BICUBIC)
    r_im = ref_pil.convert("RGB").resize((224, 224), Image.BICUBIC)
    gt = torch.from_numpy(np.array(g_im, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
    rt = torch.from_numpy(np.array(r_im, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
    gm = {k: v.to(device) for k, v in FaceParser.masks_to_tensor(FaceParser.extract_region_masks(face_parser.parse(g_im))).items()}
    rm = {k: v.to(device) for k, v in FaceParser.masks_to_tensor(FaceParser.extract_region_masks(face_parser.parse(r_im))).items()}
    return float(rm_model(gt, gm, rt, rm).item())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=ROOT / "data" / "splits" / "manifest.json")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--max-pairs", type=int, default=20)
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.05, 0.15, 0.35, 0.7, 1.0, 1.6, 2.5])
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grpo-ckpt", type=Path, default=None)
    parser.add_argument("--grpo-mk-ckpt", type=Path, default=None)
    parser.add_argument("--refl-ckpt", type=Path, default=None)
    parser.add_argument("--rm-ckpt", type=Path, default=None)
    parser.add_argument("--reuse-baseline-dir", type=Path, default=None, help="Reuse already-generated baseline sweep images & metrics")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "pareto_eval")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    img_out = args.out_dir / "images"
    img_out.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    pairs = manifest["pairs"][args.split][: args.max_pairs]

    engine = FluxMakeupEngine(
        flux_kontext_dir=ROOT / "weights" / "FLUX.1-Kontext-dev",
        flux_makeup_dir=ROOT / "weights" / "FLUX-Makeup",
        prompt_cache_path=ROOT / "data" / "cache" / "prompt_makeup_embeds.pt",
        dit_device="cuda:0",
        aux_device="cuda:1",
        quantization="nf4",
    )
    evaluator = MakeupEvaluator(engine.face_parser, device="cuda:1", use_insightface=True)

    rm_model = None
    if args.rm_ckpt and args.rm_ckpt.exists():
        payload = torch.load(str(args.rm_ckpt), map_location="cuda:1", weights_only=False)
        enc = MakeupContrastiveEncoder(backbone_name=payload["backbone_name"]).to("cuda:1")
        rm_model = MakeupRewardModel(enc, compact_head=bool(payload.get("compact_head", False))).to("cuda:1")
        rm_model.load_state_dict(payload["state_dict"])
        rm_model.eval()
        print(f"[ParetoEval] Loaded Makeup-RM from {args.rm_ckpt}", flush=True)

    # Pre-encode conditions once per pair for fast multi-alpha & multi-ckpt sweeps
    eval_jobs = [{"method": "baseline_sweep", "label": f"Baseline α={a:g}", "alpha": a, "ckpt": None} for a in args.alphas]
    if args.grpo_ckpt and args.grpo_ckpt.exists():
        eval_jobs.append({"method": "grpo", "label": "Stage A: GRPO-Balanced (α=1.0)", "alpha": 1.0, "ckpt": args.grpo_ckpt})
    if args.grpo_mk_ckpt and args.grpo_mk_ckpt.exists():
        eval_jobs.append({"method": "grpo_mk", "label": "Stage A: GRPO-Makeup (α=1.0)", "alpha": 1.0, "ckpt": args.grpo_mk_ckpt})
    if args.refl_ckpt and args.refl_ckpt.exists():
        eval_jobs.append({"method": "refl", "label": "Stage B: ReFL (α=1.0)", "alpha": 1.0, "ckpt": args.refl_ckpt})

    all_rows = []
    summary_points = []
    vis_cache: Dict[str, List[tuple[str, Image.Image]]] = {}

    # Pre-encode source/reference conditions once per pair across all baseline alphas & checkpoints
    cond_cache: Dict[str, Dict[str, torch.Tensor]] = {}
    pil_cache: Dict[str, tuple[Image.Image, Image.Image]] = {}
    for pair in pairs:
        src_pil = Image.open(pair["src_path"]).convert("RGB")
        ref_pil = Image.open(pair["ref_path"]).convert("RGB")
        pil_cache[pair["pair_id"]] = (src_pil, ref_pil)
        cond_cache[pair["pair_id"]] = engine.encode_conditions(src_pil, ref_pil, height=512, width=512)

    # Fast batched baseline alpha sweep OR reuse existing baseline sweep directory
    if engine.post_lora_attached:
        engine.set_post_lora_scale(0.0)
    baseline_rows_by_alpha: Dict[float, List[dict]] = {a: [] for a in args.alphas}
    t_base_start = time.time()

    if args.reuse_baseline_dir and (args.reuse_baseline_dir / "per_sample.json").exists():
        print(f"[ParetoEval] Reusing baseline images & metrics from {args.reuse_baseline_dir}", flush=True)
        prev_rows = json.loads((args.reuse_baseline_dir / "per_sample.json").read_text(encoding="utf-8"))
        valid_pids = {p["pair_id"] for p in pairs}
        vis_pids = {p["pair_id"] for p in pairs[:6]}
        for r in prev_rows:
            if r.get("method") != "baseline_sweep" or r.get("pair_id") not in valid_pids:
                continue
            alpha = float(r["alpha"])
            if alpha not in baseline_rows_by_alpha:
                continue
            row = dict(r)
            pid = row["pair_id"]
            src_pil, ref_pil = pil_cache[pid]
            gen = Image.open(row["gen_path"]).convert("RGB")
            if rm_model is not None and row.get("makeup_rm_score") is None:
                row["makeup_rm_score"] = round(
                    float(score_rm_optional(rm_model, engine.face_parser, gen, ref_pil, torch.device("cuda:1"))), 5
                )
            baseline_rows_by_alpha[alpha].append(row)
            all_rows.append(row)
            if pid in vis_pids:
                if pid not in vis_cache:
                    vis_cache[pid] = [("Source", src_pil), ("Reference", ref_pil)]
                if alpha in (0.35, 1.0, 2.5):
                    id_s = "nan" if row.get("id_arcface") is None else f"{row['id_arcface']:.2f}"
                    mk_s = "nan" if row.get("makeup_fidelity_heuristic") is None else f"{row['makeup_fidelity_heuristic']:.2f}"
                    vis_cache[pid].append((f"Base a={alpha:g} | ID={id_s} MK={mk_s}", gen))
    else:
        for idx, pair in enumerate(pairs):
            pid = pair["pair_id"]
            src_pil, ref_pil = pil_cache[pid]
            cond = cond_cache[pid]
            gens = engine.infer_batch_alphas(
                src_pil,
                ref_pil,
                alphas=args.alphas,
                ref_strength_mode="attn_bias",
                height=512,
                width=512,
                num_inference_steps=args.steps,
                guidance_scale=2.5,
                seeds=[42 + idx] * len(args.alphas),
                cond=cond,
                max_batch_size=args.batch_size,
            )
            for alpha, gen in zip(args.alphas, gens):
                label = f"Baseline α={alpha:g}"
                m = evaluator.evaluate_single(src_pil, ref_pil, gen, eval_size=512)
                rm_score = score_rm_optional(rm_model, engine.face_parser, gen, ref_pil, torch.device("cuda:1"))
                if rm_score is not None:
                    m["makeup_rm_score"] = rm_score
                tag = f"baseline_sweep_a{alpha:.2f}".replace(".", "p")
                save_p = img_out / tag / f"{pid}.jpg"
                save_p.parent.mkdir(parents=True, exist_ok=True)
                gen.save(save_p, quality=92)
                row = {
                    "pair_id": pid,
                    "method": "baseline_sweep",
                    "label": label,
                    "alpha": alpha,
                    "gen_path": str(save_p),
                    "src_path": pair["src_path"],
                    "ref_path": pair["ref_path"],
                    **{k: (None if np.isnan(v) else round(float(v), 5)) for k, v in m.items()},
                }
                baseline_rows_by_alpha[alpha].append(row)
                all_rows.append(row)
                if idx < 6:
                    if pid not in vis_cache:
                        vis_cache[pid] = [("Source", src_pil), ("Reference", ref_pil)]
                    vis_cache[pid].append(
                        (f"a={alpha:g} | ID={m['id_arcface']:.2f} MK={m['makeup_fidelity_heuristic']:.2f}", gen)
                    )
            if (idx + 1) % 5 == 0 or (idx + 1) == len(pairs):
                print(f"[ParetoEval] Baseline batched sweep: {idx+1}/{len(pairs)} pairs done ({time.time() - t_base_start:.1f}s)", flush=True)

    keys = [
        "id_arcface",
        "id_ref_leakage",
        "geom_lmk_nme",
        "bg_l1",
        "bg_psnr",
        "bg_lpips",
        "makeup_hist_sim",
        "makeup_mean_sim",
        "makeup_delta_align",
        "makeup_fidelity_heuristic",
        "sat_overshoot",
        "skin_sharpness_ratio",
    ]
    if rm_model is not None:
        keys.append("makeup_rm_score")

    def _summarize(method: str, label: str, alpha: float, job_rows: List[dict], elapsed: float) -> dict:
        agg = {"method": method, "label": label, "alpha": alpha, "n_pairs": len(job_rows), "elapsed_sec": round(elapsed, 1)}
        for k in keys:
            vals = [r[k] for r in job_rows if r.get(k) is not None]
            agg[k] = round(float(np.mean(vals)), 4) if vals else None
        print(
            f"[ParetoEval] {label:24s} | ID={agg['id_arcface']:.4f} | RefLeak={agg['id_ref_leakage']:.4f} "
            f"| MK={agg['makeup_fidelity_heuristic']:.4f} | BgL1={agg['bg_l1']:.4f} | SatOv={agg['sat_overshoot']:.4f}"
            + (f" | RM={agg['makeup_rm_score']:.3f}" if "makeup_rm_score" in agg else ""),
            flush=True,
        )
        return agg

    base_total_sec = time.time() - t_base_start
    for alpha in args.alphas:
        label = f"Baseline α={alpha:g}"
        summary_points.append(_summarize("baseline_sweep", label, alpha, baseline_rows_by_alpha[alpha], base_total_sec / len(args.alphas)))

    # Post-trained checkpoints (GRPO / ReFL) evaluated at alpha=1.0
    post_jobs = [j for j in eval_jobs if j["ckpt"] is not None]
    for job in post_jobs:
        t0 = time.time()
        engine.load_post_lora(job["ckpt"])
        engine.set_post_lora_scale(1.0)
        job_rows = []
        for idx, pair in enumerate(pairs):
            pid = pair["pair_id"]
            src_pil, ref_pil = pil_cache[pid]
            gen = engine.infer(
                src_pil,
                ref_pil,
                ref_strength=job["alpha"],
                ref_strength_mode="attn_bias",
                height=512,
                width=512,
                num_inference_steps=args.steps,
                guidance_scale=2.5,
                seed=42 + idx,
                cond=cond_cache[pid],
            )
            m = evaluator.evaluate_single(src_pil, ref_pil, gen, eval_size=512)
            rm_score = score_rm_optional(rm_model, engine.face_parser, gen, ref_pil, torch.device("cuda:1"))
            if rm_score is not None:
                m["makeup_rm_score"] = rm_score

            tag = f"{job['method']}_a{job['alpha']:.2f}".replace(".", "p")
            save_p = img_out / tag / f"{pid}.jpg"
            save_p.parent.mkdir(parents=True, exist_ok=True)
            gen.save(save_p, quality=92)

            row = {
                "pair_id": pid,
                "method": job["method"],
                "label": job["label"],
                "alpha": job["alpha"],
                "gen_path": str(save_p),
                "src_path": pair["src_path"],
                "ref_path": pair["ref_path"],
                **{k: (None if np.isnan(v) else round(float(v), 5)) for k, v in m.items()},
            }
            job_rows.append(row)
            all_rows.append(row)

            if idx < 6:
                short_lbl = job["label"].replace("α=", "a=").replace("Stage A: ", "").replace("Stage B: ", "")
                vis_cache[pid].append(
                    (f"{short_lbl} | ID={m['id_arcface']:.2f} MK={m['makeup_fidelity_heuristic']:.2f}", gen)
                )
        summary_points.append(_summarize(job["method"], job["label"], job["alpha"], job_rows, time.time() - t0))

    for pid, tiles in vis_cache.items():
        strip = make_strip(tiles, tile=300)
        strip.save(args.out_dir / f"strip_{pid}.jpg", quality=92)

    plot_pareto(summary_points, args.out_dir / "pareto_frontier.png", title=f"Makeup Transfer Pareto Frontier ({args.split}, N={len(pairs)})")
    (args.out_dir / "summary.json").write_text(json.dumps(summary_points, indent=2), encoding="utf-8")
    (args.out_dir / "per_sample.json").write_text(json.dumps(all_rows, indent=2), encoding="utf-8")
    print(f"[ParetoEval] Complete! Saved summary & plot -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
