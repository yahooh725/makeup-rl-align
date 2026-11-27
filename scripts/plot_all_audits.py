#!/usr/bin/env python3
"""Generate publication-grade visual audit plots from real Stage B1/B2 RM & Stage A/B3 training logs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def plot_rm_audit(rm_v2_report: Path, rm_v1_report: Path, out_png: Path) -> None:
    r2 = json.loads(rm_v2_report.read_text(encoding="utf-8"))
    r1 = json.loads(rm_v1_report.read_text(encoding="utf-8")) if rm_v1_report.exists() else None

    b1_mk = r2["stage_b1_disentanglement_eval"]["makeup_encoder"]
    b1_cl = r2["stage_b1_disentanglement_eval"]["raw_clip_baseline"]
    tsne_pts = r2["stage_b1_disentanglement_eval"].get("tsne_points", [])

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), dpi=160)

    # Panel 1: Stage B1 Disentanglement Cosine Comparison
    ax = axes[0]
    cats = ["Same-Makeup\nDiff-ID (↑)", "Same-ID\nDiff-Makeup (↓)", "Disentangle\nMargin (↑)", "Disentangle\nAcc (↑)"]
    cl_vals = [
        b1_cl["same_makeup_diff_id_sim"],
        b1_cl["same_id_diff_makeup_sim"],
        b1_cl["disentanglement_margin"],
        b1_cl["disentanglement_acc"],
    ]
    mk_vals = [
        b1_mk["same_makeup_diff_id_sim"],
        b1_mk["same_id_diff_makeup_sim"],
        b1_mk["disentanglement_margin"],
        b1_mk["disentanglement_acc"],
    ]
    x = np.arange(len(cats))
    w = 0.36
    bars1 = ax.bar(x - w / 2, cl_vals, w, label="Raw CLIP ViT-B/32", color="#64748b", alpha=0.88)
    bars2 = ax.bar(x + w / 2, mk_vals, w, label="Contrastive Makeup Enc (B1)", color="#10b981", alpha=0.92)
    ax.axhline(0.0, color="#334155", linewidth=0.8)
    for b in list(bars1) + list(bars2):
        h = b.get_height()
        va = "bottom" if h >= 0 else "top"
        dy = 0.02 if h >= 0 else -0.03
        ax.text(b.get_x() + b.get_width() / 2, h + dy, f"{h:.2f}", ha="center", va=va, fontsize=8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.5)
    ax.set_ylim(-0.38, 1.05)
    ax.set_title("Stage B1: ID-Makeup Disentanglement (Test N=54)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel 2: Stage B1 t-SNE colored by unseen makeup style_id
    ax = axes[1]
    if tsne_pts:
        styles = sorted({p["style_id"] for p in tsne_pts})
        cmap = plt.get_cmap("tab10")
        for s_idx, sid in enumerate(styles):
            pts = [p for p in tsne_pts if p["style_id"] == sid]
            ax.scatter(
                [p["x"] for p in pts],
                [p["y"] for p in pts],
                color=cmap(s_idx % 10),
                s=46,
                alpha=0.88,
                edgecolors="white",
                linewidths=0.5,
                label=sid,
            )
        ax.legend(fontsize=7, ncol=2, loc="best", framealpha=0.8, title="Unseen Style ID", title_fontsize=7.5)
    ax.set_title("Stage B1: Cross-ID Makeup Embedding t-SNE (Test)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("t-SNE Dim 1", fontsize=9)
    ax.set_ylabel("t-SNE Dim 2", fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.3)

    # Panel 3: Stage B2 Pairwise Ranking Accuracy (Val Consensus vs Unseen Test)
    ax = axes[2]
    b2_val = max(r2["stage_b2_pairwise_history"], key=lambda e: e["val"]["makeup_rm_pairwise_acc"])["val"]
    b2_test = r2["stage_b2_test_eval"]
    v1_val = max(r1["stage_b2_pairwise_history"], key=lambda e: e["val"]["makeup_rm_pairwise_acc"])["val"] if r1 else None
    v1_test = r1["stage_b2_test_eval"] if r1 else None

    labels = ["Raw CLIP", "B1 Cosine", "Lab Heur.", "RM v1\n(528d)", "RM v2\n(Compact)"]
    val_accs = [
        b2_val["raw_clip_pairwise_acc"] * 100,
        b2_val["contrastive_cos_pairwise_acc"] * 100,
        b2_val["region_lab_heuristic_acc"] * 100,
        (v1_val["makeup_rm_pairwise_acc"] * 100) if v1_val else 0.0,
        b2_val["makeup_rm_pairwise_acc"] * 100,
    ]
    test_accs = [
        b2_test["raw_clip_pairwise_acc"] * 100,
        b2_test["contrastive_cos_pairwise_acc"] * 100,
        b2_test["region_lab_heuristic_acc"] * 100,
        (v1_test["makeup_rm_pairwise_acc"] * 100) if v1_test else 0.0,
        b2_test["makeup_rm_pairwise_acc"] * 100,
    ]
    x2 = np.arange(len(labels))
    b_v = ax.bar(x2 - 0.19, val_accs, 0.36, label="Val (Qwen3-VL Consensus, N=52)", color="#3b82f6", alpha=0.9)
    b_t = ax.bar(x2 + 0.19, test_accs, 0.36, label="Test (Held-out IDs, N=82)", color="#10b981", alpha=0.9)
    for b in list(b_v) + list(b_t):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.9, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x2)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(45, 98)
    ax.set_ylabel("Pairwise Ranking Accuracy (%)", fontsize=9)
    ax.set_title("Stage B2: 4-Output Pairwise Ranking Ablation", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.8, loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png)
    plt.close(fig)
    print(f"[Plot] Saved RM audit plot -> {out_png}", flush=True)


def plot_training_dynamics(grpo_log: Path, refl_log: Path, out_png: Path) -> None:
    g_hist = json.loads(grpo_log.read_text(encoding="utf-8"))
    r_hist = json.loads(refl_log.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6), dpi=160)

    # Left: Stage A GRPO training curve
    ax = axes[0]
    steps = [x["step"] for x in g_hist]
    rewards = [x["reward_mean"] for x in g_hist]
    gnorms = [x["grad_norm"] for x in g_hist]
    ax.plot(steps, rewards, "-o", color="#f59e0b", markersize=4, linewidth=1.8, label="Group Mean Scalar Reward")
    ax.set_xlabel("GRPO Update Step", fontsize=9.5)
    ax.set_ylabel("Heuristic Group Reward", fontsize=9.5, color="#b45309")
    ax.set_title("Stage A: Reference-Perturbed Flow-GRPO Dynamics", fontsize=10.5, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax2 = ax.twinx()
    ax2.bar(steps, gnorms, width=0.55, alpha=0.25, color="#6366f1", label="Post-LoRA Grad Norm")
    ax2.set_ylabel("Grad Norm", fontsize=9.5, color="#4f46e5")
    lines1, l1 = ax.get_legend_handles_labels()
    lines2, l2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, l1 + l2, loc="lower right", fontsize=8)

    # Right: Stage B3 ReFL training curve (moving average + val RM progression)
    ax = axes[1]
    upds = [x["update"] for x in r_hist]
    rmk = [x["r_makeup"] for x in r_hist]
    rid = [x["r_id"] for x in r_hist]
    # 5-step moving average for clarity
    def _ma(arr, k=5):
        out = []
        for i in range(len(arr)):
            s = max(0, i - k + 1)
            out.append(float(np.mean(arr[s : i + 1])))
        return out

    ax.plot(upds, rmk, alpha=0.25, color="#10b981", linewidth=1.0)
    ax.plot(upds, _ma(rmk), "-o", markersize=3, color="#10b981", linewidth=2.0, label="Makeup-RM Score (5-step MA)")
    ax.plot(upds, _ma(rid), "-s", markersize=3, color="#3b82f6", linewidth=2.0, label="Differentiable ID Cos (5-step MA)")
    val_pts = [(x["update"], x["val_summary"]["makeup_rm_score"]) for x in r_hist if "val_summary" in x]
    if val_pts:
        ax.scatter([p[0] for p in val_pts], [p[1] for p in val_pts], color="#ef4444", marker="*", s=150, zorder=6, label="Val Makeup-RM (N=10)")
        for u, v in val_pts:
            ax.annotate(f"Val RM={v:.2f}", (u, v), textcoords="offset points", xytext=(-38, 8), fontsize=8.5, fontweight="bold", color="#dc2626")
    ax.set_xlabel("ReFL Gradient-Accumulated Update (4 pairs/upd)", fontsize=9.5)
    ax.set_ylabel("Reward Signal", fontsize=9.5)
    ax.set_title("Stage B3: Multi-Reward Differentiable ReFL Dynamics", fontsize=10.5, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8)

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png)
    plt.close(fig)
    print(f"[Plot] Saved training dynamics plot -> {out_png}", flush=True)


if __name__ == "__main__":
    plot_rm_audit(
        ROOT / "runs" / "makeup_rm_v2" / "makeup_rm_report.json",
        ROOT / "runs" / "makeup_rm_v1" / "makeup_rm_report.json",
        ROOT / "runs" / "makeup_rm_v2" / "rm_audit_plots.png",
    )
    plot_training_dynamics(
        ROOT / "runs" / "stage_a_grpo" / "grpo_train_log.json",
        ROOT / "runs" / "stage_b_refl" / "refl_train_log.json",
        ROOT / "runs" / "final_comparison" / "training_curves.png",
    )
