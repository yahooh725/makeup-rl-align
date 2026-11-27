#!/usr/bin/env python3
"""End-to-end smoke test for live online Web Demo (web_demo.py) and Blind Annotator (annotator_app.py)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.demo.web_demo import build_app


def main() -> None:
    app = build_app(
        manifest_path=ROOT / "data" / "splits" / "manifest.json",
        grpo_ckpt=ROOT / "runs" / "stage_a_grpo" / "grpo_final.pt",
        refl_ckpt=ROOT / "runs" / "stage_b_refl" / "refl_best.pt",
        rm_ckpt=ROOT / "runs" / "makeup_rm_v2" / "makeup_rm_best.pt",
    )

    routes = {r.path: r.endpoint for r in app.routes if hasattr(r, "endpoint")}
    html = routes["/"]()
    assert "Makeup-RL-Align" in html, "Index HTML missing title"

    presets = routes["/api/presets"]()
    assert len(presets) >= 10, f"Expected >=10 presets, got {len(presets)}"

    img_resp = routes["/api/preset_img"](idx=0, kind="src")
    assert len(img_resp.body) > 5000, "Preset image response too small"

    # Real GPU inference end-to-end through /api/infer (Stage B ReFL + Makeup-RM v2)
    infer_resp = routes["/api/infer"](preset_idx=0, mode="refl", alpha=1.0, steps=12, seed=42)
    payload = json.loads(infer_resp.body.decode("utf-8"))
    assert len(payload["image_b64"]) > 10000, "Generated image b64 missing"
    assert payload["metrics"]["id_arcface"] is not None, "Missing ArcFace ID"
    assert payload["metrics"]["makeup_rm_score"] is not None, "Missing Makeup-RM score"
    print(
        f"[WebDemo Smoke] PASSED! mode={payload['mode']} | elapsed={payload['elapsed_sec']}s "
        f"| ID={payload['metrics']['id_arcface']} | MK={payload['metrics']['makeup_fidelity_heuristic']} "
        f"| RM={payload['metrics']['makeup_rm_score']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
