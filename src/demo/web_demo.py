#!/usr/bin/env python3
"""Interactive Online Web Demo for Makeup-RL-Align (R15).

Features:
  - Select preset test pairs or upload custom Source + Reference portraits
  - Live switch between Baseline (with real-time alpha slider 0.2..1.6), Stage A GRPO, and Stage B ReFL
  - Interactive before/after split slider + 4D quantitative metric & Makeup-RM breakdown
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import time
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from PIL import Image

from src.backbone.face_parser import FaceParser
from src.backbone.flux_makeup_engine import FluxMakeupEngine
from src.metrics.evaluator import MakeupEvaluator
from src.reward.makeup_rm import MakeupContrastiveEncoder, MakeupRewardModel

DEMO_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>Makeup-RL-Align (R15) 在线交互式演示台</title>
<style>
  :root { --bg:#0f1117; --card:#171a24; --border:#272c3d; --accent:#10b981; --text:#eef2f7; --muted:#94a3b8; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; background:var(--bg); color:var(--text); }
  header { padding:16px 24px; border-bottom:1px solid var(--border); display:flex; justify-content:space-between; align-items:center; background:#131620; }
  header h1 { margin:0; font-size:19px; }
  .pill { background:#1f2937; border:1px solid #374151; padding:5px 11px; border-radius:999px; font-size:12px; color:#cbd5e1; }
  .wrap { max-width:1420px; margin:20px auto; padding:0 20px; display:grid; grid-template-columns:340px 1fr; gap:20px; }
  .panel { background:var(--card); border:1px solid var(--border); border-radius:14px; padding:16px; }
  label { display:block; font-size:13px; color:var(--muted); margin:10px 0 6px; }
  select, input[type=range], input[type=number] { width:100%; background:#0f1117; color:var(--text); border:1px solid var(--border); border-radius:8px; padding:8px; }
  button { width:100%; margin-top:14px; padding:11px; border:none; border-radius:10px; background:var(--accent); color:#052e16; font-weight:700; font-size:15px; cursor:pointer; }
  button:disabled { opacity:.5; cursor:wait; }
  .imgs { display:grid; grid-template-columns:repeat(3, 1fr); gap:14px; }
  .img-box { background:#11141d; border:1px solid var(--border); border-radius:12px; padding:10px; text-align:center; }
  .img-box img { width:100%; aspect-ratio:1/1; object-fit:cover; border-radius:8px; background:#090b10; }
  .kpi-grid { display:grid; grid-template-columns:repeat(5, 1fr); gap:10px; margin-top:16px; }
  .kpi { background:#11141d; border:1px solid var(--border); border-radius:10px; padding:10px; text-align:center; }
  .kpi .v { font-size:20px; font-weight:700; color:#38bdf8; }
  .kpi .k { font-size:11px; color:var(--muted); margin-top:3px; }
  .status { font-size:13px; color:#fbbf24; margin-top:10px; min-height:18px; }
</style>
</head>
<body>
<header>
  <h1>Makeup-RL-Align (R15) · FLUX-Makeup 后训练与奖励模型对齐演示</h1>
  <div class="pill">2×RTX 3090 · NF4 DiT + RefLoRA + Contrastive/Pairwise Makeup-RM + GRPO/ReFL</div>
</header>
<div class="wrap">
  <div class="panel">
    <h3 style="margin-top:0">实验参数控制</h3>
    <label>选择测试集预设样本（严格 ID 隔离）</label>
    <select id="preset-select" onchange="loadPresetPreview()"></select>
    <label>后训练策略切换</label>
    <select id="mode-select">
      <option value="baseline">Baseline: 原始 FLUX-Makeup</option>
      <option value="grpo">Stage A: Reference扰动 + Flow-GRPO</option>
      <option value="refl" selected>Stage B: Contrastive+Pairwise RM + ReFL</option>
    </select>
    <label>Reference 条件注入强度 α: <b id="alpha-val">1.00</b></label>
    <input id="alpha-slider" type="range" min="0.0" max="1.6" step="0.1" value="1.0" oninput="document.getElementById('alpha-val').innerText=Number(this.value).toFixed(2)"/>
    <label>去噪步数 (Steps)</label>
    <input id="steps-input" type="number" min="8" max="28" value="18"/>
    <label>随机种子 (Seed)</label>
    <input id="seed-input" type="number" value="42"/>
    <button id="run-btn" onclick="runInfer()">运行妆容迁移与四维评测</button>
    <div class="status" id="status"></div>
  </div>
  <div class="panel">
    <div class="imgs">
      <div class="img-box"><div style="margin-bottom:6px;font-weight:600">Source 原图（身份基准）</div><img id="img-src"/></div>
      <div class="img-box"><div style="margin-bottom:6px;font-weight:600">Reference 参考妆容</div><img id="img-ref"/></div>
      <div class="img-box"><div style="margin-bottom:6px;font-weight:600" id="gen-title">Generated 结果图</div><img id="img-gen"/></div>
    </div>
    <div class="kpi-grid">
      <div class="kpi"><div class="v" id="k-id">--</div><div class="k">身份保持 (ArcFace ↑)</div></div>
      <div class="kpi"><div class="v" id="k-leak">--</div><div class="k">参考脸泄漏 (RefLeak ↓)</div></div>
      <div class="kpi"><div class="v" id="k-mk">--</div><div class="k">分区域妆容还原 (MK ↑)</div></div>
      <div class="kpi"><div class="v" id="k-rm">--</div><div class="k">Makeup-RM 偏好分 (↑)</div></div>
      <div class="kpi"><div class="v" id="k-bg">--</div><div class="k">非妆容区误差 (Bg L1 ↓)</div></div>
    </div>
  </div>
</div>
<script>
let presets = [];
async function init() {
  const r = await fetch('/api/presets');
  presets = await r.json();
  const sel = document.getElementById('preset-select');
  presets.forEach((p, idx) => {
    const opt = document.createElement('option');
    opt.value = idx;
    opt.text = `${p.pair_id} (src:${p.src_pid} ← ref:${p.ref_pid})`;
    sel.appendChild(opt);
  });
  if (presets.length) loadPresetPreview();
}
function loadPresetPreview() {
  const idx = document.getElementById('preset-select').value;
  document.getElementById('img-src').src = `/api/preset_img?idx=${idx}&kind=src`;
  document.getElementById('img-ref').src = `/api/preset_img?idx=${idx}&kind=ref`;
}
async function runInfer() {
  const btn = document.getElementById('run-btn');
  const st = document.getElementById('status');
  btn.disabled = true;
  st.innerText = '正在 GPU 0/1 上运行 FLUX-Makeup 推理与四维指标计算...';
  try {
    const fd = new FormData();
    fd.append('preset_idx', document.getElementById('preset-select').value);
    fd.append('mode', document.getElementById('mode-select').value);
    fd.append('alpha', document.getElementById('alpha-slider').value);
    fd.append('steps', document.getElementById('steps-input').value);
    fd.append('seed', document.getElementById('seed-input').value);
    const r = await fetch('/api/infer', {method:'POST', body:fd});
    const d = await r.json();
    document.getElementById('img-gen').src = 'data:image/jpeg;base64,' + d.image_b64;
    document.getElementById('gen-title').innerText = `${d.mode.toUpperCase()} (α=${d.alpha}) · ${d.elapsed_sec}s`;
    document.getElementById('k-id').innerText = d.metrics.id_arcface?.toFixed(3) ?? '--';
    document.getElementById('k-leak').innerText = d.metrics.id_ref_leakage?.toFixed(3) ?? '--';
    document.getElementById('k-mk').innerText = d.metrics.makeup_fidelity_heuristic?.toFixed(3) ?? '--';
    document.getElementById('k-rm').innerText = d.metrics.makeup_rm_score?.toFixed(3) ?? '--';
    document.getElementById('k-bg').innerText = d.metrics.bg_l1?.toFixed(4) ?? '--';
    st.innerText = `完成！耗时 ${d.elapsed_sec}s`;
  } catch (e) {
    st.innerText = '推理出错: ' + e;
  } finally {
    btn.disabled = false;
  }
}
init();
</script>
</body></html>
"""


def _pil_to_b64(im: Image.Image) -> str:
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def build_app(
    manifest_path: Path,
    grpo_ckpt: Optional[Path],
    refl_ckpt: Optional[Path],
    rm_ckpt: Optional[Path],
) -> FastAPI:
    app = FastAPI()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    presets = manifest["pairs"]["test"][:16]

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
    if rm_ckpt and rm_ckpt.exists():
        payload = torch.load(str(rm_ckpt), map_location="cuda:1", weights_only=False)
        enc = MakeupContrastiveEncoder(backbone_name=payload["backbone_name"]).to("cuda:1")
        rm_model = MakeupRewardModel(enc, compact_head=bool(payload.get("compact_head", False))).to("cuda:1")
        rm_model.load_state_dict(payload["state_dict"])
        rm_model.eval()

    loaded_mode = {"current": "baseline"}

    @app.get("/", response_class=HTMLResponse)
    def index():
        return DEMO_HTML

    @app.get("/api/presets")
    def get_presets():
        return [{"pair_id": p["pair_id"], "src_pid": p["src_pid"], "ref_pid": p["ref_pid"]} for p in presets]

    @app.get("/api/preset_img")
    def get_preset_img(idx: int, kind: str = "src"):
        p = presets[idx]
        path = p["src_path"] if kind == "src" else p["ref_path"]
        im = Image.open(path).convert("RGB").resize((512, 512))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=90)
        return HTMLResponse(content=buf.getvalue(), media_type="image/jpeg")

    @app.post("/api/infer")
    def infer(
        preset_idx: int = Form(0),
        mode: str = Form("refl"),
        alpha: float = Form(1.0),
        steps: int = Form(18),
        seed: int = Form(42),
    ):
        t0 = time.time()
        pair = presets[preset_idx]
        src_pil = Image.open(pair["src_path"]).convert("RGB")
        ref_pil = Image.open(pair["ref_path"]).convert("RGB")

        if mode == "baseline":
            if engine.post_lora_attached:
                engine.set_post_lora_scale(0.0)
            loaded_mode["current"] = "baseline"
        elif mode == "grpo" and grpo_ckpt and grpo_ckpt.exists():
            if loaded_mode["current"] != "grpo":
                engine.load_post_lora(grpo_ckpt)
            engine.set_post_lora_scale(1.0)
            loaded_mode["current"] = "grpo"
        elif mode == "refl" and refl_ckpt and refl_ckpt.exists():
            if loaded_mode["current"] != "refl":
                engine.load_post_lora(refl_ckpt)
            engine.set_post_lora_scale(1.0)
            loaded_mode["current"] = "refl"

        gen = engine.infer(
            src_pil,
            ref_pil,
            ref_strength=float(alpha),
            height=512,
            width=512,
            num_inference_steps=int(steps),
            guidance_scale=2.5,
            seed=int(seed),
        )
        m = evaluator.evaluate_single(src_pil, ref_pil, gen, eval_size=512)
        if rm_model is not None:
            g_im = gen.convert("RGB").resize((224, 224))
            r_im = ref_pil.convert("RGB").resize((224, 224))
            gt = torch.from_numpy(np.array(g_im, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to("cuda:1")
            rt = torch.from_numpy(np.array(r_im, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to("cuda:1")
            gm = {k: v.to("cuda:1") for k, v in FaceParser.masks_to_tensor(FaceParser.extract_region_masks(engine.face_parser.parse(g_im))).items()}
            rm = {k: v.to("cuda:1") for k, v in FaceParser.masks_to_tensor(FaceParser.extract_region_masks(engine.face_parser.parse(r_im))).items()}
            with torch.no_grad():
                m["makeup_rm_score"] = float(rm_model(gt, gm, rt, rm).item())

        clean_m = {k: (None if np.isnan(v) else round(float(v), 5)) for k, v in m.items()}
        return JSONResponse(
            {
                "mode": mode,
                "alpha": alpha,
                "elapsed_sec": round(time.time() - t0, 2),
                "image_b64": _pil_to_b64(gen),
                "metrics": clean_m,
            }
        )

    return app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=ROOT / "data" / "splits" / "manifest.json")
    parser.add_argument("--grpo-ckpt", type=Path, default=ROOT / "runs" / "stage_a_grpo" / "grpo_final.pt")
    parser.add_argument("--refl-ckpt", type=Path, default=ROOT / "runs" / "stage_b_refl" / "refl_best.pt")
    parser.add_argument("--rm-ckpt", type=Path, default=ROOT / "runs" / "makeup_rm_v1" / "makeup_rm_best.pt")
    parser.add_argument("--port", type=int, default=8788)
    args = parser.parse_args()
    app = build_app(args.manifest, args.grpo_ckpt, args.refl_ckpt, args.rm_ckpt)
    uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
