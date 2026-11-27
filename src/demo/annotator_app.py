#!/usr/bin/env python3
"""Lightweight 1-click FastAPI web app for blind human Gold preference annotation on 4-output groups.

Displays Source | Reference on top, and 4 shuffled blind candidates (A, B, C, D) below.
Annotator clicks Best (1st) and Worst (4th) or full 1-2-3-4 ranking in seconds -> writes JSONL.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[2]

HTML_PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>Makeup-RL-Align | 4输出盲测 Gold 标注台</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background:#121318; color:#f1f3f8; margin:0; padding:20px; }
  .top { display:flex; justify-content:space-between; align-items:center; max-width:1360px; margin:0 auto 16px; }
  .badge { background:#232635; padding:6px 12px; border-radius:8px; font-size:14px; }
  .ref-row { display:flex; gap:18px; justify-content:center; margin-bottom:20px; }
  .card { background:#1b1e29; border:2px solid #2b3042; border-radius:12px; padding:10px; text-align:center; }
  .card img { width:260px; height:260px; object-fit:cover; border-radius:8px; display:block; }
  .grid { display:grid; grid-template-columns:repeat(4, 1fr); gap:14px; max-width:1360px; margin:0 auto; }
  .cand { cursor:pointer; transition:all .15s; position:relative; }
  .cand:hover { border-color:#6aa2ff; transform:translateY(-2px); }
  .cand img { width:100%; aspect-ratio:1/1; object-fit:cover; border-radius:8px; }
  .rank-pill { position:absolute; top:16px; left:16px; background:#000b; color:#fff; font-weight:700; padding:4px 10px; border-radius:999px; font-size:15px; }
  .rank-1 { border-color:#22c55e !important; box-shadow:0 0 0 2px #22c55e55; }
  .rank-2 { border-color:#38bdf8 !important; }
  .rank-3 { border-color:#f59e0b !important; }
  .rank-4 { border-color:#ef4444 !important; }
  .controls { max-width:1360px; margin:18px auto; display:flex; gap:12px; justify-content:center; }
  button { padding:10px 20px; border-radius:8px; border:none; font-size:15px; cursor:pointer; font-weight:600; }
  .btn-primary { background:#22c55e; color:#09140d; }
  .btn-sec { background:#2b3042; color:#e5e7eb; }
  .hint { text-align:center; color:#9ca3af; font-size:13px; margin-bottom:14px; }
</style>
</head>
<body>
<div class="top">
  <h2 style="margin:0">Makeup-RL-Align · 4 输出偏好组人工盲标 (Gold Test)</h2>
  <div class="badge" id="progress">加载中...</div>
</div>
<div class="hint">按综合偏好（妆容还原准确 + 源人物身份/五官保持 + 无过饱和或背景伪影）<b>依次点击 4 张候选图</b>：第 1 次点=最优(1st)，第 4 次点=最差(4th)。快捷键：R 重选，Enter 提交，S 跳过。</div>
<div class="ref-row">
  <div class="card"><div style="margin-bottom:6px;font-weight:600">源人像 Source（保身份）</div><img id="src-img"/></div>
  <div class="card"><div style="margin-bottom:6px;font-weight:600">参考妆容 Reference（迁妆容）</div><img id="ref-img"/></div>
</div>
<div class="grid" id="cand-grid"></div>
<div class="controls">
  <button class="btn-sec" onclick="resetRanks()">重置排序 (R)</button>
  <button class="btn-primary" onclick="submitGroup()">提交并下一组 (Enter)</button>
  <button class="btn-sec" onclick="skipGroup()">跳过 (S)</button>
</div>
<script>
let current = null;
let order = [];
async function loadNext() {
  const r = await fetch('/api/next');
  const d = await r.json();
  document.getElementById('progress').innerText = `已完成 ${d.done} / ${d.total} 组`;
  if (!d.item) {
    document.getElementById('cand-grid').innerHTML = '<h3 style="grid-column:span 4;text-align:center;color:#22c55e">全部 Gold 样本标注完成！</h3>';
    return;
  }
  current = d.item;
  order = [];
  document.getElementById('src-img').src = '/api/image?path=' + encodeURIComponent(current.src_path);
  document.getElementById('ref-img').src = '/api/image?path=' + encodeURIComponent(current.ref_path);
  renderCands();
}
function renderCands() {
  const grid = document.getElementById('cand-grid');
  grid.innerHTML = '';
  const labels = ['A', 'B', 'C', 'D'];
  current.shuffled.forEach((c, idx) => {
    const pos = order.indexOf(c.cand_id);
    const cls = pos >= 0 ? `card cand rank-${pos+1}` : 'card cand';
    const badge = pos >= 0 ? `#${pos+1}` : labels[idx];
    const div = document.createElement('div');
    div.className = cls;
    div.onclick = () => togglePick(c.cand_id);
    div.innerHTML = `<div class="rank-pill">${badge}</div><img src="/api/image?path=${encodeURIComponent(c.gen_path)}"/><div style="margin-top:6px;color:#9ca3af">候选 ${labels[idx]}</div>`;
    grid.appendChild(div);
  });
}
function togglePick(cid) {
  const idx = order.indexOf(cid);
  if (idx >= 0) order.splice(idx, 1);
  else order.push(cid);
  renderCands();
}
function resetRanks() { order = []; renderCands(); }
async function submitGroup() {
  if (!current || order.length !== current.shuffled.length) { alert('请依次点完 4 张图排出 1→4 顺序'); return; }
  await fetch('/api/submit', {
    method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({group_id: current.group_id, ranked_cand_ids: order})
  });
  loadNext();
}
function skipGroup() { loadNext(); }
document.addEventListener('keydown', e => {
  if (e.key === 'r' || e.key === 'R') resetRanks();
  if (e.key === 'Enter') submitGroup();
  if (e.key === 's' || e.key === 'S') skipGroup();
});
loadNext();
</script>
</body></html>
"""


class SubmitReq(BaseModel):
    group_id: str
    ranked_cand_ids: List[str]


def create_app(groups_json: Path, out_jsonl: Path) -> FastAPI:
    app = FastAPI()
    groups = json.loads(groups_json.read_text(encoding="utf-8"))
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    def _done_ids() -> set[str]:
        if not out_jsonl.exists():
            return set()
        ids = set()
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                ids.add(json.loads(line)["group_id"])
        return ids

    @app.get("/", response_class=HTMLResponse)
    def index():
        return HTML_PAGE

    @app.get("/api/image")
    def get_image(path: str):
        p = Path(path).resolve()
        if not p.exists():
            raise HTTPException(status_code=404, detail="Image not found")
        return FileResponse(str(p))

    @app.get("/api/next")
    def get_next():
        done = _done_ids()
        for g in groups:
            if g["group_id"] not in done:
                rng = random.Random(hash(g["group_id"]) & 0xFFFFFFFF)
                shuffled = list(g["candidates"])
                rng.shuffle(shuffled)
                return {
                    "done": len(done),
                    "total": len(groups),
                    "item": {
                        "group_id": g["group_id"],
                        "src_path": g["src_path"],
                        "ref_path": g["ref_path"],
                        "shuffled": [{"cand_id": c["cand_id"], "gen_path": c["gen_path"]} for c in shuffled],
                    },
                }
        return {"done": len(done), "total": len(groups), "item": None}

    @app.post("/api/submit")
    def submit(req: SubmitReq):
        rec = {"group_id": req.group_id, "ranked_cand_ids": req.ranked_cand_ids}
        with open(out_jsonl, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return {"ok": True}

    return app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--groups-json", type=Path, required=True)
    parser.add_argument("--out-jsonl", type=Path, default=ROOT / "data" / "annotations" / "gold_human_ranks.jsonl")
    parser.add_argument("--port", type=int, default=8790)
    args = parser.parse_args()
    app = create_app(args.groups_json, args.out_jsonl)
    uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
