#!/usr/bin/env python3
"""Fast parallel resumable downloader for qihoo360/FLUX-Makeup (HF mirror) and FLUX.1-Kontext-dev (ModelScope direct)."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_DIR = ROOT / "weights"

FLUX_MAKEUP_FILES = [
    "checkpoint.pt",
    "79999_iter.pth",
]

FLUX_KONTEXT_FILES = [
    "model_index.json",
    "scheduler/scheduler_config.json",
    "text_encoder/config.json",
    "text_encoder/model.safetensors",
    "text_encoder_2/config.json",
    "text_encoder_2/model.safetensors.index.json",
    "text_encoder_2/model-00001-of-00002.safetensors",
    "text_encoder_2/model-00002-of-00002.safetensors",
    "tokenizer/merges.txt",
    "tokenizer/special_tokens_map.json",
    "tokenizer/tokenizer_config.json",
    "tokenizer/vocab.json",
    "tokenizer_2/special_tokens_map.json",
    "tokenizer_2/spiece.model",
    "tokenizer_2/tokenizer.json",
    "tokenizer_2/tokenizer_config.json",
    "transformer/config.json",
    "transformer/diffusion_pytorch_model.safetensors.index.json",
    "transformer/diffusion_pytorch_model-00001-of-00003.safetensors",
    "transformer/diffusion_pytorch_model-00002-of-00003.safetensors",
    "transformer/diffusion_pytorch_model-00003-of-00003.safetensors",
    "vae/config.json",
    "vae/diffusion_pytorch_model.safetensors",
]

# Direct opener bypassing localhost proxy for fast Chinese CDNs (modelscope.cn / hf-mirror.com)
DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def download_file(
    url: str,
    dst: Path,
    expected_size: int | None = None,
    direct: bool = True,
    chunk_size: int = 4 * 1024 * 1024,
) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_suffix(dst.suffix + ".part")

    if dst.exists() and (expected_size is None or dst.stat().st_size == expected_size):
        print(f"[SKIP] {dst.relative_to(WEIGHTS_DIR)} ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)
        return

    opener = DIRECT_OPENER if direct else urllib.request.build_opener()
    for attempt in range(6):
        try:
            existing = part.stat().st_size if part.exists() else 0
            if expected_size is not None and existing == expected_size:
                part.rename(dst)
                print(f"[DONE] {dst.relative_to(WEIGHTS_DIR)} ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)
                return
            if expected_size is not None and existing > expected_size:
                part.unlink()
                existing = 0

            headers = {"User-Agent": "makeup-rl-align-downloader/2.0"}
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"

            req = urllib.request.Request(url, headers=headers)
            with opener.open(req, timeout=60) as resp:
                status = resp.status
                content_len = resp.headers.get("Content-Length")
                total = (
                    int(content_len) + existing
                    if (content_len and status == 206)
                    else (int(content_len) if content_len else expected_size)
                )
                mode = "ab" if status == 206 and existing > 0 else "wb"
                start_bytes = existing if mode == "ab" else 0
                downloaded = start_bytes
                t0 = time.time()
                last_log = t0

                with open(part, mode) as f:
                    while True:
                        buf = resp.read(chunk_size)
                        if not buf:
                            break
                        f.write(buf)
                        downloaded += len(buf)
                        now = time.time()
                        if now - last_log >= 15.0:
                            spd = (downloaded - start_bytes) / max(now - t0, 1e-3) / 1e6
                            pct = f"{100.0 * downloaded / total:.1f}%" if total else "?"
                            print(
                                f"[DL]   {dst.relative_to(WEIGHTS_DIR)}: {downloaded / 1e6:.1f} MB ({pct}) @ {spd:.1f} MB/s",
                                flush=True,
                            )
                            last_log = now

            if expected_size is not None and part.stat().st_size != expected_size:
                raise RuntimeError(f"Incomplete size for {dst.name}: got {part.stat().st_size}, expected {expected_size}")
            part.rename(dst)
            print(f"[DONE] {dst.relative_to(WEIGHTS_DIR)} ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)
            return
        except Exception as e:
            print(f"[WARN] {dst.name} attempt {attempt + 1} failed: {e}", flush=True)
            if attempt == 5:
                raise
            time.sleep(3 * (attempt + 1))


def fetch_ms_sizes() -> dict[str, int]:
    url = "https://modelscope.cn/api/v1/models/black-forest-labs/FLUX.1-Kontext-dev/repo/files?Recursive=True"
    with DIRECT_OPENER.open(url, timeout=30) as r:
        data = json.loads(r.read().decode("utf-8"))
    return {x["Path"]: int(x["Size"]) for x in data["Data"]["Files"] if x.get("Type") == "blob"}


def fetch_hf_makeup_sizes() -> dict[str, int]:
    url = "https://hf-mirror.com/api/models/qihoo360/FLUX-Makeup/tree/main?recursive=true"
    with DIRECT_OPENER.open(url, timeout=30) as r:
        data = json.loads(r.read().decode("utf-8"))
    return {x["path"]: int(x["size"]) for x in data if x.get("type") == "file"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["all", "flux-makeup", "flux-kontext"], default="all")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    if args.only in ("all", "flux-makeup"):
        print("=== Checking qihoo360/FLUX-Makeup ===", flush=True)
        sizes = fetch_hf_makeup_sizes()
        fm_dir = WEIGHTS_DIR / "FLUX-Makeup"
        for rel in FLUX_MAKEUP_FILES:
            url = f"https://hf-mirror.com/qihoo360/FLUX-Makeup/resolve/main/{rel}"
            download_file(url, fm_dir / rel, expected_size=sizes.get(rel), direct=True)

    if args.only in ("all", "flux-kontext"):
        print(f"=== Downloading FLUX.1-Kontext-dev (ModelScope direct, {args.workers} parallel workers) ===", flush=True)
        sizes = fetch_ms_sizes()
        fk_dir = WEIGHTS_DIR / "FLUX.1-Kontext-dev"
        # Download small config/tokenizer files first, then parallelize large shards
        tasks = [
            (
                f"https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/resolve/master/{rel}",
                fk_dir / rel,
                sizes.get(rel),
            )
            for rel in FLUX_KONTEXT_FILES
        ]
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(download_file, url, dst, sz, True) for url, dst, sz in tasks]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()

    print("=== All requested weights downloaded and size-verified ===", flush=True)


if __name__ == "__main__":
    main()
