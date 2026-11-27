#!/usr/bin/env python3
"""Download cyberagent/FFHQ-Makeup from hf-mirror, extract 400 complete IDs (2400 images, ~120MB),
delete the 3.6GB zip to keep disk clean, and build strict ID-disjoint train/val/test splits."""

from __future__ import annotations

import argparse
import json
import re
import struct
import sys
import time
import urllib.request
import zipfile
import zlib
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.dataset_builder import build_splits

API_URL = "https://hf-mirror.com/api/datasets/cyberagent/FFHQ-Makeup/tree/main"
URL = "https://hf-mirror.com/datasets/cyberagent/FFHQ-Makeup/resolve/main/FFHQ-Makeup.zip"
ZIP_PATH = ROOT / "data" / "raw" / "FFHQ-Makeup.zip"
OUT_DIR = ROOT / "data" / "raw" / "ffhq_makeup"
MANIFEST_PATH = ROOT / "data" / "splits" / "manifest.json"


def fetch_expected_size() -> int:
    req = urllib.request.Request(API_URL, headers={"User-Agent": "makeup-rl-align/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        items = json.loads(resp.read().decode("utf-8"))
    for it in items:
        if it.get("path") == "FFHQ-Makeup.zip":
            return int(it["size"])
    raise RuntimeError("FFHQ-Makeup.zip not found in HF dataset tree")


def download_resumable(url: str, dst: Path, expected_size: int) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_suffix(".zip.part")

    # Recover truncated .zip back into .zip.part if header is valid ZIP
    if dst.exists():
        sz = dst.stat().st_size
        if sz == expected_size:
            print(f"[SKIP] {dst} already complete ({sz / 1e6:.1f} MB)", flush=True)
            return
        with open(dst, "rb") as f:
            hdr = f.read(4)
        if hdr == b"PK\x03\x04" and sz < expected_size and not part.exists():
            print(f"[RECOVER] Moving truncated zip ({sz / 1e6:.1f} MB / {expected_size / 1e6:.1f} MB) back to .part", flush=True)
            dst.rename(part)
        else:
            print(f"[CLEAN] Removing invalid zip ({sz / 1e6:.1f} MB)", flush=True)
            dst.unlink()

    for attempt in range(40):
        existing = part.stat().st_size if part.exists() else 0
        if existing == expected_size:
            part.rename(dst)
            print(f"[DONE] Downloaded {dst} ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)
            return
        if existing > expected_size:
            part.unlink()
            existing = 0

        try:
            headers = {"User-Agent": "makeup-rl-align/1.0"}
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"

            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as resp:
                status = resp.status
                mode = "ab" if status == 206 and existing > 0 else "wb"
                start_bytes = existing if mode == "ab" else 0
                dl = start_bytes
                t0 = time.time()
                last = t0
                with open(part, mode) as f:
                    while True:
                        buf = resp.read(2 * 1024 * 1024)
                        if not buf:
                            break
                        f.write(buf)
                        dl += len(buf)
                        now = time.time()
                        if now - last >= 15.0:
                            spd = (dl - start_bytes) / max(now - t0, 1e-3) / 1e6
                            pct = 100.0 * dl / expected_size
                            print(
                                f"[DL] FFHQ-Makeup.zip: {dl / 1e6:.1f} / {expected_size / 1e6:.1f} MB ({pct:.1f}%) @ {spd:.2f} MB/s",
                                flush=True,
                            )
                            last = now
        except Exception as e:
            cur = part.stat().st_size if part.exists() else 0
            print(f"[WARN] attempt {attempt + 1} interrupted at {cur / 1e6:.1f} MB: {e}", flush=True)
            time.sleep(3)
            continue

        cur = part.stat().st_size if part.exists() else 0
        if cur == expected_size:
            part.rename(dst)
            print(f"[DONE] Downloaded {dst} ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)
            return
        print(
            f"[RESUME] Stream ended early at {cur / 1e6:.1f} / {expected_size / 1e6:.1f} MB; resuming (attempt {attempt + 2})...",
            flush=True,
        )
        time.sleep(2)

    raise RuntimeError(f"Failed to complete FFHQ-Makeup.zip after 40 resume attempts (got {part.stat().st_size} / {expected_size})")


def _parse_member_name(name: str) -> tuple[str, str] | None:
    """Match both '{pid}/bare.jpg' and '{pid}_bare.jpg' (and makeup_XX) -> (pid, flat_filename)."""
    norm = name.replace("\\", "/").strip("/")
    parts = norm.split("/")
    base = parts[-1]
    parent = parts[-2] if len(parts) >= 2 else ""

    # Pattern A: 000000/bare.jpg or 000000/makeup_01.jpg (official FFHQ-Makeup.zip structure)
    if re.fullmatch(r"\d+", parent):
        m_b = re.fullmatch(r"bare\.(jpg|jpeg|png|webp)", base, re.IGNORECASE)
        if m_b:
            return parent, f"{parent}_bare.{m_b.group(1).lower()}"
        m_m = re.fullmatch(r"makeup_(\d+)\.(jpg|jpeg|png|webp)", base, re.IGNORECASE)
        if m_m:
            return parent, f"{parent}_makeup_{int(m_m.group(1)):02d}.{m_m.group(2).lower()}"

    # Pattern B: flat 000000_bare.jpg / 000000_makeup_01.jpg
    m_b2 = re.fullmatch(r"(\d+)_bare\.(jpg|jpeg|png|webp)", base, re.IGNORECASE)
    if m_b2:
        return m_b2.group(1), f"{m_b2.group(1)}_bare.{m_b2.group(2).lower()}"
    m_m2 = re.fullmatch(r"(\d+)_makeup_(\d+)\.(jpg|jpeg|png|webp)", base, re.IGNORECASE)
    if m_m2:
        return m_m2.group(1), f"{m_m2.group(1)}_makeup_{int(m_m2.group(2)):02d}.{m_m2.group(3).lower()}"
    return None


def extract_from_zip_prefix(part_path: Path, out_dir: Path, max_ids: int = 600) -> int:
    """Stream-parse complete ZIP local file headers (with strict CRC32 verification) from a partial or full zip."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sz = part_path.stat().st_size
    by_id: dict[str, list[tuple[str, int, int, int, int]]] = defaultdict(list)
    has_bare: set[str] = set()

    with open(part_path, "rb") as f:
        pos = 0
        while pos + 30 <= sz:
            f.seek(pos)
            hdr = f.read(30)
            if len(hdr) < 30 or hdr[:4] != b"PK\x03\x04":
                break
            ver, flag, comp, mt, md, crc, csize, usize, fnlen, exlen = struct.unpack("<HHHHHIIIHH", hdr[4:30])
            if (flag & 0x08) and csize == 0:
                break
            fname = f.read(fnlen).decode("utf-8", errors="replace")
            data_pos = pos + 30 + fnlen + exlen
            end_pos = data_pos + csize
            if end_pos > sz:
                break
            pos = end_pos

            if fname.endswith("/") or "__MACOSX" in fname:
                continue
            parsed = _parse_member_name(fname)
            if parsed is None:
                continue
            pid, flat_name = parsed
            if "_bare." in flat_name:
                has_bare.add(pid)
            by_id[pid].append((flat_name, data_pos, csize, comp, crc))

        valid_ids = sorted(pid for pid in has_bare if len(by_id[pid]) >= 6)
        chosen = valid_ids[:max_ids]
        print(
            f"[Extract-Prefix] Found {len(valid_ids)} complete CRC32-verifiable IDs in {part_path.name}; "
            f"extracting {len(chosen)} IDs...",
            flush=True,
        )
        extracted = 0
        for pid in chosen:
            for flat_name, data_pos, csize, comp, expected_crc in sorted(by_id[pid]):
                target = out_dir / flat_name
                if not target.exists():
                    f.seek(data_pos)
                    raw = f.read(csize)
                    if comp == 0:
                        data = raw
                    elif comp == 8:
                        data = zlib.decompress(raw, -zlib.MAX_WBITS)
                    else:
                        raise RuntimeError(f"Unsupported ZIP compression method {comp} for {flat_name}")
                    actual_crc = zlib.crc32(data) & 0xFFFFFFFF
                    if actual_crc != expected_crc:
                        raise RuntimeError(f"CRC32 mismatch on {flat_name}: {actual_crc:#x} != {expected_crc:#x}")
                    target.write_bytes(data)
                extracted += 1

    print(f"[Extract-Prefix] Extracted & CRC32-verified {extracted} images for {len(chosen)} IDs -> {out_dir}", flush=True)
    return len(chosen)


def extract_subset(zip_path: Path, out_dir: Path, max_ids: int = 600) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    by_id: dict[str, list[tuple[str, str]]] = defaultdict(list)
    has_bare: set[str] = set()

    with zipfile.ZipFile(zip_path, "r") as zf:
        for name in zf.namelist():
            if name.endswith("/") or "__MACOSX" in name:
                continue
            parsed = _parse_member_name(name)
            if parsed is None:
                continue
            pid, flat_name = parsed
            if "_bare." in flat_name:
                has_bare.add(pid)
            by_id[pid].append((name, flat_name))

        valid_ids = sorted(pid for pid in has_bare if len(by_id[pid]) >= 6)
        chosen = valid_ids[:max_ids]
        print(f"[Extract] Found {len(valid_ids)} complete IDs in zip; extracting {len(chosen)} IDs...", flush=True)

        extracted = 0
        for pid in chosen:
            for member, flat_name in sorted(by_id[pid], key=lambda x: x[1]):
                target = out_dir / flat_name
                if not target.exists():
                    with zf.open(member) as src_f, open(target, "wb") as dst_f:
                        dst_f.write(src_f.read())
                extracted += 1

    print(f"[Extract] Extracted {extracted} images for {len(chosen)} IDs -> {out_dir}", flush=True)
    return len(chosen)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-ids", type=int, default=600)
    parser.add_argument("--from-local-part", action="store_true", help="Extract directly from local .zip.part with CRC32 check")
    parser.add_argument("--keep-zip", action="store_true")
    args = parser.parse_args()

    part_path = ZIP_PATH.with_suffix(".zip.part")
    if not (OUT_DIR.exists() and len(list(OUT_DIR.glob("*.jpg"))) >= args.max_ids * 6):
        if args.from_local_part and part_path.exists():
            n_ids = extract_from_zip_prefix(part_path, OUT_DIR, max_ids=args.max_ids)
            if n_ids < min(200, args.max_ids):
                raise RuntimeError(f"Only extracted {n_ids} IDs from {part_path}")
            if not args.keep_zip:
                part_path.unlink()
                print(f"[CLEAN] Removed {part_path.name} after verified extraction.", flush=True)
        else:
            expected_size = fetch_expected_size()
            print(f"[INFO] Expected FFHQ-Makeup.zip size: {expected_size / 1e6:.1f} MB", flush=True)
            download_resumable(URL, ZIP_PATH, expected_size=expected_size)
            extract_subset(ZIP_PATH, OUT_DIR, max_ids=args.max_ids)
            if not args.keep_zip and ZIP_PATH.exists():
                ZIP_PATH.unlink()
                print("[CLEAN] Removed FFHQ-Makeup.zip to save 3.8 GB disk space.", flush=True)
    else:
        print(f"[SKIP] {OUT_DIR} already populated.", flush=True)

    build_splits(OUT_DIR, MANIFEST_PATH, train_pairs_n=200, val_pairs_n=24, test_pairs_n=36, seed=42)


if __name__ == "__main__":
    main()
