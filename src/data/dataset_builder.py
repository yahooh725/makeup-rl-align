"""Dataset manifest builder with strict person-ID and makeup-style isolation across train / val / test splits.

Supports:
  - cyberagent/FFHQ-Makeup (person_id -> bare.jpg + makeup_01..05.jpg)
  - Optional local portrait-agent bare face pool
Ensures ZERO overlap in person IDs between train, val, and test splits.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[2]


def scan_ffhq_makeup(raw_dir: Path) -> Dict[str, Dict[str, object]]:
    """Group images by person ID into {pid: {'bare': Path, 'makeups': [Path, ...]}}."""
    pat_bare = re.compile(r"^(\d+)_bare\.(jpg|jpeg|png|webp)$", re.IGNORECASE)
    pat_mk = re.compile(r"^(\d+)_makeup_(\d+)\.(jpg|jpeg|png|webp)$", re.IGNORECASE)

    people: Dict[str, Dict[str, object]] = defaultdict(lambda: {"bare": None, "makeups": []})
    for p in sorted(raw_dir.rglob("*")):
        if not p.is_file():
            continue
        m_b = pat_bare.match(p.name)
        if m_b:
            people[m_b.group(1)]["bare"] = str(p)
            continue
        m_m = pat_mk.match(p.name)
        if m_m:
            people[m_m.group(1)]["makeups"].append((int(m_m.group(2)), str(p)))

    clean: Dict[str, Dict[str, object]] = {}
    for pid, rec in sorted(people.items()):
        if rec["bare"] and len(rec["makeups"]) >= 2:
            rec["makeups"] = [path for _, path in sorted(rec["makeups"], key=lambda x: x[0])]
            clean[pid] = rec
    return clean


def build_pairs_from_pool(
    people: Dict[str, Dict[str, object]],
    pids: List[str],
    num_pairs: int,
    seed: int,
    prefix: str,
) -> List[dict]:
    """Build cross-ID (source bare, reference makeup) pairs strictly inside pids."""
    rng = random.Random(seed)
    pairs: List[dict] = []
    used = set()
    attempts = 0
    max_attempts = num_pairs * 20

    while len(pairs) < num_pairs and attempts < max_attempts:
        attempts += 1
        src_pid = rng.choice(pids)
        ref_pid = rng.choice(pids)
        if src_pid == ref_pid:
            continue
        ref_mk_idx = rng.randrange(len(people[ref_pid]["makeups"]))
        key = (src_pid, ref_pid, ref_mk_idx)
        if key in used:
            continue
        used.add(key)
        pairs.append(
            {
                "pair_id": f"{prefix}_{len(pairs):04d}",
                "src_pid": src_pid,
                "ref_pid": ref_pid,
                "ref_style_idx": ref_mk_idx,
                "src_path": people[src_pid]["bare"],
                "ref_path": people[ref_pid]["makeups"][ref_mk_idx],
                "src_same_id_makeups": people[src_pid]["makeups"],
            }
        )
    return pairs


def filter_people_with_insightface(
    people: Dict[str, Dict[str, object]],
    min_age: int = 18,
    max_age: int = 60,
    female_only: bool = True,
    min_det_score: float = 0.72,
    max_abs_yaw: float = 38.0,
) -> tuple[Dict[str, Dict[str, object]], dict]:
    """Filter FFHQ-Makeup subjects for clean adult portrait makeup evaluation (removes infants, occlusions, extreme profiles)."""
    import cv2
    import numpy as np
    from insightface.app import FaceAnalysis

    app = FaceAnalysis(name="buffalo_l", providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    app.prepare(ctx_id=1, det_size=(320, 320))

    kept: Dict[str, Dict[str, object]] = {}
    stats = {
        "total_scanned": len(people),
        "no_face": 0,
        "low_det_score": 0,
        "age_filtered": 0,
        "gender_filtered": 0,
        "pose_filtered": 0,
        "kept": 0,
        "criteria": {
            "min_age": min_age,
            "max_age": max_age,
            "female_only": female_only,
            "min_det_score": min_det_score,
            "max_abs_yaw": max_abs_yaw,
        },
    }

    for pid, rec in sorted(people.items()):
        bgr = cv2.imread(str(rec["bare"]))
        if bgr is None:
            stats["no_face"] += 1
            continue
        faces = app.get(bgr)
        if not faces:
            stats["no_face"] += 1
            continue
        face = max(faces, key=lambda f: float((f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])))
        det_score = float(getattr(face, "det_score", 1.0))
        if det_score < min_det_score:
            stats["low_det_score"] += 1
            continue
        age = float(getattr(face, "age", 25.0))
        if age < min_age or age > max_age:
            stats["age_filtered"] += 1
            continue
        gender = int(getattr(face, "gender", 0))  # InsightFace buffalo_l: 0=Female, 1=Male
        if female_only and gender != 0:
            stats["gender_filtered"] += 1
            continue
        pose = getattr(face, "pose", None)
        if pose is not None and len(pose) >= 2 and abs(float(pose[1])) > max_abs_yaw:
            stats["pose_filtered"] += 1
            continue
        rec_copy = dict(rec)
        rec_copy["age"] = round(age, 1)
        rec_copy["det_score"] = round(det_score, 4)
        kept[pid] = rec_copy

    stats["kept"] = len(kept)
    print(f"[QualityFilter] {stats}", flush=True)
    return kept, stats


def build_splits(
    raw_dir: Path,
    out_path: Path,
    train_pairs_n: int = 200,
    val_pairs_n: int = 24,
    test_pairs_n: int = 36,
    rm_styles_train_n: int = 64,
    rm_styles_val_n: int = 16,
    seed: int = 42,
    use_quality_filter: bool = False,
) -> dict:
    people = scan_ffhq_makeup(raw_dir)
    filter_stats = None
    if use_quality_filter:
        people, filter_stats = filter_people_with_insightface(people)
    all_pids = sorted(people.keys())
    if len(all_pids) < 60:
        raise RuntimeError(f"Expected >= 60 valid IDs with bare+makeup images in {raw_dir}, found {len(all_pids)}")

    rng = random.Random(seed)
    rng.shuffle(all_pids)

    # Strict disjoint ID partition: 70% train, 15% val, 15% test
    n_total = len(all_pids)
    n_test = max(25, int(round(n_total * 0.15)))
    n_val = max(20, int(round(n_total * 0.15)))
    n_train = n_total - n_val - n_test

    train_pids = sorted(all_pids[:n_train])
    val_pids = sorted(all_pids[n_train : n_train + n_val])
    test_pids = sorted(all_pids[n_train + n_val :])

    # Verify zero leakage across splits
    assert not (set(train_pids) & set(val_pids))
    assert not (set(train_pids) & set(test_pids))
    assert not (set(val_pids) & set(test_pids))

    train_pairs = build_pairs_from_pool(people, train_pids, train_pairs_n, seed + 1, "train")
    val_pairs = build_pairs_from_pool(people, val_pids, val_pairs_n, seed + 2, "val")
    test_pairs = build_pairs_from_pool(people, test_pids, test_pairs_n, seed + 3, "test")

    # Contrastive style anchors (each style = one reference makeup image from train or val; never test)
    def _sample_styles(pids: List[str], n_styles: int, s_seed: int) -> List[dict]:
        r = random.Random(s_seed)
        cands = []
        for pid in pids:
            for m_idx, m_path in enumerate(people[pid]["makeups"]):
                cands.append({"style_id": f"{pid}_m{m_idx+1}", "ref_pid": pid, "ref_path": m_path})
        r.shuffle(cands)
        return cands[:n_styles]

    manifest = {
        "meta": {
            "source_dataset": "cyberagent/FFHQ-Makeup",
            "raw_dir": str(raw_dir),
            "seed": seed,
            "total_valid_pids": n_total,
            "train_pids_count": len(train_pids),
            "val_pids_count": len(val_pids),
            "test_pids_count": len(test_pids),
            "strict_id_disjoint_verified": True,
            "quality_filter": filter_stats,
        },
        "pids": {
            "train": train_pids,
            "val": val_pids,
            "test": test_pids,
        },
        "people": people,
        "pairs": {
            "train": train_pairs,
            "val": val_pairs,
            "test": test_pairs,
        },
        "contrastive_styles": {
            "train": _sample_styles(train_pids, rm_styles_train_n, seed + 11),
            "val": _sample_styles(val_pids, rm_styles_val_n, seed + 12),
            "test": _sample_styles(test_pids, 20, seed + 13),
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[DatasetBuilder] Built strict ID-disjoint manifest -> {out_path}\n"
        f"  PIDs: train={len(train_pids)}, val={len(val_pids)}, test={len(test_pids)}\n"
        f"  Pairs: train={len(train_pairs)}, val={len(val_pairs)}, test={len(test_pairs)}",
        flush=True,
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw" / "ffhq_makeup")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "splits" / "manifest.json")
    parser.add_argument("--train-pairs", type=int, default=200)
    parser.add_argument("--val-pairs", type=int, default=24)
    parser.add_argument("--test-pairs", type=int, default=36)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--filter-insightface", action="store_true")
    args = parser.parse_args()
    build_splits(
        args.raw_dir,
        args.out,
        train_pairs_n=args.train_pairs,
        val_pairs_n=args.val_pairs,
        test_pairs_n=args.test_pairs,
        seed=args.seed,
        use_quality_filter=args.filter_insightface,
    )


if __name__ == "__main__":
    main()
