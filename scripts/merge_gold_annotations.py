#!/usr/bin/env python3
"""Merge blind human Gold 4-output rankings (from annotator_app.py) into pairwise_dataset.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--groups-json", type=Path, required=True)
    parser.add_argument("--human-jsonl", type=Path, required=True)
    parser.add_argument("--pairwise-json", type=Path, required=True)
    args = parser.parse_args()

    groups = {g["group_id"]: g for g in json.loads(args.groups_json.read_text(encoding="utf-8"))}
    ranks = [json.loads(line) for line in args.human_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    pairwise_data = json.loads(args.pairwise_json.read_text(encoding="utf-8"))

    gold_pairs = []
    agree_obj = 0
    for rec in ranks:
        g = groups.get(rec["group_id"])
        if not g:
            continue
        c_map = {c["cand_id"]: c for c in g["candidates"]}
        order = rec["ranked_cand_ids"]
        for i in range(len(order)):
            for j in range(i + 1, len(order)):
                w = c_map[order[i]]
                l = c_map[order[j]]
                if w["obj_score"] > l["obj_score"]:
                    agree_obj += 1
                gold_pairs.append(
                    {
                        "group_id": g["group_id"],
                        "src_path": g["src_path"],
                        "ref_path": g["ref_path"],
                        "win_path": w["gen_path"],
                        "lose_path": l["gen_path"],
                        "win_alpha": w["alpha"],
                        "lose_alpha": l["alpha"],
                        "win_heuristic": w["metrics"].get("makeup_fidelity_heuristic"),
                        "lose_heuristic": l["metrics"].get("makeup_fidelity_heuristic"),
                        "label_source": "human_blind_gold",
                    }
                )

    pairwise_data["gold_human"] = gold_pairs
    args.pairwise_json.write_text(json.dumps(pairwise_data, indent=2), encoding="utf-8")
    rate = 100.0 * agree_obj / max(len(gold_pairs), 1)
    print(f"[MergeGold] Merged {len(ranks)} human groups -> {len(gold_pairs)} Gold pairs (obj agreement={rate:.1f}%)", flush=True)


if __name__ == "__main__":
    main()
