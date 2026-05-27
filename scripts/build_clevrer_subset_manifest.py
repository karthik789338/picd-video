#!/usr/bin/env python
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd


VIDEO_EXTS = {".mp4", ".avi", ".mov", ".webm"}
JSON_EXTS = {".json", ".jsonl"}


def normalize_id(stem: str) -> str:
    nums = re.findall(r"\d+", stem)
    if nums:
        return nums[-1].lstrip("0") or "0"
    return stem.lower()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data/external/clevrer")
    parser.add_argument("--out_csv", default="data/processed/clevrer_subset/clevrer_subset_manifest.csv")
    parser.add_argument("--limit", type=int, default=500)
    args = parser.parse_args()

    root = Path(args.root)

    videos = []
    jsons = []

    for path in root.rglob("*"):
        if path.is_file():
            if path.suffix.lower() in VIDEO_EXTS:
                videos.append(path)
            elif path.suffix.lower() in JSON_EXTS:
                jsons.append(path)

    json_by_id = {}

    for path in jsons:
        vid = normalize_id(path.stem)
        json_by_id.setdefault(vid, []).append(path)

    rows = []

    for path in sorted(videos):
        vid = normalize_id(path.stem)

        rows.append(
            {
                "video_id": vid,
                "video_path": str(path),
                "matched_jsons": "|".join(str(p) for p in json_by_id.get(vid, [])),
                "num_matched_jsons": len(json_by_id.get(vid, [])),
            }
        )

    df = pd.DataFrame(rows)

    if args.limit:
        df = df.head(args.limit)

    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    print(df.head(20).to_string(index=False))
    print(f"\n[total manifest rows] {len(df)}")
    print(f"[saved] {out_path}")


if __name__ == "__main__":
    main()
