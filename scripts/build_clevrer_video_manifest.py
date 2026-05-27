#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


VIDEO_EXTS = {".mp4", ".avi", ".mov", ".webm", ".mkv"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data/external/clevrer")
    parser.add_argument("--out_csv", default="data/processed/clevrer_route2/video_manifest.csv")
    parser.add_argument("--limit", type=int, default=500)
    args = parser.parse_args()

    root = Path(args.root)

    videos = []
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in VIDEO_EXTS:
            videos.append(path)

    videos = sorted(videos)

    if args.limit:
        videos = videos[: args.limit]

    rows = []
    for idx, path in enumerate(videos):
        rows.append(
            {
                "index": idx,
                "video_id": path.stem,
                "video_path": str(path),
            }
        )

    df = pd.DataFrame(rows)

    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    print(df.head(20).to_string(index=False))
    print(f"\n[total videos] {len(df)}")
    print(f"[saved] {out_path}")


if __name__ == "__main__":
    main()
