#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path


VIDEO_EXTS = {".mp4", ".avi", ".mov", ".webm"}
JSON_EXTS = {".json", ".jsonl"}


def preview_json(path: Path, max_items: int = 2):
    print(f"\n[json] {path}")

    try:
        if path.suffix == ".jsonl":
            rows = []
            with open(path, "r", encoding="utf-8") as f:
                for idx, line in enumerate(f):
                    if idx >= max_items:
                        break
                    rows.append(json.loads(line))
            obj = rows
        else:
            with open(path, "r", encoding="utf-8") as f:
                obj = json.load(f)

        if isinstance(obj, dict):
            print("type=dict keys=", list(obj.keys())[:30])
            for key, value in list(obj.items())[:5]:
                print(f"  key={key} type={type(value).__name__}")
                if isinstance(value, list):
                    print(f"    list_len={len(value)}")
                    if value:
                        print(f"    first_type={type(value[0]).__name__}")
                        if isinstance(value[0], dict):
                            print(f"    first_keys={list(value[0].keys())[:30]}")
                elif isinstance(value, dict):
                    print(f"    dict_keys={list(value.keys())[:30]}")

        elif isinstance(obj, list):
            print("type=list len=", len(obj))
            if obj:
                print("first_type=", type(obj[0]).__name__)
                if isinstance(obj[0], dict):
                    print("first_keys=", list(obj[0].keys())[:40])
                    for key, value in list(obj[0].items())[:8]:
                        print(f"  {key}: {type(value).__name__}")

    except Exception as e:
        print(f"[error] could not parse {path}: {e}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data/external/clevrer")
    parser.add_argument("--max_json", type=int, default=20)
    args = parser.parse_args()

    root = Path(args.root)

    if not root.exists():
        raise SystemExit(f"Missing root: {root}")

    videos = []
    jsons = []

    for path in root.rglob("*"):
        if path.is_file():
            if path.suffix.lower() in VIDEO_EXTS:
                videos.append(path)
            elif path.suffix.lower() in JSON_EXTS:
                jsons.append(path)

    print(f"[root] {root}")
    print(f"[videos] {len(videos)}")
    print(f"[jsons] {len(jsons)}")

    print("\n[first videos]")
    for path in videos[:20]:
        print(path)

    print("\n[first jsons]")
    for path in jsons[:20]:
        print(path)

    for path in jsons[: args.max_json]:
        preview_json(path)


if __name__ == "__main__":
    main()
