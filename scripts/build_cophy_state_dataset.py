#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from tqdm import tqdm


def load_states(path: Path) -> np.ndarray:
    arr = np.load(path, allow_pickle=True).astype(np.float32)

    if arr.ndim != 3:
        raise ValueError(f"Expected 3D states array, got {arr.shape} at {path}")

    # Expected: [T, K, D]. If [K, T, D], transpose.
    if arr.shape[0] <= 10 and arr.shape[1] > arr.shape[0]:
        arr = np.transpose(arr, (1, 0, 2))

    return arr


def find_examples(root: Path, scenario: str, num_objects: Optional[int], limit: int):
    scenario_root = root / scenario

    if not scenario_root.exists():
        raise SystemExit(f"Missing scenario root: {scenario_root}")

    examples = []

    for ab_state in sorted(scenario_root.rglob("ab/states.npy")):
        ex_dir = ab_state.parent.parent
        cd_state = ex_dir / "cd" / "states.npy"

        if not cd_state.exists():
            continue

        try:
            arr = load_states(ab_state)
        except Exception:
            continue

        k = arr.shape[1]

        if num_objects is not None and k != num_objects:
            continue

        examples.append(ex_dir)

        if limit and len(examples) >= limit:
            break

    return examples


def choose_axes(example_dirs, max_scan: int = 100):
    all_pos = []

    for ex_dir in example_dirs[:max_scan]:
        arr = load_states(ex_dir / "ab" / "states.npy")
        pos3 = arr[:, :, 0:3]
        all_pos.append(pos3.reshape(-1, 3))

    all_pos = np.concatenate(all_pos, axis=0)
    var = np.var(all_pos, axis=0)

    axes = np.argsort(-var)[:2].tolist()
    axes = sorted(axes)

    print(f"[axes] selected axes={axes} variances={var.tolist()}")

    return axes


def compute_global_norm(example_dirs, axes):
    mins = []
    maxs = []

    for ex_dir in tqdm(example_dirs, desc="scan-norm"):
        for sub in ["ab", "cd"]:
            arr = load_states(ex_dir / sub / "states.npy")
            pos = arr[:, :, axes]
            mins.append(pos.reshape(-1, 2).min(axis=0))
            maxs.append(pos.reshape(-1, 2).max(axis=0))

    min_xy = np.stack(mins).min(axis=0)
    max_xy = np.stack(maxs).max(axis=0)

    span = np.maximum(max_xy - min_xy, 1e-6)

    print(f"[norm] min={min_xy.tolist()} max={max_xy.tolist()} span={span.tolist()}")

    return min_xy.astype(np.float32), span.astype(np.float32)


def estimate_radius_from_bboxes(path: Path, t_steps: int, k: int) -> np.ndarray:
    """
    Returns radius [T, K] normalized to [0,1]-ish.
    Fallback radius if bboxes missing.
    """
    default = np.full((t_steps, k), 0.045, dtype=np.float32)

    if not path.exists():
        return default

    try:
        b = np.load(path, allow_pickle=True).astype(np.float32)
    except Exception:
        return default

    # Common shapes might be [T,K,4], [K,T,4], or [T,K,5].
    if b.ndim != 3 or b.shape[-1] < 4:
        return default

    if b.shape[0] == k and b.shape[1] == t_steps:
        b = np.transpose(b, (1, 0, 2))

    if b.shape[0] != t_steps or b.shape[1] != k:
        return default

    box = b[..., :4]

    # Handle x1,y1,x2,y2 or x,y,w,h loosely.
    w1 = np.abs(box[..., 2] - box[..., 0])
    h1 = np.abs(box[..., 3] - box[..., 1])

    w2 = np.abs(box[..., 2])
    h2 = np.abs(box[..., 3])

    use_wh = np.nanmedian(w1 + h1) < 1.0

    if use_wh:
        width = w2
        height = h2
    else:
        width = w1
        height = h1

    # CoPhy images are often 224 or 448. Normalize robustly by max coordinate.
    scale = np.nanmax(np.abs(box))
    if not np.isfinite(scale) or scale <= 0:
        scale = 224.0

    radius = 0.5 * np.sqrt(np.maximum(width * height, 1.0) / np.pi) / scale
    radius = np.clip(radius, 0.015, 0.12)

    return radius.astype(np.float32)


def load_mass(ex_dir: Path, k: int) -> np.ndarray:
    """
    CoPhy confounders are often [N, 3].
    We use the first column as a mass-like scalar when available,
    then normalize by mean so values remain numerically stable.
    """
    path = ex_dir / "confounders.npy"

    if not path.exists():
        return np.ones((k,), dtype=np.float32)

    try:
        arr = np.load(path, allow_pickle=True)
        arr = np.asarray(arr, dtype=np.float32)
    except Exception:
        return np.ones((k,), dtype=np.float32)

    if arr.ndim == 2 and arr.shape[0] >= k:
        m = arr[:k, 0]
    else:
        flat = arr.reshape(-1)
        if flat.size >= k:
            m = flat[:k]
        else:
            return np.ones((k,), dtype=np.float32)

    m = np.nan_to_num(m, nan=1.0, posinf=1.0, neginf=1.0)
    m = np.maximum(m, 1e-3)

    mean = float(np.mean(m))
    if mean <= 0:
        return np.ones((k,), dtype=np.float32)

    m = m / mean

    return m.astype(np.float32)

def convert_sequence(
    arr: np.ndarray,
    bbox_path: Path,
    masses: np.ndarray,
    axes,
    min_xy: np.ndarray,
    span_xy: np.ndarray,
    max_len: int,
) -> np.ndarray:
    """
    Converts CoPhy state array to PICD state [T,N,6]:
    x, y, vx, vy, mass, radius.
    """
    t, k, d = arr.shape

    if max_len and t > max_len:
        idx = np.linspace(0, t - 1, max_len).round().astype(int)
        arr = arr[idx]
        t = max_len

    pos = arr[:, :, axes]
    pos_norm = (pos - min_xy[None, None, :]) / span_xy[None, None, :]
    pos_norm = np.clip(pos_norm, 0.0, 1.0)

    # Official CoPhy state dim: pose(3), quaternion(4), pose velocity(3), angular velocity(3).
    if d >= 10:
        vel = arr[:, :, 7:10][:, :, axes]
        vel_norm = vel / span_xy[None, None, :]
        vel_norm = np.clip(vel_norm, -2.0, 2.0)
    else:
        vel_norm = np.zeros_like(pos_norm)
        vel_norm[1:-1] = 0.5 * (pos_norm[2:] - pos_norm[:-2])
        vel_norm[0] = pos_norm[1] - pos_norm[0]
        vel_norm[-1] = pos_norm[-1] - pos_norm[-2]

    radius = estimate_radius_from_bboxes(bbox_path, t, k)

    if radius.shape[0] != t:
        # If temporal sampling changed, resample radius too.
        old_t = radius.shape[0]
        idx = np.linspace(0, old_t - 1, t).round().astype(int)
        radius = radius[idx]

    out = np.zeros((t, k, 6), dtype=np.float32)
    out[..., 0:2] = pos_norm.astype(np.float32)
    out[..., 2:4] = vel_norm.astype(np.float32)
    out[..., 4] = masses[None, :]
    out[..., 5] = radius

    return out


def edges_from_states(states: np.ndarray, margin: float = 0.035) -> np.ndarray:
    t, k, _ = states.shape
    edges = np.zeros((t - 1, k, k), dtype=np.float32)

    for step in range(t - 1):
        pos = states[step, :, 0:2]
        rad = states[step, :, 5]

        for i in range(k):
            for j in range(k):
                if i == j:
                    continue

                dist = float(np.linalg.norm(pos[i] - pos[j]))
                limit = float(rad[i] + rad[j] + margin)

                if dist <= limit:
                    edges[step, i, j] = 1.0

    return edges


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data/external/cophy")
    parser.add_argument("--scenario", default="ballsCF", choices=["ballsCF", "collisionCF", "blocktowerCF"])
    parser.add_argument("--num_objects", type=int, default=4)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--out_dir", default="data/processed/cophy/ballsCF_4")
    parser.add_argument("--max_len", type=int, default=40)
    parser.add_argument("--edge_margin", type=float, default=0.035)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = Path(args.root)

    examples = find_examples(
        root=root,
        scenario=args.scenario,
        num_objects=args.num_objects if args.num_objects > 0 else None,
        limit=args.limit,
    )

    if not examples:
        raise SystemExit("No CoPhy examples found. Check root/scenario/num_objects.")

    print(f"[examples] {len(examples)}")

    axes = choose_axes(examples)
    min_xy, span_xy = compute_global_norm(examples, axes)

    ab_states_all = []
    ab_edges_all = []
    cd_states_all = []
    cd_edges_all = []
    rows = []

    for idx, ex_dir in enumerate(tqdm(examples, desc="convert")):
        masses = load_mass(ex_dir, args.num_objects)

        ab_raw = load_states(ex_dir / "ab" / "states.npy")
        cd_raw = load_states(ex_dir / "cd" / "states.npy")

        ab = convert_sequence(
            arr=ab_raw,
            bbox_path=ex_dir / "ab" / "bboxes.npy",
            masses=masses,
            axes=axes,
            min_xy=min_xy,
            span_xy=span_xy,
            max_len=args.max_len,
        )

        cd = convert_sequence(
            arr=cd_raw,
            bbox_path=ex_dir / "cd" / "bboxes.npy",
            masses=masses,
            axes=axes,
            min_xy=min_xy,
            span_xy=span_xy,
            max_len=args.max_len,
        )

        if ab.shape != cd.shape:
            continue

        ab_edges = edges_from_states(ab, margin=args.edge_margin)
        cd_edges = edges_from_states(cd, margin=args.edge_margin)

        ab_states_all.append(ab)
        ab_edges_all.append(ab_edges)
        cd_states_all.append(cd)
        cd_edges_all.append(cd_edges)

        rows.append(
            {
                "idx": idx,
                "example_dir": str(ex_dir),
                "scenario": args.scenario,
                "num_objects": ab.shape[1],
                "timesteps": ab.shape[0],
            }
        )

    ab_states = np.stack(ab_states_all, axis=0)
    ab_edges = np.stack(ab_edges_all, axis=0)
    cd_states = np.stack(cd_states_all, axis=0)
    cd_edges = np.stack(cd_edges_all, axis=0)

    n = ab_states.shape[0]
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(n)

    n_train = int(0.7 * n)
    n_val = int(0.15 * n)

    splits = {
        "train": perm[:n_train],
        "val": perm[n_train : n_train + n_val],
        "test": perm[n_train + n_val :],
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for split, ids in splits.items():
        np.savez_compressed(
            out_dir / f"{split}.npz",
            states=ab_states[ids],
            edges=ab_edges[ids],
        )

        print(f"[saved] {out_dir / f'{split}.npz'} states={ab_states[ids].shape} edges={ab_edges[ids].shape}")

    # Counterfactual file keeps AB and CD paired for test.
    test_ids = splits["test"]

    np.savez_compressed(
        out_dir / "counterfactual_test.npz",
        ab_states=ab_states[test_ids],
        ab_edges=ab_edges[test_ids],
        cd_states=cd_states[test_ids],
        cd_edges=cd_edges[test_ids],
    )

    pd.DataFrame(rows).to_csv(out_dir / "manifest.csv", index=False)

    meta = {
        "scenario": args.scenario,
        "num_objects": args.num_objects,
        "num_examples": int(n),
        "axes": axes,
        "min_xy": min_xy.tolist(),
        "span_xy": span_xy.tolist(),
        "edge_margin": args.edge_margin,
        "max_len": args.max_len,
    }

    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"[saved] {out_dir / 'counterfactual_test.npz'}")
    print(f"[saved] {out_dir / 'manifest.csv'}")
    print(f"[saved] {out_dir / 'metadata.json'}")


if __name__ == "__main__":
    main()
