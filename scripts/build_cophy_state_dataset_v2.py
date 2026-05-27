#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm


def load_states(path: Path) -> np.ndarray:
    arr = np.load(path, allow_pickle=True).astype(np.float32)

    if arr.ndim != 3:
        raise ValueError(f"Expected [T,N,D] or [N,T,D], got {arr.shape}")

    if arr.shape[0] <= 20 and arr.shape[1] > arr.shape[0]:
        arr = np.transpose(arr, (1, 0, 2))

    return arr


def find_examples(root: Path, scenario: str, num_objects: int, limit: int):
    scenario_root = root / scenario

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

        if arr.shape[1] != num_objects:
            continue

        examples.append(ex_dir)

        if limit and len(examples) >= limit:
            break

    return examples


def choose_axes(example_dirs, max_scan=100):
    pts = []

    for ex_dir in example_dirs[:max_scan]:
        arr = load_states(ex_dir / "ab" / "states.npy")
        pts.append(arr[:, :, 0:3].reshape(-1, 3))

    pts = np.concatenate(pts, axis=0)
    var = np.var(pts, axis=0)
    axes = np.argsort(-var)[:2].tolist()
    axes = sorted(axes)

    print(f"[axes] {axes} var={var.tolist()}")

    return axes


def compute_norm(example_dirs, axes):
    mins = []
    maxs = []

    for ex_dir in tqdm(example_dirs, desc="scan-norm"):
        for sub in ["ab", "cd"]:
            arr = load_states(ex_dir / sub / "states.npy")
            pos = arr[:, :, axes]
            mins.append(pos.reshape(-1, 2).min(axis=0))
            maxs.append(pos.reshape(-1, 2).max(axis=0))

    min_xy = np.stack(mins).min(axis=0).astype(np.float32)
    max_xy = np.stack(maxs).max(axis=0).astype(np.float32)
    span = np.maximum(max_xy - min_xy, 1e-6).astype(np.float32)

    print(f"[norm] min={min_xy.tolist()} span={span.tolist()}")

    return min_xy, span


def finite_diff_velocity(pos: np.ndarray, velocity_clip: float) -> np.ndarray:
    vel = np.zeros_like(pos, dtype=np.float32)

    vel[1:-1] = 0.5 * (pos[2:] - pos[:-2])
    vel[0] = pos[1] - pos[0]
    vel[-1] = pos[-1] - pos[-2]

    if velocity_clip > 0:
        vel = np.clip(vel, -velocity_clip, velocity_clip)

    return vel.astype(np.float32)


def load_mass(ex_dir: Path, n: int) -> np.ndarray:
    path = ex_dir / "confounders.npy"

    if not path.exists():
        return np.ones((n,), dtype=np.float32)

    try:
        arr = np.load(path, allow_pickle=True)
        arr = np.asarray(arr, dtype=np.float32).reshape(-1)
    except Exception:
        return np.ones((n,), dtype=np.float32)

    if arr.size >= n:
        m = np.maximum(arr[:n], 1e-3)
        m = m / np.mean(m)
        return m.astype(np.float32)

    return np.ones((n,), dtype=np.float32)


def convert_sequence(
    raw: np.ndarray,
    axes,
    min_xy,
    span_xy,
    masses,
    max_len: int,
    fixed_radius: float,
    velocity_clip: float,
):
    if max_len and raw.shape[0] > max_len:
        idx = np.linspace(0, raw.shape[0] - 1, max_len).round().astype(int)
        raw = raw[idx]

    pos = raw[:, :, axes]
    pos = (pos - min_xy[None, None, :]) / span_xy[None, None, :]
    pos = np.clip(pos, 0.0, 1.0).astype(np.float32)

    vel = finite_diff_velocity(pos, velocity_clip=velocity_clip)

    t, n, _ = pos.shape

    out = np.zeros((t, n, 6), dtype=np.float32)
    out[..., 0:2] = pos
    out[..., 2:4] = vel
    out[..., 4] = masses[None, :]
    out[..., 5] = float(fixed_radius)

    return out


def sparse_event_edges(
    states: np.ndarray,
    edge_radius: float,
    k_nearest: int,
    require_approaching: bool,
):
    """
    Sparse pseudo-causal contact/event edges.

    An edge is active if j is among i's k nearest objects,
    distance is below edge_radius, and optionally objects are approaching.
    """
    t, n, _ = states.shape
    edges = np.zeros((t - 1, n, n), dtype=np.float32)

    for step in range(t - 1):
        pos = states[step, :, 0:2]
        vel = states[step, :, 2:4]

        dist = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
        np.fill_diagonal(dist, np.inf)

        for i in range(n):
            nearest = np.argsort(dist[i])[:k_nearest]

            for j in nearest:
                if dist[i, j] > edge_radius:
                    continue

                if require_approaching:
                    rel_pos = pos[j] - pos[i]
                    rel_vel = vel[j] - vel[i]
                    approaching = float(np.dot(rel_pos, rel_vel)) < 0.0

                    if not approaching:
                        continue

                edges[step, i, j] = 1.0
                edges[step, j, i] = 1.0

    return edges


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data/external/cophy")
    parser.add_argument("--scenario", default="ballsCF")
    parser.add_argument("--num_objects", type=int, default=9)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--out_dir", default="data/processed/cophy/ballsCF_9_v2")
    parser.add_argument("--max_len", type=int, default=40)
    parser.add_argument("--fixed_radius", type=float, default=0.025)
    parser.add_argument("--velocity_clip", type=float, default=0.15)
    parser.add_argument("--edge_radius", type=float, default=0.09)
    parser.add_argument("--k_nearest", type=int, default=2)
    parser.add_argument("--require_approaching", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = Path(args.root)

    examples = find_examples(
        root=root,
        scenario=args.scenario,
        num_objects=args.num_objects,
        limit=args.limit,
    )

    if not examples:
        raise SystemExit("No examples found. Check root/scenario/num_objects.")

    print(f"[examples] {len(examples)}")

    axes = choose_axes(examples)
    min_xy, span_xy = compute_norm(examples, axes)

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
            raw=ab_raw,
            axes=axes,
            min_xy=min_xy,
            span_xy=span_xy,
            masses=masses,
            max_len=args.max_len,
            fixed_radius=args.fixed_radius,
            velocity_clip=args.velocity_clip,
        )

        cd = convert_sequence(
            raw=cd_raw,
            axes=axes,
            min_xy=min_xy,
            span_xy=span_xy,
            masses=masses,
            max_len=args.max_len,
            fixed_radius=args.fixed_radius,
            velocity_clip=args.velocity_clip,
        )

        if ab.shape != cd.shape:
            continue

        ab_edges = sparse_event_edges(
            ab,
            edge_radius=args.edge_radius,
            k_nearest=args.k_nearest,
            require_approaching=args.require_approaching,
        )

        cd_edges = sparse_event_edges(
            cd,
            edge_radius=args.edge_radius,
            k_nearest=args.k_nearest,
            require_approaching=args.require_approaching,
        )

        ab_states_all.append(ab)
        ab_edges_all.append(ab_edges)
        cd_states_all.append(cd)
        cd_edges_all.append(cd_edges)

        rows.append(
            {
                "idx": idx,
                "example_dir": str(ex_dir),
                "scenario": args.scenario,
                "num_objects": args.num_objects,
            }
        )

    ab_states = np.stack(ab_states_all, axis=0)
    ab_edges = np.stack(ab_edges_all, axis=0)
    cd_states = np.stack(cd_states_all, axis=0)
    cd_edges = np.stack(cd_edges_all, axis=0)

    print(f"[edge positive rate AB] {ab_edges.mean():.6f}")
    print(f"[edge positive rate CD] {cd_edges.mean():.6f}")

    n = ab_states.shape[0]
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(n)

    n_train = int(0.70 * n)
    n_val = int(0.15 * n)

    splits = {
        "train": perm[:n_train],
        "val": perm[n_train:n_train + n_val],
        "test": perm[n_train + n_val:],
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
        "fixed_radius": args.fixed_radius,
        "velocity_clip": args.velocity_clip,
        "edge_radius": args.edge_radius,
        "k_nearest": args.k_nearest,
        "require_approaching": args.require_approaching,
        "ab_edge_positive_rate": float(ab_edges.mean()),
        "cd_edge_positive_rate": float(cd_edges.mean()),
    }

    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"[saved] {out_dir / 'counterfactual_test.npz'}")
    print(f"[saved] {out_dir / 'metadata.json'}")


if __name__ == "__main__":
    main()
