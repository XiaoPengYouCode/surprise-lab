#!/usr/bin/env python3
"""Convert BONES-SEED (`bones-studio/seed`, g1.tar.gz) Unitree G1 MuJoCo CSVs
to surprise-lab's preprocessed 50 Hz wxyz `.npz` format.

Usage:
    # After accepting license on https://huggingface.co/datasets/bones-studio/seed
    # and running: huggingface-cli download bones-studio/seed g1.tar.gz --repo-type dataset
    python3 tools/convert_bones_seed_g1.py <extracted_g1_csv_dir> datasets/retargeted/unitree_g1/bones_seed --fps 120 --max-clips 300
"""

import argparse
import os
from pathlib import Path
import numpy as np


def slerp_batch(q0: np.ndarray, q1: np.ndarray, u: np.ndarray) -> np.ndarray:
    dot = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1 = np.where(dot < 0.0, -q1, q1)
    dot = np.clip(np.abs(dot), 0.0, 1.0)
    theta = np.arccos(dot)
    sin_t = np.sin(theta)
    small = sin_t < 1e-5
    w0 = np.where(small, 1.0 - u, np.sin((1.0 - u) * theta) / np.where(small, 1.0, sin_t))
    w1 = np.where(small, u, np.sin(u * theta) / np.where(small, 1.0, sin_t))
    out = w0 * q0 + w1 * q1
    return out / np.clip(np.linalg.norm(out, axis=-1, keepdims=True), 1e-8, None)


def convert_csv_to_50hz_wxyz(csv_path: Path, in_fps: float, quat_xyzw: bool) -> np.ndarray | None:
    arr = np.loadtxt(csv_path, delimiter=",", dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 20 or arr.shape[1] < 36:
        return None
    arr = arr[:, :36]
    if not np.isfinite(arr).all():
        return None
    pos = arr[:, 0:3]
    quat = arr[:, 3:7]
    if quat_xyzw:
        quat = quat[:, [3, 0, 1, 2]]
    quat = quat / np.clip(np.linalg.norm(quat, axis=-1, keepdims=True), 1e-8, None)
    dof = arr[:, 7:36]

    t_in = pos.shape[0]
    dur = (t_in - 1) / in_fps
    t_out = int(round(dur * 50.0)) + 1
    if t_out < 55:
        return None
    ts = np.linspace(0.0, t_in - 1, t_out)
    i0 = np.floor(ts).astype(np.int64)
    i1 = np.minimum(i0 + 1, t_in - 1)
    u = (ts - i0)[:, None]
    pos_50 = (1.0 - u) * pos[i0] + u * pos[i1]
    dof_50 = (1.0 - u) * dof[i0] + u * dof[i1]
    quat_50 = slerp_batch(quat[i0], quat[i1], u)
    for t in range(1, t_out):
        if np.dot(quat_50[t - 1], quat_50[t]) < 0.0:
            quat_50[t] = -quat_50[t]
    pos_50[:, 0] -= pos_50[0, 0]
    pos_50[:, 1] -= pos_50[0, 1]
    return np.concatenate([pos_50, quat_50, dof_50], axis=1).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("in_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--fps", type=float, default=120.0)
    ap.add_argument("--quat-wxyz", action="store_true", help="Set if input CSV already uses wxyz quaternions")
    ap.add_argument("--max-clips", type=int, default=300)
    args = ap.parse_args()

    csvs = sorted(args.in_dir.rglob("*.csv"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ok = 0
    for csv_path in csvs:
        if ok >= args.max_clips:
            break
        qpos = convert_csv_to_50hz_wxyz(csv_path, args.fps, quat_xyzw=not args.quat_wxyz)
        if qpos is None:
            continue
        rel = csv_path.relative_to(args.in_dir).with_suffix(".npz")
        out_path = args.out_dir / rel
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out_path, qpos=qpos, fps=np.float32(50.0))
        ok += 1
    print(f"Converted {ok} BONES-SEED G1 clips -> {args.out_dir}")


if __name__ == "__main__":
    main()
