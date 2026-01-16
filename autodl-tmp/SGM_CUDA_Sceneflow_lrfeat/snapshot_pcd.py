#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
snapshot_pcd.py
================

将 pointcloud.py 生成的 PLY 点云无 GUI 快照为 PNG。
- 使用 Matplotlib Agg 后端，无需显示设备/显卡。
- 支持体素下采样以加速渲染。
- 支持多视角输出（elev, azim）。

示例：
  python snapshot_pcd.py \
    --ply /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/1731744245.305037_pointcloud/1731744244.846133.ply \
    --out_dir /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/1731744245.305037_pointcloud/snapshots \
    --voxel 0.03 \
    --views "20,-60;5,120" \
    --point_size 0.5
"""
import os
import argparse
from typing import List, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import open3d as o3d
except Exception as e:
    raise RuntimeError("需要 open3d，请先安装: pip install open3d") from e


def parse_views(s: str) -> List[Tuple[float, float]]:
    """解析视角字符串，如 "20,-60;5,120" -> [(20,-60),(5,120)]"""
    views = []
    for token in s.split(';'):
        token = token.strip()
        if not token:
            continue
        parts = token.split(',')
        if len(parts) != 2:
            raise ValueError(f"视角格式错误: {token}")
        elev, azim = float(parts[0]), float(parts[1])
        views.append((elev, azim))
    return views


def save_view(pts: np.ndarray, cols: np.ndarray | None, elev: float, azim: float,
              out_path: str, point_size: float = 0.5, dpi: int = 150,
              figsize: Tuple[int, int] = (8, 6)) -> None:
    fig = plt.figure(figsize=figsize, dpi=dpi)
    ax = fig.add_subplot(111, projection='3d')
    c = cols if cols is not None else np.ones((pts.shape[0], 3))
    ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=c, s=point_size, linewidths=0)
    ax.view_init(elev=elev, azim=azim)
    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
    # 自适应范围
    for i, axis in enumerate(['x', 'y', 'z']):
        minv, maxv = float(pts[:, i].min()), float(pts[:, i].max())
        getattr(ax, f'set_{axis}lim')((minv, maxv))
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description='PLY 点云无GUI快照为 PNG')
    ap.add_argument('--ply', required=True, help='输入 PLY 文件路径')
    ap.add_argument('--out_dir', required=True, help='输出 PNG 目录')
    ap.add_argument('--voxel', type=float, default=0.0, help='体素下采样大小(米)，0 表示不下采样')
    ap.add_argument('--views', type=str, default='20,-60;5,120', help='视角列表，格式 "elev,azim;..."')
    ap.add_argument('--point_size', type=float, default=0.5, help='散点尺寸')
    args = ap.parse_args()

    if not os.path.exists(args.ply):
        raise RuntimeError(f"PLY 不存在: {args.ply}")

    pcd = o3d.io.read_point_cloud(args.ply)
    if args.voxel and args.voxel > 0:
        pcd = pcd.voxel_down_sample(voxel_size=float(args.voxel))

    pts = np.asarray(pcd.points)
    cols = None
    if pcd.has_colors():
        cols = np.asarray(pcd.colors)
        # open3d 颜色为 [0,1]，Matplotlib 也接受该范围
    else:
        cols = None

    views = parse_views(args.views)
    stem = os.path.splitext(os.path.basename(args.ply))[0]
    for idx, (elev, azim) in enumerate(views):
        out_path = os.path.join(args.out_dir, f"{stem}_e{int(elev)}_a{int(azim)}_{idx+1}.png")
        save_view(pts, cols, elev, azim, out_path, point_size=args.point_size)
        print(f"保存 -> {out_path}")


if __name__ == '__main__':
    main()
