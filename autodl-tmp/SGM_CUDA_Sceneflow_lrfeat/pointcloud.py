#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pointcloud.py
=============

根据视差图与双目相机参数生成彩色点云（PLY）。
- 视差输入: uint16 PNG，值 = disparity * 256
- 标定输入: YAML（示例 zed_stereo.yaml）
- 可选输入: 左图用于点云着色；置信度或掩码用于过滤

用法示例:
  python pointcloud.py \
    --disp /root/autodl-tmp/3.bike/pred_disp/disp_left/1731744244.846133.png \
    --yaml /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/zed_stereo.yaml \
    --left /root/autodl-tmp/3.bike/left/1731744244.846133.png \
    --out /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/1731744244.846133.ply \
    --zmin 0.2 --zmax 80 \
    --min_disp 0.1

备注:
- YAML 中 T_c1_c2 的平移 x 分量作为基线 b（米）。
- 焦距 fx、主点 cx、cy 取自 Camera1（或 Camera2，假设已对齐）。
- 若 YAML 中存在畸变参数，本文假设输入图已去畸变/极线校正。
"""
import os
import argparse
from typing import Tuple
import re

import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_yaml_stereo(path: str) -> Tuple[float, float, float, float]:
    """从 YAML 读取 (fx, cx, cy, b)。优先使用 PyYAML；若不可用则文本解析。
    b 单位米，来自 Stereo.T_c1_c2 的平移 x（data 列第 4、8、12、16 中第 4 即第一行第 4 元）。
    """
    # 尝试使用 PyYAML
    try:
        import yaml  # type: ignore
        with open(path, 'r') as f:
            data = yaml.safe_load(f)
        fx = float(data.get('Camera1.fx'))
        cx = float(data.get('Camera1.cx'))
        cy = float(data.get('Camera1.cy'))
        Tnode = data.get('Stereo.T_c1_c2')
        if isinstance(Tnode, dict) and 'data' in Tnode:
            arr = Tnode['data']
            if not isinstance(arr, (list, tuple)) or len(arr) != 16:
                raise RuntimeError('Stereo.T_c1_c2.data 需为长度16的列表')
            # 第一行第4个元素为平移 x
            b = float(arr[3])
        else:
            raise RuntimeError('Stereo.T_c1_c2 缺失或无 data 字段')
        return fx, cx, cy, b
    except Exception:
        # 退化为手工解析文本
        with open(path, 'r') as f:
            text = f.read()
        def _find_float(key: str) -> float:
            m = re.search(rf"{re.escape(key)}\s*:\s*([\-0-9\.eE]+)", text)
            if not m:
                raise RuntimeError(f"YAML 中缺失键: {key}")
            return float(m.group(1))
        fx = _find_float('Camera1.fx')
        cx = _find_float('Camera1.cx')
        cy = _find_float('Camera1.cy')
        # 提取 Stereo.T_c1_c2 的 data 列
        m = re.search(r"Stereo.T_c1_c2:[\s\S]*?data:\s*\[([^\]]+)\]", text)
        if not m:
            raise RuntimeError("未找到 Stereo.T_c1_c2 data 列")
        nums = [float(x) for x in re.split(r"[,\s]+", m.group(1).strip()) if x]
        if len(nums) != 16:
            raise RuntimeError("Stereo.T_c1_c2 data 列长度应为16")
        b = float(nums[3])
        return fx, cx, cy, b


def read_disp_u16(path: str, scale: float = 256.0) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError(f"无法读取视差: {path}")
    if img.ndim != 2:
        # 如果是三通道，取第一通道
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img.astype(np.float32) / float(scale)


def reproject_to_points(disp: np.ndarray, fx: float, cx: float, cy: float, b: float,
                        zmin: float, zmax: float, min_disp: float,
                        color: np.ndarray | None = None,
                        mask_keep: np.ndarray | None = None) -> Tuple[np.ndarray, np.ndarray]:
    """将视差重建为 3D 点。
    返回 (points_xyz, colors_uint8)。若未提供颜色，则返回灰度或空。
    """
    H, W = disp.shape
    u = np.arange(W, dtype=np.float32)[None, :].repeat(H, axis=0)
    v = np.arange(H, dtype=np.float32)[:, None].repeat(W, axis=1)

    d = disp
    valid = np.isfinite(d) & (d > min_disp)
    Z = np.zeros_like(d, dtype=np.float32)
    Z[valid] = (fx * b) / d[valid]

    # 深度过滤
    depth_ok = (Z >= zmin) & (Z <= zmax)
    keep = valid & depth_ok
    if mask_keep is not None:
        keep &= (mask_keep.astype(bool))

    if not np.any(keep):
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.uint8)

    Zk = Z[keep]
    uk = u[keep]
    vk = v[keep]
    Xk = (uk - cx) * Zk / fx
    Yk = (vk - cy) * Zk / fx  # 使用 fx 假设方形像素；如需更严谨，可用 fy
    pts = np.stack([Xk, Yk, Zk], axis=1)

    # 颜色
    if color is not None:
        if color.ndim == 2:
            ck = color[keep]
            cols = np.stack([ck, ck, ck], axis=1)
        else:
            cols = color[keep]
        cols = cols.astype(np.uint8)
    else:
        cols = np.zeros((pts.shape[0], 3), dtype=np.uint8)

    return pts.astype(np.float32), cols


def save_ply(path: str, points: np.ndarray, colors: np.ndarray):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    N = points.shape[0]
    with open(path, 'w') as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {N}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")
        for (x, y, z), (r, g, b) in zip(points, colors):
            f.write(f"{x:.6f} {y:.6f} {z:.6f} {int(r)} {int(g)} {int(b)}\n")


def _snapshot_views(points: np.ndarray, colors: np.ndarray | None, out_dir: str,
                    stem: str, views: str, point_size: float = 0.5,
                    dpi: int = 150, figsize: tuple[int, int] = (8, 6)) -> None:
    def parse_views(s: str):
        vs = []
        for token in s.split(';'):
            t = token.strip()
            if not t:
                continue
            pa = t.split(',')
            if len(pa) != 2:
                raise ValueError(f"视角格式错误: {t}")
            vs.append((float(pa[0]), float(pa[1])))
        return vs
    cols = None
    if colors is not None and colors.size > 0:
        # 确保颜色范围在 [0,1]
        c = colors.astype(np.float32)
        if c.max() > 1.0:
            c = np.clip(c / 255.0, 0.0, 1.0)
        cols = c
    else:
        cols = np.ones((points.shape[0], 3), dtype=np.float32)

    os.makedirs(out_dir, exist_ok=True)
    for idx, (elev, azim) in enumerate(parse_views(views)):
        fig = plt.figure(figsize=figsize, dpi=dpi)
        ax = fig.add_subplot(111, projection='3d')
        ax.scatter(points[:, 0], points[:, 1], points[:, 2], c=cols, s=point_size, linewidths=0)
        ax.view_init(elev=elev, azim=azim)
        ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
        for i, axis in enumerate(['x', 'y', 'z']):
            minv, maxv = float(points[:, i].min()), float(points[:, i].max())
            getattr(ax, f'set_{axis}lim')((minv, maxv))
        plt.tight_layout()
        out_path = os.path.join(out_dir, f"{stem}_e{int(elev)}_a{int(azim)}_{idx+1}.png")
        plt.savefig(out_path)
        plt.close(fig)
        print(f"快照保存 -> {out_path}")


def main():
    ap = argparse.ArgumentParser(description="由视差与YAML标定生成点云(PLY)")
    ap.add_argument('--disp', required=True, help='uint16 视差 PNG，值=disp*256')
    ap.add_argument('--yaml', required=True, help='标定 YAML（包含 Camera1.fx/cx/cy 与 Stereo.T_c1_c2）')
    ap.add_argument('--left', default=None, help='左图用于着色（可选）')
    ap.add_argument('--out', required=True, help='输出 PLY 路径')
    ap.add_argument('--zmin', type=float, default=0.2, help='最小深度(米)')
    ap.add_argument('--zmax', type=float, default=80.0, help='最大深度(米)')
    ap.add_argument('--min_disp', type=float, default=0.1, help='最小有效视差(像素)')
    ap.add_argument('--disp_scale', type=float, default=256.0, help='视差缩放(原始值/scale=像素)')
    ap.add_argument('--mask', default=None, help='保留掩码(与视差同尺寸，非零保留)或低置信度置零后的视差')
    # 快照选项
    ap.add_argument('--snapshot_out_dir', default=None, help='生成 PLY 后保存 PNG 快照的目录')
    ap.add_argument('--snapshot_views', default='20,-60;5,120', help='视角列表 "elev,azim;..."')
    ap.add_argument('--snapshot_point_size', type=float, default=0.5, help='快照散点尺寸')
    args = ap.parse_args()

    fx, cx, cy, b = read_yaml_stereo(args.yaml)
    disp = read_disp_u16(args.disp, scale=args.disp_scale)

    color = None
    if args.left and os.path.exists(args.left):
        color = cv2.imread(args.left, cv2.IMREAD_UNCHANGED)
        if color is None:
            print(f"[WARN] 无法读取左图用于着色: {args.left}")
        elif color.ndim == 3 and color.shape[2] == 4:
            color = cv2.cvtColor(color, cv2.COLOR_BGRA2BGR)
        elif color.ndim == 2:
            # 保留灰度；如需三通道，可在此改为 cv2.cvtColor(color, cv2.COLOR_GRAY2BGR)
            pass
        elif color.ndim == 3 and color.shape[2] == 3:
            # 已是三通道 BGR，保持不变
            pass
        else:
            # 其他异常情况，降级为灰度
            color = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)

    mask_keep = None
    if args.mask and os.path.exists(args.mask):
        mk = cv2.imread(args.mask, cv2.IMREAD_UNCHANGED)
        if mk is None:
            print(f"[WARN] 无法读取掩码: {args.mask}")
        else:
            if mk.shape != disp.shape:
                mk = cv2.resize(mk, (disp.shape[1], disp.shape[0]), interpolation=cv2.INTER_NEAREST)
            # 非零保留
            mask_keep = (mk != 0).astype(np.uint8)

    pts, cols = reproject_to_points(disp, fx, cx, cy, b,
                                    zmin=args.zmin, zmax=args.zmax, min_disp=args.min_disp,
                                    color=color, mask_keep=mask_keep)
    save_ply(args.out, pts, cols)
    print(f"点云保存 -> {args.out}，点数: {pts.shape[0]}")

    # 无GUI快照
    if args.snapshot_out_dir:
        stem = os.path.splitext(os.path.basename(args.out))[0]
        _snapshot_views(pts, cols, args.snapshot_out_dir, stem,
                        views=args.snapshot_views,
                        point_size=args.snapshot_point_size)


if __name__ == '__main__':
    main()

"""
彩色点云（带左图着色）：
python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/pointcloud.py \
  --disp /root/autodl-tmp/3.bike/pred_disp/disp_left/1731744244.846133.png \
  --yaml /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/zed_stereo.yaml \
  --left /root/autodl-tmp/3.bike/left/1731744244.846133.png \
  --out /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/1731744245.305037_pointcloud/1731744244.846133.ply \
  --zmin 0.2 --zmax 80 \
  --min_disp 0.1 \
  --disp_scale 256

使用已掩蔽视差或置信度掩码过滤（非零保留）：
python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/pointcloud.py \
  --disp /root/autodl-tmp/3.bike/pred_disp/disp_left/1731744244.846133.png \
  --yaml /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/zed_stereo.yaml \
  --left /root/autodl-tmp/3.bike/left/1731744244.846133.png \
  --mask /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/1731744244.846133_masked.png \
  --out /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/1731744244.846133_masked.ply \
  --zmin 0.2 --zmax 80 \
  --min_disp 0.1 \
  --disp_scale 256
"""
"""
python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/pointcloud.py \
  --disp /root/autodl-tmp/3.bike/pred_disp/disp_left/1731744244.846133.png \
  --yaml /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/zed_stereo.yaml \
  --left /root/autodl-tmp/3.bike/left/1731744244.846133.png \
  --out /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/1731744245.305037_pointcloud/1731744244.846133.ply \
  --zmin 0.2 --zmax 80 --min_disp 0.1 --disp_scale 256 && \
python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/snapshot_pcd.py \
  --ply /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/1731744245.305037_pointcloud/1731744244.846133.ply \
  --out_dir /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/1731744245.305037_pointcloud/snapshots \
  --voxel 0.03 --views "20,-60;5,120" --point_size 0.5

python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/pointcloud.py \
  --disp /root/autodl-tmp/3.bike/pred_disp/disp_left/1731744244.846133.png \
  --yaml /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/zed_stereo.yaml \
  --left /root/autodl-tmp/3.bike/left/1731744244.846133.png \
  --mask /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/1731744244.846133_masked.png \
  --out /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/1731744245.305037_pointcloud/1731744244.846133.ply \
  --zmin 0.3 --zmax 40 --min_disp 0.3 --disp_scale 256 \
  --snapshot_out_dir /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/1731744245.305037_pointcloud/snapshots \
  --snapshot_views "30,45;10,135" --snapshot_point_size 2.0
"""