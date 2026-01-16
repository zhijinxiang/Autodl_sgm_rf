#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PFM 绝对值可视化脚本（适配右目视差 -256..0）
- 读取 float32 PFM（Pf），对所有有限像素取绝对值，再归一化着色保存 PNG。
- 默认 vmin=0；若未指定 vmax，则用百分位（默认 p99）在绝对值上估计上界。
- 只屏蔽非有限值（NaN/Inf），负值与零都会以其绝对值参与显示。

用法示例：
  python pfm_vis_abs.py --pfm /path/to/right_disp.pfm
  python pfm_vis_abs.py --pfm /path/to/right_disp.pfm --out /tmp/disp_abs.png --cmap inferno --vmax-percentile 99.0
  python pfm_vis_abs.py --pfm /path/to/right_disp.pfm --vmin 0 --vmax 256 --cmap turbo
"""
from __future__ import annotations
from pathlib import Path
import argparse
import numpy as np
import cv2


def read_pfm(pfm_path: Path) -> np.ndarray:
    """读取灰度 PFM，返回 float32 数组（H,W），并进行 flipud 以匹配常规坐标系。"""
    with open(pfm_path, 'rb') as f:
        header = f.readline().decode('ascii').strip()
        if header != 'Pf':
            raise ValueError(f'{pfm_path} 不是灰度 Pf')
        w_s, h_s = f.readline().decode('ascii').strip().split()
        w, h = int(w_s), int(h_s)
        scale = float(f.readline().decode('ascii').strip())
        endian = '<' if scale < 0 else '>'
        data = f.read(w * h * 4)
        arr = np.frombuffer(data, dtype=endian + 'f4').reshape(h, w)
        return np.flipud(arr).astype(np.float32)


def get_colormap_id(name: str) -> int:
    name = name.lower()
    table = {
        'inferno': cv2.COLORMAP_INFERNO,
        'jet': cv2.COLORMAP_JET,
        'turbo': cv2.COLORMAP_TURBO if hasattr(cv2, 'COLORMAP_TURBO') else cv2.COLORMAP_JET,
        'magma': cv2.COLORMAP_MAGMA if hasattr(cv2, 'COLORMAP_MAGMA') else cv2.COLORMAP_INFERNO,
        'viridis': cv2.COLORMAP_VIRIDIS if hasattr(cv2, 'COLORMAP_VIRIDIS') else cv2.COLORMAP_JET,
        'plasma': cv2.COLORMAP_PLASMA if hasattr(cv2, 'COLORMAP_PLASMA') else cv2.COLORMAP_INFERNO,
        'hsv': cv2.COLORMAP_HSV,
    }
    if name not in table:
        supported = ', '.join(sorted(table.keys()))
        raise ValueError(f'unknown colormap "{name}"; supported: {supported}')
    return table[name]


def visualize_pfm_abs(
    arr: np.ndarray,
    vmin: float | None = 0.0,
    vmax: float | None = None,
    vmax_percentile: float | None = 99.0,
    cmap: str = 'inferno',
    mask_nonfinite: bool = True,
) -> np.ndarray:
    """将 PFM 浮点数组按绝对值转为伪彩色 BGR 图像。
    - 在 |arr| 上进行范围估计与归一化；默认 vmin=0，vmax 用百分位（p99）。
    - 仅将非有限像素设黑；负值与零都会以其绝对值参与显示。
    - 返回值：BGR uint8 图（可直接 imwrite）。
    """
    assert arr.dtype == np.float32
    finite = np.isfinite(arr)
    abs_arr = np.abs(arr)

    # 估计显示范围（基于绝对值）
    if vmin is None:
        vmin = 0.0
    if vmax is None:
        if vmax_percentile is not None and np.any(finite):
            vmax = float(np.percentile(abs_arr[finite], vmax_percentile))
        else:
            vmax = float(np.nanmax(np.where(finite, abs_arr, np.nan)))
    if vmax <= vmin:
        vmax = vmin + 1e-6

    # 归一化并映射到 0-255（基于绝对值）
    norm = (abs_arr - vmin) / (vmax - vmin)
    norm = np.clip(norm, 0.0, 1.0)
    u8 = (norm * 255.0 + 0.5).astype(np.uint8)

    # 伪彩
    color = cv2.applyColorMap(u8, get_colormap_id(cmap))

    # 非有限设为黑色
    if mask_nonfinite:
        color[~finite] = (0, 0, 0)
    return color


def main():
    ap = argparse.ArgumentParser(description='Visualize a grayscale PFM (Pf) using absolute values into colored PNG')
    ap.add_argument('--pfm', required=True, help='输入 PFM 文件路径 (Pf)')
    ap.add_argument('--out', default=None, help='输出 PNG 路径，默认与 PFM 同名加 _abs_vis.png')
    ap.add_argument('--cmap', default='inferno', help='颜色映射：inferno|turbo|jet|magma|viridis|plasma|hsv')
    ap.add_argument('--vmin', type=float, default=0.0, help='最小显示值（默认 0）')
    ap.add_argument('--vmax', type=float, default=None, help='最大显示值；未指定则用百分位估计')
    ap.add_argument('--vmax-percentile', type=float, default=99.0, help='若未指定 vmax，则用此百分位在绝对值上估计（默认 99.0）')
    ap.add_argument('--no-mask-nonfinite', action='store_true', help='不屏蔽非有限值（默认屏蔽 NaN/Inf）')
    args = ap.parse_args()

    pfm_path = Path(args.pfm)
    if not pfm_path.exists():
        raise FileNotFoundError(f'not found: {pfm_path}')

    if args.out:
        out_path_raw = Path(args.out)
        # 若用户提供目录，则用默认文件名；若无后缀，则追加 .png
        if out_path_raw.exists() and out_path_raw.is_dir():
            out_path = out_path_raw / (pfm_path.stem + '_abs_vis.png')
        elif out_path_raw.suffix == '':
            out_path = out_path_raw.with_suffix('.png')
        else:
            out_path = out_path_raw
    else:
        out_path = pfm_path.with_name(pfm_path.stem + '_abs_vis.png')
    out_path.parent.mkdir(parents=True, exist_ok=True)

    arr = read_pfm(pfm_path)
    color = visualize_pfm_abs(
        arr,
        vmin=args.vmin,
        vmax=args.vmax,
        vmax_percentile=args.vmax_percentile,
        cmap=args.cmap,
        mask_nonfinite=not args.no_mask_nonfinite,
    )
    cv2.imwrite(str(out_path), color)
    print(f'[DONE] saved: {out_path}')


if __name__ == '__main__':
    main()
