#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PFM 可视化脚本（灰度 Pf）
- 读取 float32 PFM（单位：像素），对有效像素做归一化，并用伪彩色着色保存 PNG。
- 支持显式 vmin/vmax 或按百分位裁剪上界，支持忽略非正值与非有限值。

用法示例：
    单文件：
        python pfm_vis.py --pfm /path/to/0006.pfm
        python pfm_vis.py --pfm /path/to/0006.pfm --out /tmp/0006_vis.png --cmap inferno --vmax-percentile 99.0
        python pfm_vis.py --pfm /path/to/0006.pfm --ignore-nonpositive --vmin 0 --vmax 256

    目录批量：
        python pfm_vis.py --dir /path/to/folder                        # 结果默认写入 /path/to/folder/output
        python pfm_vis.py --dir /path/to/folder --out-dir /path/to/output --recursive
        python pfm_vis.py --dir /path/to/folder --cmap turbo --vmin 0 --vmax-percentile 98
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


def visualize_pfm(
    arr: np.ndarray,
    vmin: float | None = None,
    vmax: float | None = None,
    vmax_percentile: float | None = 99.0,
    ignore_nonpositive: bool = True,
    cmap: str = 'inferno',
) -> np.ndarray:
    """将 PFM 浮点数组转为伪彩色 BGR 图像。
    - vmin/vmax：显式指定范围；若未给，则使用 0 和百分位估计上界（默认 p99）。
    - ignore_nonpositive：无效像素（<=0 或非有限）不参与范围估计，并在输出中置黑。
    - 返回值：BGR uint8 图（可直接 imwrite）。
    """
    assert arr.dtype == np.float32
    finite = np.isfinite(arr)
    valid = finite.copy()
    if ignore_nonpositive:
        valid &= (arr > 0)

    # 估计显示范围
    if vmin is None:
        vmin = 0.0
    if vmax is None:
        if vmax_percentile is not None and np.any(valid):
            vmax = float(np.percentile(arr[valid], vmax_percentile))
        else:
            vmax = float(np.nanmax(arr if np.any(valid) else np.where(finite, arr, np.nan)))
    if vmax <= vmin:
        vmax = vmin + 1e-6

    # 归一化并映射到 0-255
    norm = (arr - vmin) / (vmax - vmin)
    norm = np.clip(norm, 0.0, 1.0)
    u8 = (norm * 255.0 + 0.5).astype(np.uint8)

    # 伪彩
    color = cv2.applyColorMap(u8, get_colormap_id(cmap))

    # 无效像素设为黑色
    if ignore_nonpositive:
        inv = ~valid
    else:
        inv = ~finite
    color[inv] = (0, 0, 0)
    return color


def _process_single_file(pfm_path: Path, out_path: Path, args):
    arr = read_pfm(pfm_path)
    color = visualize_pfm(
        arr,
        vmin=args.vmin,
        vmax=args.vmax,
        vmax_percentile=args.vmax_percentile,
        ignore_nonpositive=not args.no_ignore_nonpositive,
        cmap=args.cmap,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), color)
    print(f'[OK] {pfm_path} -> {out_path}')


def _iter_pfm_files(root: Path, recursive: bool) -> list[Path]:
    exts = ['.pfm', '.PFM']
    if recursive:
        files = [p for p in root.rglob('*') if p.is_file() and p.suffix in exts]
    else:
        files = [p for p in root.glob('*') if p.is_file() and p.suffix in exts]
    return sorted(files)


def main():
    ap = argparse.ArgumentParser(description='Visualize grayscale PFM(s) (Pf) into colored PNG(s)')
    mex = ap.add_mutually_exclusive_group(required=True)
    mex.add_argument('--pfm', help='输入 PFM 文件路径 (Pf)')
    mex.add_argument('--dir', help='输入目录，批量处理其中所有 .pfm/.PFM 文件')
    ap.add_argument('--out', default=None, help='单文件模式：输出 PNG 路径，默认与 PFM 同名加 _vis.png')
    ap.add_argument('--out-dir', default=None, help='目录模式：输出目录（默认为 <dir>/output）')
    ap.add_argument('--recursive', action='store_true', help='目录模式：递归遍历子目录')
    ap.add_argument('--mirror-structure', action='store_true', default=True, help='目录模式：在输出目录中保留相对文件夹结构（默认开启）')
    ap.add_argument('--no-mirror-structure', dest='mirror_structure', action='store_false', help='目录模式：不保留目录结构，所有输出平铺在 out-dir 下')
    ap.add_argument('--cmap', default='inferno', help='颜色映射：inferno|turbo|jet|magma|viridis|plasma|hsv')
    ap.add_argument('--vmin', type=float, default=None, help='可选：最小显示值（默认 0）')
    ap.add_argument('--vmax', type=float, default=None, help='可选：最大显示值')
    ap.add_argument('--vmax-percentile', type=float, default=99.0, help='若未指定 vmax，则用此百分位估计（默认 99.0）')
    ap.add_argument('--no-ignore-nonpositive', action='store_true', help='不忽略非正值（默认忽略）')
    args = ap.parse_args()

    if args.pfm:
        pfm_path = Path(args.pfm)
        if not pfm_path.exists():
            raise FileNotFoundError(f'not found: {pfm_path}')

        if args.out:
            out_path_raw = Path(args.out)
            if out_path_raw.exists() and out_path_raw.is_dir():
                out_path = out_path_raw / (pfm_path.stem + '_vis.png')
            elif out_path_raw.suffix == '':
                out_path = out_path_raw.with_suffix('.png')
            else:
                out_path = out_path_raw
        else:
            out_path = pfm_path.with_name(pfm_path.stem + '_vis.png')
        _process_single_file(pfm_path, out_path, args)
        return

    # 目录模式
    dir_path = Path(args.dir)
    if not dir_path.exists() or not dir_path.is_dir():
        raise NotADirectoryError(f'not a directory: {dir_path}')

    out_dir = Path(args.out_dir) if args.out_dir else (dir_path / 'output')
    out_dir.mkdir(parents=True, exist_ok=True)

    files = _iter_pfm_files(dir_path, args.recursive)
    if not files:
        print(f'[WARN] 没有找到 .pfm 文件：{dir_path} (recursive={args.recursive})')
        return

    print(f'[INFO] 发现 {len(files)} 个 PFM 文件，开始处理...')
    for pfm_path in files:
        if args.mirror_structure:
            rel = pfm_path.relative_to(dir_path)
            out_path = (out_dir / rel).with_suffix('.png')
        else:
            out_path = out_dir / (pfm_path.stem + '.png')
        try:
            _process_single_file(pfm_path, out_path, args)
        except Exception as e:
            print(f'[ERR] {pfm_path}: {e}')
    print(f'[DONE] 所有结果已输出到：{out_dir}')


if __name__ == '__main__':
    main()

"""
python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/pfm_vis.py \
  --pfm /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/flyingthings_0049_0006_features/gt/0006.pfm \
  --out /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/flyingthings_0049_0006_features/gt \
  --vmin 0 --vmax 256 \
  --no-ignore-nonpositive \
  --cmap turbo

python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/pfm_vis.py \
  --pfm /root/autodl-tmp/Sceneflow/flyingthings3d_disparity/TRAIN/A/0049/left/0006.pfm \
  --vmin 0 \
  --vmax-percentile 98 \
  --cmap inferno

python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/pfm_vis.py \
  --pfm /root/autodl-tmp/Sceneflow/flyingthings3d_disparity/TRAIN/A/0049/left/0007.pfm \
  --vmin 2 \
  --vmax-percentile 98 \
  --cmap inferno



"""