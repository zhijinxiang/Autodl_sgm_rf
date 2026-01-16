#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
可视化 uint16 视差图：读取 disp*256 格式，除以 256 恢复像素单位，再用统一色图显示。

参数说明：
    --disp       输入视差图路径，格式为 uint16，值 = d * 256（KITTI 约定）。
    --vmin       可视化下限（像素单位），控制色条最小值，默认 0。
    --vmax       可视化上限（像素单位），控制色条最大值，默认 128。
    --cmap       颜色映射，默认 gray（灰度）；可改为 magma/viridis 等。
    --gt-pfm     可选，提供 SceneFlow GT PFM，用于对齐可视化范围。
    --match-range 若提供 gt，启用后用“pred + gt”联合的 min/max（或百分位）做 vmin/vmax。
    --pctl       与 --match-range 配合，使用百分位自动范围（默认 1.0 表示取 [1%,99%]）。
    --save       输出可视化 PNG 路径；留空则写到 <disp>_scaled.png。

使用示例：
    python view_disp_u16_scaled.py \
        --disp /path/to/disp_left/foo.png \
        --vmin 0 --vmax 128 \
        --cmap gray \
        --save foo_vis.png

    # 让可视化范围与 SceneFlow PFM 对齐
    python view_disp_u16_scaled.py \
        --disp /path/to/disp_left/foo.png \
        --gt-pfm /path/to/gt/disparity/foo.pfm \
        --match-range \
        --pctl 1.0 \
        --cmap gray \
        --save foo_vis.png
"""
import argparse
from pathlib import Path
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')  # 允许无显示环境保存
import matplotlib.pyplot as plt


def read_pfm(pfm_path: Path) -> np.ndarray:
    # 读取灰度 PFM，返回 float32，已 flipud
    with open(pfm_path, 'rb') as f:
        header = f.readline().decode('ascii').rstrip()
        if header != 'Pf':
            raise ValueError('仅支持灰度 Pf')
        w_s, h_s = f.readline().decode('ascii').strip().split()
        w, h = int(w_s), int(h_s)
        scale = float(f.readline().decode('ascii').strip())
        endian = '<' if scale < 0 else '>'
        data = f.read(w * h * 4)
        arr = np.frombuffer(data, dtype=endian + 'f4').reshape(h, w)
        return np.flipud(arr).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description='Visualize uint16 disparity (value = disp*256)')
    ap.add_argument('--disp', required=True, help='输入 uint16 视差路径 (KITTI 格式: disp*256)')
    ap.add_argument('--vmin', type=float, default=0.0, help='可视化下限 (像素)')
    ap.add_argument('--vmax', type=float, default=128.0, help='可视化上限 (像素)')
    ap.add_argument('--cmap', type=str, default='gray', help='颜色映射，默认 gray，可选 magma/viridis 等')
    ap.add_argument('--gt-pfm', type=str, default=None, help='可选，SceneFlow GT PFM，用于范围对齐')
    ap.add_argument('--match-range', action='store_true', help='与 GT 联合决定 vmin/vmax（使用百分位）')
    ap.add_argument('--pctl', type=float, default=1.0, help='百分位范围，用于 match-range，默认 1%% -> [1,99]')
    ap.add_argument('--save', type=str, default=None, help='保存路径，留空则使用 <disp>_scaled.png')
    args = ap.parse_args()

    disp_path = Path(args.disp)
    if not disp_path.exists():
        raise FileNotFoundError(f'not found: {disp_path}')

    disp_u16 = cv2.imread(str(disp_path), cv2.IMREAD_UNCHANGED)
    if disp_u16 is None:
        raise RuntimeError(f'failed to read image: {disp_path}')
    disp = disp_u16.astype(np.float32) / 256.0  # 恢复像素单位

    disp_vis = disp.copy()
    disp_vis[disp_vis <= 0] = np.nan  # 无效视差置 NaN，避免压暗色条

    if args.gt_pfm:
        gt_path = Path(args.gt_pfm)
        if not gt_path.exists():
            raise FileNotFoundError(f'gt pfm not found: {gt_path}')
        gt = read_pfm(gt_path)
        gt = gt.astype(np.float32)
        gt[gt <= 0] = np.nan
        if args.match_range:
            # 用 pred+gt 的百分位范围对齐色条，默认 1%~99%，更稳健
            p = max(0.0, min(args.pctl, 5.0))  # 防止过大
            low = np.nanpercentile(np.stack([disp_vis, gt]), p)
            high = np.nanpercentile(np.stack([disp_vis, gt]), 100 - p)
            args.vmin, args.vmax = float(low), float(high)

    plt.figure(figsize=(10, 4))
    im = plt.imshow(disp_vis, cmap=args.cmap, vmin=args.vmin, vmax=args.vmax)
    plt.title(f'disp (px), scaled from {disp_path.name}')
    plt.axis('off')
    plt.colorbar(im, fraction=0.046, pad=0.04, label='pixels')

    save_path = Path(args.save) if args.save else disp_path.with_suffix('_scaled.png')
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    print(f'[DONE] saved to {save_path}')


if __name__ == '__main__':
    main()

"""
python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/view_disp_u16_scaled.py \
  --disp /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/driving_111_lr/disp_left/0001.png \
  --gt-pfm /root/autodl-tmp/Sceneflow/driving_disparity/disparity/15mm_focallength/scene_backwards/fast/left/0001.pfm \
  --match-range --pctl 1.0 \
  --cmap gray \
  --save /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/000000_10_scaled.png
"""