#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
extract_feature_f32.py
======================

从 float32 视差图导出特征，可选支持旧的 uint16（视差*256）输入；移除 cross_rl_back_diff，仅保留:
- cross_lr_diff (左->右一致性差)
- mask_invalid  (0/255)
- med_diff_k{3,7,11,15}
- std_k{3,7,11,15}
- range_k{3,7,11,15}
- grad_mean_k9 / grad_std_k9 (需提供左彩图)

输入视差可为:
- float32 PNG/TIFF（cv2.IMREAD_UNCHANGED）
- uint16 PNG（自动 /256 转像素单位）
- PFM (Pf) float32

用法示例:
python extract_feature_f32.py \
  --disp_left /path/disp_left_float32.png \
  --disp_right /path/disp_right_float32.png \
  --left_image /path/left.png \
  --out_dir /tmp/feats_f32 \
  --which important --grid --cols 3 --clip 1.0
"""
import os
import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import cv2


def _read_pfm(path: str) -> np.ndarray:
    with open(path, 'rb') as f:
        header = f.readline().decode('ascii').strip()
        if header != 'Pf':
            raise ValueError('仅支持灰度 PFM (Pf)')
        dims = f.readline().decode('ascii').strip()
        width, height = map(int, dims.split())
        scale = float(f.readline().decode('ascii').strip())
        data = np.fromfile(f, '<f4' if scale < 0 else '>f4')
    img = np.reshape(data, (height, width))
    img = np.flipud(img)
    return img.astype(np.float32)


def read_disp(path: str) -> np.ndarray:
    p = Path(path)
    if p.suffix.lower() == '.pfm':
        return _read_pfm(path)
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError(f"无法读取: {path}")
    if img.ndim != 2:
        raise ValueError('视差应为单通道图像')
    if img.dtype == np.uint16:
        return img.astype(np.float32) / 256.0
    return img.astype(np.float32)


def read_image(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError(f"无法读取: {path}")
    return img


def sample_right_bilinear_1d(dR: np.ndarray, xr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    H, W = dR.shape
    j0 = np.floor(xr).astype(np.int32)
    alpha = xr - j0.astype(np.float32)
    j1 = j0 + 1
    valid0 = (j0 >= 0) & (j0 < W)
    valid1 = (j1 >= 0) & (j1 < W)
    rows = np.arange(H, dtype=np.int32)[:, None].repeat(W, axis=1)
    d0 = np.zeros_like(xr, dtype=np.float32)
    d1 = np.zeros_like(xr, dtype=np.float32)
    d0[valid0] = dR[rows[valid0], j0[valid0]]
    d1[valid1] = dR[rows[valid1], j1[valid1]]
    both = valid0 & valid1
    smpl = np.zeros_like(xr, dtype=np.float32)
    smpl[both] = (1.0 - alpha[both]) * d0[both] + alpha[both] * d1[both]
    smpl[valid0 & (~valid1)] = d0[valid0 & (~valid1)]
    smpl[(~valid0) & valid1] = d1[(~valid0) & valid1]
    valid_any = valid0 | valid1
    return smpl, valid_any


def compute_cross_lr(dL: np.ndarray, dR: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    H, W = dL.shape
    xs = np.arange(W, dtype=np.float32)[None, :].repeat(H, axis=0)
    # 左->右
    xr = xs - dL
    dR_smpl, valid_lr = sample_right_bilinear_1d(dR, xr)
    diff_lr = np.abs(dL - dR_smpl)
    mask_invalid = (~valid_lr) | (dR_smpl == 0) | (~np.isfinite(dR_smpl))
    return diff_lr, mask_invalid.astype(np.uint8)


def median_filter_reflect(arr: np.ndarray, k: int) -> np.ndarray:
    pad = k // 2
    ap = np.pad(arr.astype(np.float32), pad_width=pad, mode='reflect')
    H, W = arr.shape
    shape = (H, W, k, k)
    s0, s1 = ap.strides[:2]
    windows = np.lib.stride_tricks.as_strided(ap, shape=shape, strides=(s0, s1, s0, s1), writeable=False)
    med = np.median(windows, axis=(2, 3))
    return med.astype(np.float32)


def window_stats(dL: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    median = median_filter_reflect(dL, k)
    med_diff = np.abs(dL - median)
    mean = cv2.boxFilter(dL, ddepth=-1, ksize=(k, k), normalize=True, borderType=cv2.BORDER_REFLECT)
    mean2 = cv2.boxFilter(dL * dL, ddepth=-1, ksize=(k, k), normalize=True, borderType=cv2.BORDER_REFLECT)
    var = np.maximum(mean2 - mean * mean, 0.0)
    std = np.sqrt(var + 1e-6)
    kernel = np.ones((k, k), np.uint8)
    max_k = cv2.dilate(dL, kernel, borderType=cv2.BORDER_REFLECT)
    min_k = cv2.erode(dL, kernel, borderType=cv2.BORDER_REFLECT)
    rng = np.maximum(max_k - min_k, 0.0)
    return med_diff, std, rng


def gradient_feats(img: np.ndarray) -> np.ndarray:
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gradx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grady = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gradx * gradx + grady * grady).astype(np.float32)
    return mag


def scale_to_u8(arr: np.ndarray, clip_percent: float = 1.0) -> np.ndarray:
    a = arr.astype(np.float32)
    lo = np.percentile(a, clip_percent)
    hi = np.percentile(a, 100.0 - clip_percent)
    if hi <= lo:
        hi = lo + 1e-6
    a = (a - lo) / (hi - lo)
    a = np.clip(a, 0, 1) * 255.0
    return a.astype(np.uint8)


def save_gray(path: str, arr: np.ndarray, clip_percent: float = 1.0):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    vis = arr if arr.dtype == np.uint8 else scale_to_u8(arr, clip_percent)
    cv2.imwrite(path, vis)


def compose_grid(imgs: List[np.ndarray], cols: int) -> np.ndarray | None:
    if not imgs:
        return None
    H = max(im.shape[0] for im in imgs)
    W = max(im.shape[1] for im in imgs)
    normed = []
    for im in imgs:
        canvas = np.zeros((H, W, 3), dtype=np.uint8)
        im3 = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR) if im.ndim == 2 else im
        h, w = im3.shape[:2]
        canvas[:h, :w] = im3
        normed.append(canvas)
    rows = (len(normed) + cols - 1) // cols
    grid_rows = []
    for r in range(rows):
        row_imgs = normed[r * cols:(r + 1) * cols]
        if len(row_imgs) < cols:
            row_imgs += [np.zeros_like(normed[0]) for _ in range(cols - len(row_imgs))]
        grid_rows.append(cv2.hconcat(row_imgs))
    return cv2.vconcat(grid_rows)


def build_features(dL_path: str, dR_path: str, left_img_path: str | None) -> Dict[str, np.ndarray]:
    dL = read_disp(dL_path)
    dR = read_disp(dR_path)
    if dL.shape != dR.shape:
        raise ValueError('左右视差尺寸不一致')

    cross_lr_diff, mask_invalid = compute_cross_lr(dL, dR)
    feats: Dict[str, np.ndarray] = {
        'cross_lr_diff': cross_lr_diff,
        'mask_invalid': (mask_invalid.astype(np.uint8) * 255),
    }

    for k in (3, 7, 11, 15):
        med_diff, std, rng = window_stats(dL, k)
        feats[f'med_diff_k{k}'] = med_diff
        feats[f'std_k{k}'] = std
        feats[f'range_k{k}'] = rng

    if left_img_path and os.path.exists(left_img_path):
        img = read_image(left_img_path)
        mag = gradient_feats(img)
        mean9 = cv2.boxFilter(mag, ddepth=-1, ksize=(9, 9), normalize=True, borderType=cv2.BORDER_REFLECT)
        mean2_9 = cv2.boxFilter(mag * mag, ddepth=-1, ksize=(9, 9), normalize=True, borderType=cv2.BORDER_REFLECT)
        var9 = np.maximum(mean2_9 - mean9 * mean9, 0.0)
        std9 = np.sqrt(var9 + 1e-6)
        feats['grad_mean_k9'] = mean9
        feats['grad_std_k9'] = std9

    return feats


def main():
    ap = argparse.ArgumentParser(description='从 float32 视差导出特征（无 cross_rl_back_diff）')
    ap.add_argument('--disp_left', required=True)
    ap.add_argument('--disp_right', required=True)
    ap.add_argument('--left_image', default=None)
    ap.add_argument('--out_dir', default=None, help='输出目录(默认: 左视差同目录下 <stem>_feats_f32)')
    ap.add_argument('--which', default='important', help="'important' | 'all' | 逗号分隔列表")
    ap.add_argument('--grid', action='store_true', help='导出拼接网格图')
    ap.add_argument('--cols', type=int, default=3, help='网格列数')
    ap.add_argument('--clip', type=float, default=1.0, help='线性归一化百分位裁剪, 默认1%%(1-99)')
    args = ap.parse_args()

    stem = os.path.splitext(os.path.basename(args.disp_left))[0]
    out_dir = args.out_dir or os.path.join(os.path.dirname(args.disp_left), f"{stem}_feats_f32")
    os.makedirs(out_dir, exist_ok=True)

    feats = build_features(args.disp_left, args.disp_right, args.left_image)

    if args.which == 'all':
        names = list(feats.keys())
    elif args.which == 'important':
        names = [
            'cross_lr_diff', 'mask_invalid',
            'med_diff_k7', 'std_k7', 'range_k7',
        ]
        if 'grad_mean_k9' in feats:
            names += ['grad_mean_k9', 'grad_std_k9']
    else:
        names = [n.strip() for n in args.which.split(',') if n.strip()]

    grid_imgs: List[np.ndarray] = []
    for n in names:
        if n not in feats:
            print(f"[WARN] 未找到特征: {n}")
            continue
        arr = feats[n]
        vis = arr if (n == 'mask_invalid' and arr.dtype == np.uint8) else scale_to_u8(arr, args.clip)
        save_path = os.path.join(out_dir, f"{stem}_{n}.png")
        cv2.imwrite(save_path, vis)
        print(f"保存 -> {save_path}")
        grid_imgs.append(vis)

    if args.grid and grid_imgs:
        grid_bgr = [cv2.cvtColor(im, cv2.COLOR_GRAY2BGR) if im.ndim == 2 else im for im in grid_imgs]
        grid = compose_grid(grid_bgr, cols=max(1, args.cols))
        grid_path = os.path.join(out_dir, f"{stem}_grid.png")
        cv2.imwrite(grid_path, grid)
        print(f"保存网格 -> {grid_path}")


if __name__ == '__main__':
    main()

"""
python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/extract_feature_f32.py --disp_left /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/flyingthings_0049_0006_features/disp_256_pfm/disp_left_pfm/0006.pfm --disp_right /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/flyingthings_0049_0006_features/disp_256_pfm/disp_right_pfm/0006.pfm --out_dir out_f32 --which all --left_image /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/flyingthings_train_A_0049_left_0006/0006.png --clip 1.0
"""
