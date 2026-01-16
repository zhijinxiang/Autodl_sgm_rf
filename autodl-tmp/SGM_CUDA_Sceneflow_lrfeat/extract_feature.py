#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
extract_feature.py
==================

目的: 为论文制图快速导出可视化特征。

主要功能:
- 从左右视差（uint16, 值=disp*256）计算一系列用于置信度估计的特征，
    包括左右一致性、对称性回带、一系列局部窗口统计（median/std/range）和
    （可选）左图梯度统计。
- 将选定特征保存为 PNG 便于人工检查，并可合成网格图用于文稿展示。

输入参数（简述）:
    --disp_left   : 左视差 PNG 路径（uint16，像素单位需 /256.0 恢复）
    --disp_right  : 右视差 PNG 路径（与左图文件名对应）
    --left_image  : 左彩色图像（可选），提供则启用梯度相关特征

输出:
    - 各特征单张 PNG，按 `{stem}_{feature}.png` 命名
    - 可选合成网格图 `{stem}_grid.png`

特征列表（与训练一致）:
    - `cross_lr_diff`     : 左->右 一致性绝对差 |dL - dR(x - dL)|
    - `cross_rl_back_diff`: 右->左 残差回带到左网格后的差
    - `mask_invalid`      : 双线性采样无效掩码 (0/255)
    - `med_diff_k{...}`   : |dL - median_k| （k=3,7,11,15）
    - `std_k{...}`        : 局部窗口标准差
    - `range_k{...}`      : 局部窗口极差 (dilate - erode)
    - `grad_mean_k9`/`grad_std_k9`: 左图梯度的 9x9 均值/标准差（需 --left_image）

用法示例:
    python extract_feature.py \
        --disp_left /path/disp_left/0001.png \
        --disp_right /path/disp_right/0001.png \
        --left_image /path/left/0001.png \
        --out_dir /tmp/feats_0001 \
        --which important --grid --cols 3

命令行参数详解（更完整）:
    --out_dir: 输出目录。默认在左视差同目录创建 `<stem>_feats`。
    --which: 选择导出哪些特征：
         - 'important'（默认）: 一组常用用于可视化的特征
         - 'all': 导出全部可用特征
         - 或提供逗号分隔的特征名列表（自定义导出）
    --grid: 额外生成按 `--cols` 排列的合成网格图，便于论文展示
    --cols: 网格列数（整数）
    --clip: 对连续特征的线性百分位裁剪（默认1 -> 使用1/99 百分位作裁剪）
    --tile_h: 垂直分块高度，用于低内存场景分块计算窗口统计；>0 启用分块

注: 本脚本假定视差图已进行极线校正（rectified）。
"""
import os
import argparse
from typing import Dict, List, Tuple

import numpy as np
import cv2


def read_disp_u16(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError(f"无法读取: {path}")
    if img.ndim != 2:
        raise ValueError("视差应为单通道图像")
    return img.astype(np.float32) / 256.0


def read_image(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError(f"无法读取: {path}")
    return img


def sample_right_bilinear_1d(dR: np.ndarray, xr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """沿 x 轴的一维双线性采样右视差.
    dR: (H,W) float32
    xr: (H,W) float32 右图列坐标
    返回: (sample, valid)
    """
    H, W = dR.shape
    j0 = np.floor(xr).astype(np.int32)
    alpha = xr - j0.astype(np.float32)
    j1 = j0 + 1
    valid0 = (j0 >= 0) & (j0 < W)
    valid1 = (j1 >= 0) & (j1 < W)
    d0 = np.zeros_like(xr, dtype=np.float32)
    d1 = np.zeros_like(xr, dtype=np.float32)
    # 构造与图像同形状的行索引网格, 便于按布尔掩码索引
    rows = np.arange(H, dtype=np.int32)[:, None].repeat(W, axis=1)
    d0[valid0] = dR[rows[valid0], j0[valid0]]
    d1[valid1] = dR[rows[valid1], j1[valid1]]
    both = valid0 & valid1
    smpl = np.zeros_like(xr, dtype=np.float32)
    smpl[both] = (1.0 - alpha[both]) * d0[both] + alpha[both] * d1[both]
    smpl[valid0 & (~valid1)] = d0[valid0 & (~valid1)]
    smpl[(~valid0) & valid1] = d1[(~valid0) & valid1]
    valid_any = valid0 | valid1
    return smpl, valid_any


def compute_cross_and_symmetry(dL: np.ndarray, dR: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    H, W = dL.shape
    xs = np.arange(W, dtype=np.float32)[None, :].repeat(H, axis=0)
    rows = np.arange(H, dtype=np.int32)[:, None].repeat(W, axis=1)
    # 左->右
    xr = xs - dL
    dR_smpl, valid_lr = sample_right_bilinear_1d(dR, xr)
    diff_lr = np.abs(dL - dR_smpl)
    cross_lr_diff = diff_lr
    mask_invalid = (~valid_lr) | (dR_smpl == 0) | (~np.isfinite(dR_smpl))

    # 右->左残差场(右网格)
    xl = xs + dR
    j0 = np.floor(xl).astype(np.int32)
    alpha = xl - j0.astype(np.float32)
    j1 = j0 + 1
    valid0 = (j0 >= 0) & (j0 < W)
    valid1 = (j1 >= 0) & (j1 < W)
    dL0 = np.zeros_like(xl, dtype=np.float32)
    dL1 = np.zeros_like(xl, dtype=np.float32)
    dL0[valid0] = dL[rows[valid0], j0[valid0]]
    dL1[valid1] = dL[rows[valid1], j1[valid1]]
    dL_smpl = np.zeros_like(xl, dtype=np.float32)
    both = valid0 & valid1
    dL_smpl[both] = (1.0 - alpha[both]) * dL0[both] + alpha[both] * dL1[both]
    dL_smpl[valid0 & (~valid1)] = dL0[valid0 & (~valid1)]
    dL_smpl[(~valid0) & valid1] = dL1[(~valid0) & valid1]
    diff_rl = np.abs(dR - dL_smpl)  # 右网格

    # 回带到左网格: 在 (x,y) 处以 xr 采样 diff_rl
    jx = np.floor(xr).astype(np.int32)
    valid_back = (jx >= 0) & (jx < W)
    cross_rl_back_diff = np.zeros((H, W), dtype=np.float32)
    cross_rl_back_diff[valid_back] = diff_rl[rows[valid_back], jx[valid_back]]

    return cross_lr_diff, mask_invalid.astype(np.uint8), cross_rl_back_diff


def median_filter_reflect(arr: np.ndarray, k: int) -> np.ndarray:
    """无依赖的中值滤波(反射边界), 支持 float32。
    使用 numpy 的 stride 技巧获得滑窗视图, 内存友好。
    """
    pad = k // 2
    ap = np.pad(arr.astype(np.float32), pad_width=pad, mode='reflect')
    H, W = arr.shape
    shape = (H, W, k, k)
    s0, s1 = ap.strides[:2]
    windows = np.lib.stride_tricks.as_strided(ap, shape=shape, strides=(s0, s1, s0, s1), writeable=False)
    med = np.median(windows, axis=(2, 3))
    return med.astype(np.float32)


def window_stats(dL: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    # median (OpenCV 在当前环境仅支持 8U；改为自实现，反射边界)
    median = median_filter_reflect(dL, k)
    med_diff = np.abs(dL - median)
    # std via box filter
    mean = cv2.boxFilter(dL, ddepth=-1, ksize=(k, k), normalize=True, borderType=cv2.BORDER_REFLECT)
    mean2 = cv2.boxFilter(dL * dL, ddepth=-1, ksize=(k, k), normalize=True, borderType=cv2.BORDER_REFLECT)
    var = np.maximum(mean2 - mean * mean, 0.0)
    std = np.sqrt(var + 1e-6)
    # range via dilate - erode
    kernel = np.ones((k, k), np.uint8)
    # OpenCV 的形态学支持浮点; 将内核作为掩码使用
    max_k = cv2.dilate(dL, kernel, borderType=cv2.BORDER_REFLECT)
    min_k = cv2.erode(dL, kernel, borderType=cv2.BORDER_REFLECT)
    rng = np.maximum(max_k - min_k, 0.0)
    return med_diff, std, rng


def _reflect_indices(n: int, idx: np.ndarray) -> np.ndarray:
    """将越界索引按 reflect 边界模式映射回 [0, n-1]。
    等价于 numpy.pad(mode='reflect') 的行为。
    """
    if n == 1:
        return np.zeros_like(idx)
    m = n - 1
    idx = np.abs(idx)
    q = idx // m
    r = idx % m
    out = np.where(q % 2 == 0, r, m - r)
    return out


def window_stats_tiled(dL: np.ndarray, k: int, tile_h: int = 0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """低内存分块计算窗口统计。
    - 对于每个垂直分块，使用反射边界在原图上取必要的上下文，然后局部计算 median/std/range。
    - tile_h=0 表示不分块，退化为原实现。
    """
    if tile_h is None or tile_h <= 0:
        return window_stats(dL, k)

    pad = k // 2
    H, W = dL.shape
    med_diff = np.zeros((H, W), dtype=np.float32)
    std = np.zeros((H, W), dtype=np.float32)
    rng = np.zeros((H, W), dtype=np.float32)

    # 形态学核（range 使用），在局部上与全局一致
    kernel = np.ones((k, k), np.uint8)

    # 逐分块处理
    r0 = 0
    while r0 < H:
        r1 = min(r0 + tile_h, H)
        # 需要上下 pad 行以实现窗口覆盖
        # 构造反射行索引
        top_idx = np.arange(r0 - pad, r0, dtype=np.int32)
        mid_idx = np.arange(r0, r1, dtype=np.int32)
        bot_idx = np.arange(r1, r1 + pad, dtype=np.int32)
        idx_all = np.concatenate([top_idx, mid_idx, bot_idx])
        idx_reflect = _reflect_indices(H, idx_all)
        tile_src = dL[idx_reflect, :].astype(np.float32)  # (tile_h+2*pad, W)

        # median（局部）
        # 在局部块上做反射式中值，得到同尺寸输出，然后裁剪到中间区域
        tile_med = median_filter_reflect(tile_src, k)
        tile_med_mid = tile_med[pad:pad + (r1 - r0), :]
        med_diff[r0:r1, :] = np.abs(dL[r0:r1, :] - tile_med_mid)

        # std via boxFilter（在局部上使用 normalize=True + BORDER_REFLECT 与全局一致）
        tile_mean = cv2.boxFilter(tile_src, ddepth=-1, ksize=(k, k), normalize=True, borderType=cv2.BORDER_REFLECT)
        tile_mean2 = cv2.boxFilter(tile_src * tile_src, ddepth=-1, ksize=(k, k), normalize=True, borderType=cv2.BORDER_REFLECT)
        tile_mean_mid = tile_mean[pad:pad + (r1 - r0), :]
        tile_mean2_mid = tile_mean2[pad:pad + (r1 - r0), :]
        tile_var = np.maximum(tile_mean2_mid - tile_mean_mid * tile_mean_mid, 0.0)
        std[r0:r1, :] = np.sqrt(tile_var + 1e-6)

        # range via dilate - erode（同理在局部做，裁剪中间区域）
        tile_max = cv2.dilate(tile_src, kernel, borderType=cv2.BORDER_REFLECT)
        tile_min = cv2.erode(tile_src, kernel, borderType=cv2.BORDER_REFLECT)
        tile_rng_mid = np.maximum(tile_max[pad:pad + (r1 - r0), :] - tile_min[pad:pad + (r1 - r0), :], 0.0)
        rng[r0:r1, :] = tile_rng_mid

        r0 = r1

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
    if arr.dtype == np.uint8:
        vis = arr
    else:
        vis = scale_to_u8(arr, clip_percent)
    cv2.imwrite(path, vis)


def compose_grid(imgs: List[np.ndarray], cols: int) -> np.ndarray:
    if not imgs:
        return None
    # 将不同尺寸统一到最大高宽
    H = max(im.shape[0] for im in imgs)
    W = max(im.shape[1] for im in imgs)
    normed = []
    for im in imgs:
        canvas = np.zeros((H, W, 3), dtype=np.uint8)
        if im.ndim == 2:
            im3 = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        else:
            im3 = im
        h, w = im3.shape[:2]
        canvas[:h, :w] = im3
        normed.append(canvas)
    rows = (len(normed) + cols - 1) // cols
    grid_rows = []
    for r in range(rows):
        row_imgs = normed[r * cols:(r + 1) * cols]
        if len(row_imgs) < cols:
            for _ in range(cols - len(row_imgs)):
                row_imgs.append(np.zeros_like(normed[0]))
        grid_rows.append(cv2.hconcat(row_imgs))
    return cv2.vconcat(grid_rows)


def build_features(dL_u16_path: str, dR_u16_path: str, left_img_path: str | None, tile_h: int = 0) -> Dict[str, np.ndarray]:
    dL = read_disp_u16(dL_u16_path)
    dR = read_disp_u16(dR_u16_path)
    if dL.shape != dR.shape:
        raise ValueError("左右视差尺寸不一致")

    # 一致性与掩码
    cross_lr_diff, mask_invalid, cross_rl_back_diff = compute_cross_and_symmetry(dL, dR)

    feats: Dict[str, np.ndarray] = {
        'cross_lr_diff': cross_lr_diff,
        'mask_invalid': (mask_invalid.astype(np.uint8) * 255),  # 直接二值
        'cross_rl_back_diff': cross_rl_back_diff,
    }

    # 多尺度窗口统计
    for k in (3, 7, 11, 15):
        med_diff, std, rng = window_stats_tiled(dL, k, tile_h=tile_h)
        feats[f'med_diff_k{k}'] = med_diff
        feats[f'std_k{k}'] = std
        feats[f'range_k{k}'] = rng

    # 梯度特征
    if left_img_path and os.path.exists(left_img_path):
        img = read_image(left_img_path)
        mag = gradient_feats(img)
        # 9x9 统计
        mean9 = cv2.boxFilter(mag, ddepth=-1, ksize=(9, 9), normalize=True, borderType=cv2.BORDER_REFLECT)
        mean2_9 = cv2.boxFilter(mag * mag, ddepth=-1, ksize=(9, 9), normalize=True, borderType=cv2.BORDER_REFLECT)
        var9 = np.maximum(mean2_9 - mean9 * mean9, 0.0)
        std9 = np.sqrt(var9 + 1e-6)
        feats['grad_mean_k9'] = mean9
        feats['grad_std_k9'] = std9

    return feats


def main():
    ap = argparse.ArgumentParser(description='导出用于论文制图的特征可视化')
    ap.add_argument('--disp_left', required=True)
    ap.add_argument('--disp_right', required=True)
    ap.add_argument('--left_image', default=None)
    ap.add_argument('--out_dir', default=None, help='输出目录(默认: 与左图同目录下 <stem>_feats)')
    ap.add_argument('--which', default='important', help="选择要导出的特征: 'important' | 'all' | 逗号分隔的名称列表")
    ap.add_argument('--grid', action='store_true', help='同时导出拼接网格图')
    ap.add_argument('--cols', type=int, default=3, help='网格列数')
    ap.add_argument('--clip', type=float, default=1.0, help='线性归一化百分位裁剪, 默认1%%(1-99)')
    ap.add_argument('--tile_h', type=int, default=0, help='分块高度(行数)。>0 启用低内存分块')
    args = ap.parse_args()

    stem = os.path.splitext(os.path.basename(args.disp_left))[0]
    out_dir = args.out_dir or os.path.join(os.path.dirname(args.disp_left), f"{stem}_feats")
    os.makedirs(out_dir, exist_ok=True)

    feats = build_features(args.disp_left, args.disp_right, args.left_image, tile_h=args.tile_h)

    if args.which == 'all':
        names = list(feats.keys())
    elif args.which == 'important':
        names = [
            'cross_lr_diff', 'cross_rl_back_diff', 'mask_invalid',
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
        if n == 'mask_invalid' and arr.dtype == np.uint8:
            vis = arr
        else:
            vis = scale_to_u8(arr, args.clip)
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
python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/extract_feature.py \
  --disp_left /root/autodl-tmp/3.bike/pred_disp/disp_left/1731744245.305037.png \
  --disp_right /root/autodl-tmp/3.bike/pred_disp/disp_right/1731744245.305037.png \
  --left_image /root/autodl-tmp/3.bike/left/1731744245.305037.png \
  --out_dir /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/1731744245.305037_features_important \
  --which important \
  --grid --cols 3 \
  --clip 1.0

python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/extract_feature.py \
  --disp_left /root/autodl-tmp/3.bike/pred_disp/disp_left/1731744245.305037.png \
  --disp_right /root/autodl-tmp/3.bike/pred_disp/disp_right/1731744245.305037.png \
  --left_image /root/autodl-tmp/3.bike/left/1731744245.305037.png \
  --out_dir /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/1731744245.305037_features_all \
  --which all \
  --grid --cols 3 \
  --clip 1.0

python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/extract_feature.py \
  --disp_left /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/driving_122_66/disp/disp_left/0066.png \
  --disp_right /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/driving_122_66/disp/disp_right/0066.png \
  --left_image /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/66_left/0066.png \
  --out_dir /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/driving_122_66/disp/features_all \
  --which all \
  --grid --cols 3 \
  --clip 1.0 \
  --tile_h 128

  python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/extract_feature.py \
  --disp_left /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/flyingthings_0049_0006_features/disp/disp_left/0006.png \
  --disp_right /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/flyingthings_0049_0006_features/disp/disp_right/0006.png \
  --left_image /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/flyingthings_train_A_0049_left_0006/0006.png \
  --out_dir /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/flyingthings_0049_0006_features/feature_all \
  --which all \
  --grid --cols 3 \
  --clip 1.0 \
  --tile_h 128
"""