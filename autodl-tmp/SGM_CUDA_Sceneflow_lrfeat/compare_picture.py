#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
compare_picture.py
==================

比较两张图是否存在差异，输出数值指标与可视化差异图。

指标:
- exact_equal: 是否逐像素完全一致
- mse/mae/max_abs: 归一化到 [0,1] 后的误差
- psnr: 以 data_range=1 计算
- changed_ratio(@eps): |A-B|>eps 的像素比例

输出:
- absdiff.png: 绝对差值的伪彩色热力图
- diff_mask.png: 基于 eps 的二值差异掩码

示例:
  python compare_picture.py \
    --img1 /path/a.png --img2 /path/b.png \
    --out_dir /tmp/compare_ab --eps 0.5

说明:
- --eps 单位按原位深: 若原图为 uint8, eps=0.5 表示半个灰度级
- 不同尺寸可用 --resize to1/to2 自动缩放(线性插值)
"""
import os
import argparse
from typing import Tuple

import numpy as np
import cv2


def read_any(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError(f"无法读取图像: {path}")
    return img


def normalize01(img: np.ndarray) -> Tuple[np.ndarray, float]:
    """将图像归一化到 [0,1] 用于度量; 返回 (norm_img, scale), scale 为每 1.0 对应的原数据步长。
    - uint8: 除以 255, scale=255
    - uint16: 除以 65535, scale=65535
    - float: 使用动态范围 [min,max] 线性缩放; 若 max==min, 返回全零
    """
    if np.issubdtype(img.dtype, np.integer):
        info = np.iinfo(img.dtype)
        scale = float(info.max)
        return (img.astype(np.float32) / scale, scale)
    else:
        arr = img.astype(np.float32)
        mn, mx = float(arr.min()), float(arr.max())
        if mx <= mn:
            return np.zeros_like(arr, dtype=np.float32), 1.0
        norm = (arr - mn) / (mx - mn)
        # 对浮点图, eps 的解释更复杂, 后续依赖外部 scale
        return norm, (mx - mn)


def to_gray_if_needed(a: np.ndarray, b: np.ndarray, gray: bool) -> Tuple[np.ndarray, np.ndarray]:
    if not gray:
        return a, b
    if a.ndim == 3:
        a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    if b.ndim == 3:
        b = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    return a, b


def ensure_same_size(a: np.ndarray, b: np.ndarray, resize: str) -> Tuple[np.ndarray, np.ndarray]:
    if a.shape == b.shape:
        return a, b
    if resize == 'to1':
        b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_LINEAR)
        return a, b
    if resize == 'to2':
        a = cv2.resize(a, (b.shape[1], b.shape[0]), interpolation=cv2.INTER_LINEAR)
        return a, b
    raise ValueError(f"尺寸不一致: {a.shape} vs {b.shape}，请使用 --resize to1/to2")


def psnr_from_mse(mse: float, data_range: float = 1.0) -> float:
    if mse <= 1e-20:
        return float('inf')
    return 20.0 * np.log10(data_range) - 10.0 * np.log10(mse)


def main():
    ap = argparse.ArgumentParser(description='比较两张图是否有差别')
    ap.add_argument('--img1', required=True)
    ap.add_argument('--img2', required=True)
    ap.add_argument('--out_dir', default=None)
    ap.add_argument('--gray', action='store_true', help='先转灰度再比较')
    ap.add_argument('--resize', choices=['none', 'to1', 'to2'], default='none', help='尺寸不一致时的缩放方式')
    ap.add_argument('--eps', type=float, default=0.5, help='差异阈值(按原位深), 如 uint8 建议 0.5~1.0')
    ap.add_argument('--clip', type=float, default=1.0, help='热力图归一化百分位裁剪')
    args = ap.parse_args()

    img1 = read_any(args.img1)
    img2 = read_any(args.img2)

    img1, img2 = to_gray_if_needed(img1, img2, args.gray)
    img1, img2 = ensure_same_size(img1, img2, args.resize)

    # 统一到相同通道数
    if img1.ndim == 2 and img2.ndim == 3:
        img1 = cv2.cvtColor(img1, cv2.COLOR_GRAY2BGR)
    if img2.ndim == 2 and img1.ndim == 3:
        img2 = cv2.cvtColor(img2, cv2.COLOR_GRAY2BGR)

    # exact equality（原位深）
    exact_equal = np.array_equal(img1, img2)

    # 归一化到 [0,1] 以计算度量
    a01, scale1 = normalize01(img1)
    b01, scale2 = normalize01(img2)
    if a01.shape != b01.shape:
        raise RuntimeError('内部错误: 归一化后形状不一致')

    diff = a01.astype(np.float32) - b01.astype(np.float32)
    absdiff = np.abs(diff)
    mse = float(np.mean(diff * diff))
    mae = float(np.mean(absdiff))
    max_abs = float(np.max(absdiff))
    psnr = psnr_from_mse(mse, data_range=1.0)

    # eps 转换到 [0,1] 归一化域
    # 以 img1 的尺度为主; 若两图位深不同或是 float, 这里的阈值解释近似
    eps01 = args.eps / (scale1 if scale1 > 0 else 255.0)
    changed = absdiff > eps01
    changed_ratio = float(np.mean(changed))

    # 输出目录
    if args.out_dir:
        out_dir = args.out_dir
    else:
        base = os.path.commonprefix([os.path.basename(args.img1), os.path.basename(args.img2)]) or 'compare'
        out_dir = os.path.join(os.path.dirname(args.img1), f"compare_{base}")
    os.makedirs(out_dir, exist_ok=True)

    # 保存差异图
    # 热力图: 以百分位裁剪增强对比
    lo = np.percentile(absdiff, args.clip)
    hi = np.percentile(absdiff, 100.0 - args.clip)
    if hi <= lo:
        hi = lo + 1e-6
    vis = (np.clip((absdiff - lo) / (hi - lo), 0, 1) * 255.0).astype(np.uint8)
    heat = cv2.applyColorMap(vis, cv2.COLORMAP_JET)
    cv2.imwrite(os.path.join(out_dir, 'absdiff.png'), vis)
    cv2.imwrite(os.path.join(out_dir, 'absdiff_heat.png'), heat)
    cv2.imwrite(os.path.join(out_dir, 'diff_mask.png'), (changed.astype(np.uint8) * 255))

    print('=== Compare Result ===')
    print(f'exact_equal: {exact_equal}')
    print(f'mse: {mse:.8f}, mae: {mae:.8f}, max_abs: {max_abs:.8f}, psnr: {psnr:.3f} dB')
    print(f'changed_ratio(>|eps|): {changed_ratio*100:.6f}%  (eps={args.eps} -> eps01={eps01:.6g})')
    print(f'outputs -> {out_dir}/absdiff.png, absdiff_heat.png, diff_mask.png')


if __name__ == '__main__':
    main()

"""
python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/compare_picture.py \
  --img1 /root/autodl-tmp/2.1black_bright/conf_rf_test_cudasgm/confidence_pred/1731689519.047393.png \
  --img2 /root/autodl-tmp/2.1black_bright/conf_rf_test_cudasgm/confidence_vis/1731689519.047393.png \
  --out_dir /root/autodl-tmp/compare_ab \
  --eps 0.5 \
  --gray
"""