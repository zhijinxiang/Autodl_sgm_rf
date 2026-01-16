#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rf_sceneflow_test_new_white.py
=================================

简单工具：对已有置信度图进行“白化”处理（整体变亮/更白），方便可视化。

用途：当模型输出的置信度整体偏暗（偏低）时，可以使用本脚本将置信度图调亮，方便人工查看和筛选。

注意：此脚本只是可视化/后处理手段，不改变模型本身的概率分布，过度放大可能导致误导。

用法示例：
  python rf_sceneflow_test_new_white.py \
    --in /path/conf_pred/1731744244.846133.png \
    --out /path/conf_pred/1731744244.846133_white.png \
    --method both --scale 3.0 --offset 0.0 --gamma 0.6

支持输入：PNG/JPEG/EXR（cv2可读），或 numpy `.npy`（保存为 float32、范围任意）。
输出为 8-bit PNG（0-255）。
"""
import os
import argparse
from typing import Optional

import numpy as np
import cv2


def read_conf(path: str) -> np.ndarray:
    if path.endswith('.npy'):
        arr = np.load(path)
        return arr.astype(np.float32)
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError(f"无法读取置信度图: {path}")
    if img.dtype == np.uint8:
        return (img.astype(np.float32) / 255.0)
    if img.dtype == np.uint16:
        return (img.astype(np.float32) / 65535.0)
    # float images
    arr = img.astype(np.float32)
    # 如果为三通道，取第一通道
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    # 假定已经在 [0,1] 或 0..255
    if arr.max() > 2.0:
        # 可能是 8-bit 存成 float
        arr = np.clip(arr / 255.0, 0.0, 1.0)
    return np.clip(arr, 0.0, 1.0)


def write_conf_png(path: str, arr: np.ndarray) -> None:
    out = np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, out)


def brighten(conf: np.ndarray, method: str = 'both', scale: float = 3.0, offset: float = 0.0, gamma: float = 0.6) -> np.ndarray:
    """将 [0,1] 的置信度调亮。
    method: 'affine' | 'gamma' | 'both'
      - affine: conf' = conf * scale + offset
      - gamma: conf' = conf ** gamma (gamma < 1 -> brighter)
      - both: 先 affine 再 gamma
    返回值裁剪到 [0,1]
    """
    x = conf.astype(np.float32)
    if method not in ('affine', 'gamma', 'both'):
        raise ValueError('method must be affine|gamma|both')
    if method in ('affine', 'both'):
        x = x * float(scale) + float(offset)
    if method in ('gamma', 'both'):
        # 防止 0 ** gamma 时数值问题
        x = np.clip(x, 1e-8, 1.0)
        x = np.power(x, float(gamma))
    x = np.clip(x, 0.0, 1.0)
    return x


def make_heatmap(conf: np.ndarray, cmap: str = 'jet') -> np.ndarray:
    # optional: produce heatmap (BGR uint8)
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm
    norm = np.clip(conf, 0.0, 1.0)
    cmapf = cm.get_cmap(cmap)
    rgba = cmapf(norm)  # (H,W,4) float in 0..1
    rgb = (rgba[:, :, :3] * 255.0).astype(np.uint8)
    # convert RGB->BGR for cv2
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def main():
    ap = argparse.ArgumentParser(description='将置信度图整体调亮(白化)以便可视化')
    ap.add_argument('--in', dest='inp', required=True, help='输入置信度图(PNG/EXR)或 .npy')
    ap.add_argument('--out', required=False, help='输出 PNG 路径（默认在输入旁添加 _white.png）')
    ap.add_argument('--method', choices=['affine', 'gamma', 'both'], default='both')
    ap.add_argument('--scale', type=float, default=3.0, help='affine 缩放因子')
    ap.add_argument('--offset', type=float, default=0.0, help='affine 偏移')
    ap.add_argument('--gamma', type=float, default=0.6, help='伽马校正，<1 提亮')
    ap.add_argument('--save_heatmap', action='store_true', help='同时保存伪彩图 heatmap (BGR PNG)')
    args = ap.parse_args()

    conf = read_conf(args.inp)
    conf_out = brighten(conf, method=args.method, scale=args.scale, offset=args.offset, gamma=args.gamma)

    out_path = args.out
    if not out_path:
        stem = os.path.splitext(os.path.basename(args.inp))[0]
        out_dir = os.path.dirname(args.inp)
        out_path = os.path.join(out_dir, f"{stem}_white.png")

    write_conf_png(out_path, conf_out)
    print(f"保存 -> {out_path}")

    if args.save_heatmap:
        hm = make_heatmap(conf_out)
        hm_path = os.path.splitext(out_path)[0] + '_heatmap.png'
        cv2.imwrite(hm_path, hm)
        print(f"Heatmap 保存 -> {hm_path}")


if __name__ == '__main__':
    main()
