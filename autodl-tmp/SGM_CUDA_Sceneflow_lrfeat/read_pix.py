#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
read_pix.py
===========

功能: 打开图像, 鼠标点击任意位置, 在终端与窗口上显示该点像素值。

特点:
- 支持灰度/彩色, 任意位深 (uint8/uint16/float)
- 保留原始像素用于读数, 显示画面会做可视化归一化
- 左键添加标记并显示值, 右键清除所有标记
- 按 's' 保存当前带标注的截图, 按 'q' 退出

用法:
    python read_pix.py --input your_image.png                # GUI 可点击
    python read_pix.py --input your_image.png --coords "10,20;100,200"  # 无 GUI 也可
    python read_pix.py --input your_image.png --coords "10,20" --save_overlay out.png
"""
import os
import sys
import argparse
from typing import Tuple, List

import cv2
import numpy as np


def to_visu_bgr_u8(img: np.ndarray) -> np.ndarray:
    """将任意图像转换为便于显示/叠加的 BGR uint8 可视版本。"""
    if img.ndim == 2:
        arr = img.astype(np.float32)
        mn, mx = float(arr.min()), float(arr.max())
        if mx > mn:
            arr = (arr - mn) / (mx - mn) * 255.0
        else:
            arr = np.zeros_like(arr)
        u8 = np.clip(arr, 0, 255).astype(np.uint8)
        return cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)
    else:
        # 彩色: 各通道独立线性拉伸
        chs = []
        for c in range(img.shape[2]):
            ch = img[..., c].astype(np.float32)
            mn, mx = float(ch.min()), float(ch.max())
            if mx > mn:
                ch = (ch - mn) / (mx - mn) * 255.0
            else:
                ch = np.zeros_like(ch)
            chs.append(np.clip(ch, 0, 255).astype(np.uint8))
        return cv2.merge(chs)


def value_str(px: np.ndarray) -> str:
    """将像素值转为易读字符串。px 可能是标量或一维数组。"""
    if np.isscalar(px):
        v = float(px)
        if isinstance(px, (np.integer,)):
            return f"{int(v)}"
        return f"{v:.6g}"
    arr = np.array(px).astype(np.float64).ravel()
    if np.issubdtype(arr.dtype, np.integer):
        return f"[{', '.join(str(int(x)) for x in arr)}]"
    return f"[{', '.join(f'{x:.6g}' for x in arr)}]"


def clamp_point(x: int, y: int, w: int, h: int) -> Tuple[int, int]:
    x = max(0, min(x, w - 1))
    y = max(0, min(y, h - 1))
    return x, y


def parse_coords(text: str) -> List[Tuple[int, int]]:
    pairs: List[Tuple[int, int]] = []
    if not text:
        return pairs
    for token in text.split(';'):
        token = token.strip()
        if not token:
            continue
        if ',' in token:
            xs, ys = token.split(',', 1)
        else:
            xs, ys = token.split()  # 支持空格分隔
        pairs.append((int(float(xs)), int(float(ys))))
    return pairs


def draw_points(vis_base: np.ndarray, points: List[Tuple[int, int, str]], radius: int, font_scale: float) -> np.ndarray:
    vis = vis_base.copy()
    H, W = vis.shape[:2]
    for (x, y, txt) in points:
        cv2.circle(vis, (x, y), radius, (0, 0, 255), -1)
        tx, ty = min(x + 8, W - 1), max(0, y - 8)
        cv2.putText(vis, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 50, 50), 1, cv2.LINE_AA)
    return vis


def run(path: str, coords_text: str | None = None, save_overlay: str | None = None, radius: int = 3, font_scale: float = 0.5):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"输入文件不存在: {path}")

    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError(f"无法读取图像: {path}")

    H, W = img.shape[:2]
    vis_base = to_visu_bgr_u8(img)
    vis = vis_base.copy()

    # 优先尝试 GUI 交互；若不可用，回退到无 GUI 模式
    try:
        win = f"read_pix - {os.path.basename(path)} (W:{W}, H:{H})"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, min(W, 1280), min(H, 720))

        points: List[Tuple[int, int, str]] = []

        def on_mouse(event, x, y, flags, userdata):
            nonlocal vis, points
            if event == cv2.EVENT_LBUTTONDOWN:
                x0, y0 = clamp_point(x, y, W, H)
                px = img[y0, x0]
                txt = f"({x0},{y0}) {value_str(px)}"
                print(txt)
                points.append((x0, y0, txt))
            elif event == cv2.EVENT_RBUTTONDOWN:
                points = []

        cv2.setMouseCallback(win, on_mouse)

        print("说明: 左键添加标记并打印像素值；右键清除；按 s 保存截图，q 退出。")

        while True:
            vis = draw_points(vis_base, points, radius, font_scale)
            cv2.imshow(win, vis)
            key = cv2.waitKey(20) & 0xFF
            if key == ord('q'):
                break
            if key == ord('s'):
                stem, _ = os.path.splitext(path)
                out_path = stem + '_readpix_overlay.png'
                ok = cv2.imwrite(out_path, vis)
                if ok:
                    print(f"保存截图 -> {out_path}")
                else:
                    print("[WARN] 保存截图失败")

        cv2.destroyAllWindows()
        return
    except cv2.error as e:
        print("[WARN] GUI 不可用，切换到无窗口模式:", e)

    # 无 GUI 模式: 使用坐标列表或标准输入交互
    points: List[Tuple[int, int, str]] = []
    coords = parse_coords(coords_text) if coords_text else []
    if not coords:
        print("输入坐标(格式: x y)，每行一对；输入 q 退出：")
        for line in sys.stdin:
            line = line.strip()
            if not line or line.lower() == 'q':
                break
            try:
                xs, ys = line.replace(',', ' ').split()
                coords.append((int(float(xs)), int(float(ys))))
            except Exception:
                print("格式错误，请输入: x y 或 x,y")
                continue

    for (x, y) in coords:
        x0, y0 = clamp_point(x, y, W, H)
        px = img[y0, x0]
        txt = f"({x0},{y0}) {value_str(px)}"
        print(txt)
        points.append((x0, y0, txt))

    if save_overlay:
        vis = draw_points(vis_base, points, radius, font_scale)
        ok = cv2.imwrite(save_overlay, vis)
        if ok:
            print(f"保存截图 -> {save_overlay}")
        else:
            print("[WARN] 保存截图失败")


def parse_args():
    ap = argparse.ArgumentParser(description='鼠标点击显示像素值')
    ap.add_argument('--input', required=True, help='输入图像路径')
    ap.add_argument('--coords', default=None, help='无 GUI 模式下的坐标列表: "x1,y1;x2,y2" 或空格分隔')
    ap.add_argument('--save_overlay', default=None, help='将标注结果保存到此路径(无 GUI 模式也可用)')
    ap.add_argument('--radius', type=int, default=3, help='标记半径')
    ap.add_argument('--font_scale', type=float, default=0.5, help='文字缩放')
    return ap.parse_args()


if __name__ == '__main__':
    args = parse_args()
    run(args.input, args.coords, args.save_overlay, args.radius, args.font_scale)

"""
python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/read_pix.py \
    --input /root/autodl-tmp/3.bike/bike_lr_conf_predict_grad/confidence_pred/1731744057.513313.png
"""