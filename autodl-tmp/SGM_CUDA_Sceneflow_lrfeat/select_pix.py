#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
select_pix.py
==============

用途: 以置信度图为掩码, 将视差图中置信度低于阈值的像素置为 0。

输入:
- --disp  视差图路径(可为 uint16: 值=disp*256，或 float)
- --conf  置信度图路径(通常 uint8 0~255 或 float 0~1)

参数:
- --thr         阈值(默认 128). 若 --unit=auto: 根据置信度 dtype 自动解释
- --unit        阈值单位: auto | abs | ratio
				 abs: 按置信度原位深, 如 uint8 的 128
				 ratio: 0~1 之间的小数; 会按位深换算
- --resize      当两图尺寸不一致时的处理: none | to_disp | to_conf
- --output      输出视差路径(默认: 在视差同目录生成 *_masked.{png|tiff})

示例:
  python select_pix.py \
	--disp /root/autodl-tmp/3.bike/pred_disp/disp_left/1731744244.846133.png \
	--conf /root/autodl-tmp/3.bike/bike_lr_conf_predict/confidence_pred/1731744244.846133.png \
	--thr 128 --unit abs
"""
import os
import argparse
from typing import Tuple

import cv2
import numpy as np


def read_any_gray(path: str) -> np.ndarray:
	img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
	if img is None:
		raise RuntimeError(f"无法读取图像: {path}")
	if img.ndim == 3:
		img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
	return img


def ensure_same_size(a: np.ndarray, b: np.ndarray, mode: str) -> Tuple[np.ndarray, np.ndarray]:
	if a.shape == b.shape:
		return a, b
	if mode == 'to_disp':
		b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_LINEAR)
		return a, b
	if mode == 'to_conf':
		a = cv2.resize(a, (b.shape[1], b.shape[0]), interpolation=cv2.INTER_LINEAR)
		return a, b
	raise ValueError(f"尺寸不一致: {a.shape} vs {b.shape}，请使用 --resize to_disp/to_conf")


def compute_threshold(conf: np.ndarray, thr: float, unit: str) -> float:
	unit = unit.lower()
	if unit == 'auto':
		if np.issubdtype(conf.dtype, np.integer):
			return float(thr)
		else:
			return float(thr)  # 假设已在 0~1
	if unit == 'abs':
		return float(thr)
	if unit == 'ratio':
		if np.issubdtype(conf.dtype, np.integer):
			info = np.iinfo(conf.dtype)
			return float(thr) * float(info.max)
		else:
			return float(thr)
	raise ValueError("--unit 仅支持 auto|abs|ratio")


def auto_output_path(disp_path: str, vis: np.ndarray, out: str | None) -> str:
	if out and out.strip():
		root, ext = os.path.splitext(out)
		if ext == '':
			ext = '.tiff' if vis.dtype.kind == 'f' else '.png'
			out = root + ext
		return out
	stem, _ = os.path.splitext(disp_path)
	ext = '.tiff' if vis.dtype.kind == 'f' else '.png'
	return stem + '_masked' + ext


def main():
	ap = argparse.ArgumentParser(description='以置信度阈值过滤视差: 低于阈值的像素置 0')
	ap.add_argument('--disp', required=True, help='视差图路径 (uint16 disp*256 或 float)')
	ap.add_argument('--conf', required=True, help='置信度图路径 (uint8 0-255 或 float 0-1)')
	ap.add_argument('--thr', type=float, default=128.0, help='阈值')
	ap.add_argument('--unit', choices=['auto', 'abs', 'ratio'], default='auto', help='阈值单位')
	ap.add_argument('--resize', choices=['none', 'to_disp', 'to_conf'], default='to_disp', help='尺寸不一致时的缩放方式')
	ap.add_argument('--output', default=None, help='输出视差路径')
	args = ap.parse_args()

	disp = read_any_gray(args.disp)
	conf = read_any_gray(args.conf)

	disp, conf = ensure_same_size(disp, conf, args.resize if args.resize != 'none' else 'to_disp')
	thr_val = compute_threshold(conf, args.thr, args.unit)

	# 构建掩码: conf < thr => 置零
	mask_bad = conf.astype(np.float32) < float(thr_val)
	out = disp.copy()
	out[mask_bad] = 0

	out_path = auto_output_path(args.disp, out, args.output)
	out_dir = os.path.dirname(out_path)
	if out_dir and not os.path.isdir(out_dir):
		os.makedirs(out_dir, exist_ok=True)

	ok = cv2.imwrite(out_path, out)
	if not ok:
		raise RuntimeError(f"保存失败: {out_path}")

	ratio_bad = float(mask_bad.mean()) * 100.0
	print(f"[DONE] 阈值={thr_val:.6g} ({args.unit}), 被置零比例={ratio_bad:.2f}% -> {out_path}")


if __name__ == '__main__':
	main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
choose_pix.py
==============

功能: 显示并导出“像素值高于该图像最大值一半”的区域；
	支持直接对源图做阈值过滤(单通道: 小于阈值置0)。

支持:
- 任意位深(如 uint8/uint16/float)与灰度/彩色图
- 三种模式: overlay(红色高亮) / mask(二值掩码) / filter(阈值过滤，<thr 置0)
- 可选显示和保存
	(输出路径可省略扩展名: 将根据数据类型自动选择 .png 或 .tiff)

用法示例:
	python choose_pix.py --input in.png --mode overlay --output out.png --alpha 0.6 --show
	python choose_pix.py --input in.png --mode filter --output out.png

阈值定义: thr = 0.5 * max(gray)
若图像为彩色, 默认转换为灰度后计算阈值。
"""
import os
import argparse
import numpy as np
import cv2


def to_gray_float(img: np.ndarray) -> np.ndarray:
	"""将输入图像转换为灰度 float32, 保持原始动态范围。
	- 单通道: 直接转 float32
	- 彩色: BGR→GRAY 再转 float32
	"""
	if img.ndim == 2:
		gray = img.astype(np.float32)
	else:
		gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
	return gray


def to_visu_bgr_u8(img: np.ndarray) -> np.ndarray:
	"""将任意图像转换为便于显示/保存的 BGR uint8。
	- 灰度: 线性归一化到 [0,255] 后转三通道
	- 彩色: 各通道分别线性归一化到 [0,255]
	注意: 仅用于可视化, 不改变阈值计算。
	"""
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


def make_overlay(base_bgr_u8: np.ndarray, mask: np.ndarray, alpha: float = 0.6) -> np.ndarray:
	"""在 base 上对 mask 区域进行红色半透明覆盖。
	base_bgr_u8: (H,W,3) uint8
	mask: (H,W) bool
	alpha: 叠加强度 [0,1]
	"""
	res = base_bgr_u8.astype(np.float32)
	idx = mask
	# 将被覆盖区域与红色(0,0,255)混合
	if idx.any():
		res[idx] = (1.0 - alpha) * res[idx] + alpha * np.array([0.0, 0.0, 255.0], dtype=np.float32)
	return np.clip(res, 0, 255).astype(np.uint8)


def run(input_path: str, output_path: str | None, mode: str, alpha: float, show: bool):
	if not os.path.isfile(input_path):
		raise FileNotFoundError(f"输入文件不存在: {input_path}")

	img = cv2.imread(input_path, cv2.IMREAD_UNCHANGED)
	if img is None:
		raise RuntimeError(f"无法读取图像: {input_path}")

	gray = to_gray_float(img)
	max_val = float(gray.max())
	thr = 0.5 * max_val
	mask = gray > thr

	# 输出可视化 / 处理
	if mode == 'mask':
		vis = (mask.astype(np.uint8) * 255)
	elif mode == 'overlay':
		base = to_visu_bgr_u8(img)
		vis = make_overlay(base, mask, alpha)
	elif mode == 'filter':
		# 对源图做阈值过滤: 小于 thr 的像素置0；
		# 单通道将保持原位深；彩色将对每个通道按 mask 置0。
		if img.ndim == 2:
			out = img.copy()
			out[gray < thr] = 0
			vis = out  # 直接保存(支持 uint8/uint16/float -> 建议保存为 PNG/TIFF)
		else:
			out = img.copy()
			out[~mask] = 0
			vis = out
	else:
		raise ValueError("mode 仅支持 'overlay' 或 'mask'")

	# 输出路径
	if output_path is None or output_path.strip() == '':
		stem, _ = os.path.splitext(input_path)
		suffix = 'overlay' if mode == 'overlay' else ('mask' if mode == 'mask' else 'filter')
		output_path = f"{stem}_{suffix}_half.png"
	else:
		# 若未提供扩展名, 根据数据类型自动追加
		root, ext = os.path.splitext(output_path)
		if ext == '':
			if vis.dtype == np.float32 or vis.dtype == np.float64:
				ext = '.tiff'  # 浮点图像优先用 tiff
			else:
				ext = '.png'   # uint8/uint16 等整数类型可用 png
			output_path = root + ext

	# 确保输出目录存在
	out_dir = os.path.dirname(output_path)
	if out_dir and not os.path.isdir(out_dir):
		os.makedirs(out_dir, exist_ok=True)

	# 保存
	ok = cv2.imwrite(output_path, vis)
	if not ok:
		raise RuntimeError(f"保存失败: {output_path}")

	ratio = float(mask.mean()) * 100.0
	print(f"[INFO] max={max_val:.6g}, thr(half)={thr:.6g}, 选中比例={ratio:.2f}% -> {output_path}")

	if show:
		try:
			import matplotlib.pyplot as plt
			plt.figure(figsize=(10, 6))
			if vis.ndim == 2:
				plt.imshow(vis, cmap='gray')
			else:
				plt.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
			plt.title(f"> half max (thr={thr:.2f})")
			plt.axis('off')
			plt.show()
		except Exception as e:
			print("[WARN] 显示失败(可能是无图形界面环境):", e)


def parse_args():
	ap = argparse.ArgumentParser(description='显示像素值高于最大值一半的区域')
	ap.add_argument('--input', required=True, help='输入图像路径')
	ap.add_argument('--output', default=None, help='输出路径，默认在输入同目录生成 *_half.png')
	ap.add_argument('--mode', choices=['overlay', 'mask', 'filter'], default='overlay', help='overlay=红色高亮, mask=二值掩码, filter=小于阈值置0(单通道保持原位深)')
	ap.add_argument('--alpha', type=float, default=0.6, help='overlay 叠加强度 [0,1]')
	ap.add_argument('--show', action='store_true', help='处理后在窗口/绘图中显示')
	return ap.parse_args()


if __name__ == '__main__':
	args = parse_args()
	run(args.input, args.output, args.mode, args.alpha, args.show)

"""
python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/choose_pix.py \
  --input /root/autodl-tmp/3.bike/bike_lr_conf_predict_grad/confidence_pred/1731744057.513313.png \
  --mode filter \
  --output /root/autodl-tmp/3.bike/bike_lr_conf_predict_grad/confidence_filter/1731744057.513313.png

python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/select_pix.py \
  --disp /root/autodl-tmp/3.bike/pred_disp/disp_left/1731744244.846133.png \
  --conf /root/autodl-tmp/3.bike/bike_lr_conf_predict/confidence_pred/1731744244.846133.png \
  --thr 128 \
  --unit abs \
  --resize to_disp \
  --output /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/1731744244.846133_masked.png
"""