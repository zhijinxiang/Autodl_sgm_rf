#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rf_infer_diff8_pfm.py
=====================

用途：使用训练好的 RF（8维特征：diff + k7/k11×3 + 左目梯度）在左右视差与左图上做逐像素推理，输出置信度分数图。

输入：左右视差（PFM 或 NPY，float32），左目图像（用于梯度）。
输出：每幅图一张 float32 NPY 结果（同名），可选保存 PNG 可视化（灰度归一）。

说明：
- 仅内圈（去 1 像素边界）进行有效预测。无效像素（右目采样越界/非有限、左目非有限）与边界将填充为 min(scores_inner)。
"""

import os
import sys
import argparse
import cv2
import numpy as np
import joblib
from tqdm import tqdm

try:
    import cupy as cp
    from cupyx.scipy import ndimage as cpx_ndimg
except Exception as exc:
    print('[FATAL] 需要 cupy 与 cupyx.scipy.ndimage:', exc)
    sys.exit(1)


def list_pfm_sorted(dirpath):
    files = [f for f in os.listdir(dirpath) if f.lower().endswith('.pfm')]
    files.sort()
    return [os.path.join(dirpath, f) for f in files]


def list_npy_sorted(dirpath):
    files = [f for f in os.listdir(dirpath) if f.lower().endswith('.npy')]
    files.sort()
    return [os.path.join(dirpath, f) for f in files]


def pfm_read(path):
    with open(path, 'rb') as f:
        header = f.readline().decode('utf-8').rstrip()
        if header not in ('Pf', 'PF'):
            raise ValueError('Not a PFM file')
        dim_line = f.readline().decode('utf-8').strip()
        while dim_line.startswith('#'):
            dim_line = f.readline().decode('utf-8').strip()
        w, h = map(int, dim_line.split())
        scale = float(f.readline().decode('utf-8').strip())
        endian = '<' if scale < 0 else '>'
        data = f.read()
        channels = 1 if header == 'Pf' else 3
        arr = np.frombuffer(data, dtype=np.dtype(endian + 'f4'))
        arr = arr.reshape((h, w, channels))
        arr = np.flipud(arr)
        if arr.ndim == 3 and arr.shape[2] == 1:
            arr = arr[..., 0]
        elif channels == 3:
            arr = arr[..., 0]
        return arr


def sample_dR_bilinear(dR_gpu: 'cp.ndarray', xr_gpu: 'cp.ndarray', rows_gpu: 'cp.ndarray'):
    H, W = dR_gpu.shape
    j0 = cp.floor(xr_gpu).astype(cp.int32)
    alpha = xr_gpu - j0.astype(cp.float32)
    j1 = j0 + 1
    valid0 = (j0 >= 0) & (j0 < W)
    valid1 = (j1 >= 0) & (j1 < W)
    d0 = cp.zeros_like(xr_gpu, dtype=cp.float32)
    d1 = cp.zeros_like(xr_gpu, dtype=cp.float32)
    d0[valid0] = dR_gpu[rows_gpu[valid0], j0[valid0]]
    d1[valid1] = dR_gpu[rows_gpu[valid1], j1[valid1]]
    smpl = cp.zeros_like(xr_gpu, dtype=cp.float32)
    both = valid0 & valid1
    smpl[both] = (1.0 - alpha[both]) * d0[both] + alpha[both] * d1[both]
    only0 = valid0 & (~valid1)
    only1 = valid1 & (~valid0)
    smpl[only0] = d0[only0]
    smpl[only1] = d1[only1]
    valid_any = valid0 | valid1
    return smpl, valid_any


def compute_diff_and_valid(dL_gpu: 'cp.ndarray', dR_gpu: 'cp.ndarray'):
    H, W = dL_gpu.shape
    xs = cp.arange(W, dtype=cp.float32)[None, :].repeat(H, axis=0)
    rows = cp.arange(H, dtype=cp.int32)[:, None].repeat(W, axis=1)
    xr = xs - dL_gpu
    dR_smpl, valid = sample_dR_bilinear(dR_gpu, xr, rows)
    diff = dL_gpu + dR_smpl
    valid = valid & cp.isfinite(dL_gpu) & cp.isfinite(dR_smpl)
    return diff, valid


def compute_window_stats(diff_gpu: 'cp.ndarray', k: int):
    med_k = cpx_ndimg.median_filter(diff_gpu, size=k, mode='reflect')
    med_diff = cp.abs(diff_gpu - med_k)
    mean_k = cpx_ndimg.uniform_filter(diff_gpu, size=k, mode='reflect')
    mean2_k = cpx_ndimg.uniform_filter(diff_gpu * diff_gpu, size=k, mode='reflect')
    var_k = cp.maximum(mean2_k - mean_k * mean_k, 0.0)
    std_k = cp.sqrt(var_k + 1e-6)
    max_k = cpx_ndimg.maximum_filter(diff_gpu, size=k, mode='reflect')
    min_k = cpx_ndimg.minimum_filter(diff_gpu, size=k, mode='reflect')
    range_k = cp.maximum(max_k - min_k, 0.0)
    return med_diff, std_k, range_k


def compute_grad_mag_gpu(img_u8: np.ndarray) -> 'cp.ndarray':
    # 将图像搬到 GPU 并转灰度（BGR -> Gray）
    img = img_u8
    if img.dtype != np.float32:
        img = img.astype(np.float32)
    gpu = cp.asarray(img)
    if gpu.ndim == 3 and gpu.shape[2] == 3:
        # BGR 排列：Gray = 0.114*B + 0.587*G + 0.299*R
        b = gpu[..., 0]
        g = gpu[..., 1]
        r = gpu[..., 2]
        gray = 0.114 * b + 0.587 * g + 0.299 * r
    elif gpu.ndim == 2:
        gray = gpu
    else:
        # 非预期通道数，退化到单通道
        gray = gpu[..., 0]

    # Sobel 3x3（GPU）
    gx = cpx_ndimg.sobel(gray, axis=1, mode='reflect')
    gy = cpx_ndimg.sobel(gray, axis=0, mode='reflect')
    mag = cp.sqrt(gx * gx + gy * gy)
    return mag.astype(cp.float32)


def build_feature_map(dL_f32: np.ndarray, dR_f32: np.ndarray, img_u8: np.ndarray) -> ('cp.ndarray', 'cp.ndarray'):
    dL_gpu = cp.asarray(dL_f32.astype(np.float32), dtype=cp.float32)
    dR_gpu = cp.asarray(dR_f32.astype(np.float32), dtype=cp.float32)

    diff, valid = compute_diff_and_valid(dL_gpu, dR_gpu)
    md7, sd7, rg7 = compute_window_stats(diff, 7)
    md11, sd11, rg11 = compute_window_stats(diff, 11)

    mag_gpu = compute_grad_mag_gpu(img_u8)

    feat_full = cp.concatenate([
        diff[..., None],
        md7[..., None], sd7[..., None], rg7[..., None],
        md11[..., None], sd11[..., None], rg11[..., None],
        mag_gpu[..., None]
    ], axis=-1)  # (H,W,8)
    return feat_full, valid


def read_pairs(left_list, right_dir, img_dir):
    pairs = []
    for lp in left_list:
        name = os.path.basename(lp)
        rp = os.path.join(right_dir, name)
        if not os.path.exists(rp):
            continue
        stem = os.path.splitext(name)[0]
        ip = None
        cand = os.path.join(img_dir, stem + '.png')
        if not os.path.exists(cand):
            cand = os.path.join(img_dir, name)
        if os.path.exists(cand):
            ip = cand
        else:
            cand2 = os.path.join(img_dir, stem + '.jpg')
            if os.path.exists(cand2):
                ip = cand2
        if ip is None:
            continue
        pairs.append((lp, rp, ip, stem))
    return pairs


def save_png_norm(path_png: str, arr_f32: np.ndarray):
    if arr_f32.size == 0:
        return
    a = arr_f32.copy()
    vmin = np.percentile(a, 2.0)
    vmax = np.percentile(a, 98.0)
    if vmax <= vmin:
        vmax = vmin + 1.0
    a = np.clip((a - vmin) / (vmax - vmin), 0.0, 1.0)
    img = (a * 255.0).astype(np.uint8)
    cv2.imwrite(path_png, img)


def main():
    ap = argparse.ArgumentParser(description='RF 推理（8维：diff + k7/k11×3 + 左目梯度）')
    # 输入源（二选一）：PFM 目录 或 NPY 目录
    ap.add_argument('--disp_left_pfm_dir', default=None)
    ap.add_argument('--disp_right_pfm_dir', default=None)
    ap.add_argument('--disp_left_npy_dir', default=None)
    ap.add_argument('--disp_right_npy_dir', default=None)
    ap.add_argument('--left_image_dir', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--gpu_id', type=int, default=0)
    ap.add_argument('--mmap-npy', action='store_true')
    ap.add_argument('--save_png', action='store_true')
    ap.add_argument('--max_images', type=int, default=0, help='>0 时仅处理前 N 张')
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    cp.cuda.Device(args.gpu_id).use()
    rf = joblib.load(args.model)

    use_npy = (args.disp_left_npy_dir is not None) and (args.disp_right_npy_dir is not None)
    use_pfm = (args.disp_left_pfm_dir is not None) and (args.disp_right_pfm_dir is not None)
    if not (use_npy or use_pfm):
        raise RuntimeError('请提供 PFM 目录或 NPY 目录（左右需成对）')

    if use_npy:
        left_list = list_npy_sorted(args.disp_left_npy_dir)
        right_dir = args.disp_right_npy_dir
    else:
        left_list = list_pfm_sorted(args.disp_left_pfm_dir)
        right_dir = args.disp_right_pfm_dir

    pairs = read_pairs(left_list, right_dir, args.left_image_dir)
    if args.max_images and args.max_images > 0:
        pairs = pairs[:args.max_images]
    if not pairs:
        raise RuntimeError('未找到匹配的 左/右/图像')

    for lp, rp, ip, stem in tqdm(pairs, desc='推理', ncols=100):
        if use_npy:
            dL = np.load(lp, mmap_mode='r' if args.mmap_npy else None).astype(np.float32)
            dR = np.load(rp, mmap_mode='r' if args.mmap_npy else None).astype(np.float32)
        else:
            dL = pfm_read(lp).astype(np.float32)
            dR = pfm_read(rp).astype(np.float32)
        if dL is None or dR is None or dL.shape != dR.shape:
            continue
        H, W = dL.shape
        if H < 3 or W < 3:
            continue

        img_u8 = cv2.imread(ip, cv2.IMREAD_UNCHANGED)
        if img_u8 is None:
            continue

        feat_full, valid = build_feature_map(dL, dR, img_u8)
        inner = feat_full[1:H-1, 1:W-1]
        valid_inner = valid[1:H-1, 1:W-1]

        X = inner[valid_inner]
        if X.shape[0] == 0:
            # 直接输出全常数（0）
            full = np.zeros((H, W), dtype=np.float32)
            np.save(os.path.join(args.out_dir, stem + '.npy'), full)
            if args.save_png:
                save_png_norm(os.path.join(args.out_dir, stem + '.png'), full)
            continue

        y_pred = rf.predict(X)  # 期望返回 cupy.ndarray 或可被 cupy 接受
        # 统一为 GPU 数组
        if hasattr(y_pred, '__cuda_array_interface__'):
            y_pred_gpu = y_pred
        else:
            try:
                y_pred_gpu = cp.asarray(y_pred)
            except Exception:
                y_pred_gpu = cp.asarray(np.asarray(y_pred))

        # 在 GPU 上回填
        fill_val = cp.min(y_pred_gpu)
        out_gpu = cp.full((H-2, W-2), fill_val, dtype=cp.float32)
        mask_gpu = valid_inner
        out_gpu[mask_gpu] = y_pred_gpu

        # 拼回边界（边界填充为最小值）并落盘
        full_gpu = cp.full((H, W), cp.min(out_gpu), dtype=cp.float32)
        full_gpu[1:H-1, 1:W-1] = out_gpu
        full = full_gpu.get()

        np.save(os.path.join(args.out_dir, stem + '.npy'), full)
        if args.save_png:
            save_png_norm(os.path.join(args.out_dir, stem + '.png'), full)

    print('[DONE] 推理完成 ->', args.out_dir)


if __name__ == '__main__':
    main()

"""
示例（NPY 目录）：
python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/pfm/rf_infer_diff8_pfm.py \
    --disp_left_npy_dir  /root/autodl-tmp/给文浩用于跑mask/1.chairloopeuroc/disp_pfm/disp_left_npy \
    --disp_right_npy_dir /root/autodl-tmp/给文浩用于跑mask/1.chairloopeuroc/disp_pfm/disp_right_npy \
    --left_image_dir     /root/autodl-tmp/给文浩用于跑mask/1.chairloopeuroc/cam0/data \
    --model              /root/autodl-tmp/Sceneflow/rf_tro/rf_diff8.pkl \
    --out_dir            /root/autodl-tmp/给文浩用于跑mask/1.chairloopeuroc/rf_infer_diff8_pfm \
    --gpu_id 0 --mmap-npy --save_png --max_images 100
    效果一般

示例（PFM 目录）：
python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/pfm/rf_infer_diff8_pfm.py \
    --disp_left_pfm_dir  /path/to/disp_left_pfm \
    --disp_right_pfm_dir /path/to/disp_right_pfm \
    --left_image_dir     /path/to/left_imgs \
    --model              /root/autodl-tmp/Sceneflow/rf_tro/rf_diff8.pkl \
    --out_dir            /root/autodl-tmp/output/diff8_scores \
    --gpu_id 0 --save_png
"""
