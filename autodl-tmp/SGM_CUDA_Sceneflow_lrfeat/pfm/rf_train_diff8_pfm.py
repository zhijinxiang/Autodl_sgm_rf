#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rf_train_diff8_pfm.py
=====================

用途：使用“左右目视差差值”构建 8 维特征并训练 cuML RF 回归器。

特征定义（8维）：
- 1: diff = dL + dR(x - dL)（右目为 x_r - x_l，理论一致时 diff≈0）
- 3: k=7 的窗口统计（在 diff 图上）：|diff - median_k7|, std_k7, range_k7
- 3: k=11 的窗口统计（在 diff 图上）：|diff - median_k11|, std_k11, range_k11
- 1: 左目原图像梯度幅值（Sobel 3x3，像素级，不做均值）

输入视差支持 PFM 或 NPY（float32，NPY 需与 PFM相同坐标与单位）。
训练目标 y: -|dL - disp_gt_left|，与历史脚本一致，回归“置信度分数”。

注意：
- 仅使用图像内圈（去 1 像素边界）参与训练，以避免双线性采样边界效应。
- 无效采样（右目越界或非有限值、左目非有限）将被丢弃，不参与训练。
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

try:
    from cuml.ensemble import RandomForestRegressor
except Exception as exc:
    print('[FATAL] 需要 cuML RandomForestRegressor:', exc)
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

    feats = [
        diff[..., None],
        md7[..., None], sd7[..., None], rg7[..., None],
        md11[..., None], sd11[..., None], rg11[..., None],
    ]

    mag_gpu = compute_grad_mag_gpu(img_u8)
    feats.append(mag_gpu[..., None])

    feat_full = cp.concatenate(feats, axis=-1)  # (H,W,8)
    return feat_full, valid


def read_matching_paths(left_list, right_dir, gt_dir, img_dir):
    pairs = []
    for lp in left_list:
        name = os.path.basename(lp)
        rp = os.path.join(right_dir, name)
        if not os.path.exists(rp):
            continue
        stem = os.path.splitext(name)[0]
        pfm1 = os.path.join(gt_dir, stem + '.pfm')
        pfm2 = os.path.join(gt_dir, stem + '.PFM')
        gp = pfm1 if os.path.exists(pfm1) else (pfm2 if os.path.exists(pfm2) else None)
        if gp is None:
            continue
        ip = None
        cand = os.path.join(img_dir, stem + '.png')
        if not os.path.exists(cand):
            cand = os.path.join(img_dir, name)
        if os.path.exists(cand):
            ip = cand
        else:
            # 允许 jpg
            cand2 = os.path.join(img_dir, stem + '.jpg')
            if os.path.exists(cand2):
                ip = cand2
        if ip is None:
            continue
        pairs.append((lp, rp, gp, ip))
    return pairs


def main():
    ap = argparse.ArgumentParser(description='RF 训练（8维：diff + 窗口k7/k11×3 + 左目梯度）')
    # 输入源（二选一）：PFM 目录 或 NPY 目录
    ap.add_argument('--disp_left_pfm_dir', default=None)
    ap.add_argument('--disp_right_pfm_dir', default=None)
    ap.add_argument('--disp_left_npy_dir', default=None)
    ap.add_argument('--disp_right_npy_dir', default=None)
    ap.add_argument('--gt_pfm_dir', required=True)
    ap.add_argument('--left_image_dir', required=True)
    ap.add_argument('--out_model', required=True)
    ap.add_argument('--gpu_id', type=int, default=0)
    ap.add_argument('--n_estimators', type=int, default=200)
    ap.add_argument('--max_depth', type=int, default=16)
    ap.add_argument('--n_streams', type=int, default=8)
    ap.add_argument('--mmap-npy', action='store_true', help='当使用 .npy 输入时以 mmap 方式加载以降低内存峰值')
    args = ap.parse_args()

    cp.cuda.Device(args.gpu_id).use()

    use_npy = (args.disp_left_npy_dir is not None) and (args.disp_right_npy_dir is not None)
    use_pfm = (args.disp_left_pfm_dir is not None) and (args.disp_right_pfm_dir is not None)
    if not (use_npy or use_pfm):
        raise RuntimeError('请提供 PFM 目录或 NPY 目录（左右需成对）')

    if use_npy:
        left_list = list_npy_sorted(args.disp_left_npy_dir)
        if not left_list:
            raise RuntimeError('左视差目录无 NPY')
        pairs = read_matching_paths(left_list, args.disp_right_npy_dir, args.gt_pfm_dir, args.left_image_dir)
    else:
        left_list = list_pfm_sorted(args.disp_left_pfm_dir)
        if not left_list:
            raise RuntimeError('左视差目录无 PFM')
        pairs = read_matching_paths(left_list, args.disp_right_pfm_dir, args.gt_pfm_dir, args.left_image_dir)
    if not pairs:
        raise RuntimeError('未找到匹配的 左/右/GT/图像')

    X_parts = []
    y_parts = []
    ok = 0
    for lp, rp, gp, ip in tqdm(pairs, desc='构建特征', ncols=100):
        if use_npy:
            dL = np.load(lp, mmap_mode='r' if args.mmap_npy else None).astype(np.float32)
            dR = np.load(rp, mmap_mode='r' if args.mmap_npy else None).astype(np.float32)
        else:
            dL = pfm_read(lp).astype(np.float32)
            dR = pfm_read(rp).astype(np.float32)
        if dL is None or dR is None:
            continue
        if dL.shape != dR.shape:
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

        gt = pfm_read(gp).astype(np.float32)
        if gt.shape != (H, W):
            continue
        gt_inner = gt[1:H-1, 1:W-1]

        # 在 GPU 上计算目标：-abs(dL - gt)
        dL_inner_gpu = cp.asarray(dL[1:H-1, 1:W-1], dtype=cp.float32)
        gt_inner_gpu = cp.asarray(gt_inner, dtype=cp.float32)
        diff_gt_gpu = -cp.abs(dL_inner_gpu - gt_inner_gpu)

        # 仅保留有效样本
        mask = cp.asarray(valid_inner, dtype=cp.bool_)
        if mask.sum() == 0:
            continue
        X_sel = feat_full[1:H-1, 1:W-1][mask]
        y_sel = diff_gt_gpu[mask]

        X_parts.append(X_sel)
        y_parts.append(y_sel)
        ok += 1

    if ok == 0:
        raise RuntimeError('无有效样本用于训练')

    X = cp.concatenate(X_parts, axis=0)
    y = cp.concatenate(y_parts, axis=0)

    feat_names = ['diff', 'med_diff_k7', 'std_k7', 'range_k7', 'med_diff_k11', 'std_k11', 'range_k11', 'grad_mag']
    print('[INFO] 特征列:')
    print(', '.join(feat_names))
    print('[INFO] 训练样本数:', int(X.shape[0]), '维度:', int(X.shape[1]))

    rf = RandomForestRegressor(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        n_streams=args.n_streams,
        bootstrap=True,
        n_bins=16,
    )
    rf.fit(X, y)
    joblib.dump(rf, args.out_model)
    print('[DONE] 已保存模型 ->', args.out_model)


if __name__ == '__main__':
    main()

"""
示例（NPY 目录）：
python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/pfm/rf_train_diff8_pfm.py \
    --disp_left_npy_dir  /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/driving_111_lr/driving_111_lr_256_pfm/disp_left_npy \
    --disp_right_npy_dir /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/driving_111_lr/driving_111_lr_256_pfm/disp_right_npy \
    --gt_pfm_dir         /root/autodl-tmp/Sceneflow/driving_disparity/disparity/15mm_focallength/scene_backwards/fast/left \
    --left_image_dir     /root/autodl-tmp/Sceneflow/driving_frames_finalpass/frames_finalpass/15mm_focallength/scene_backwards/fast/left \
    --out_model          /root/autodl-tmp/Sceneflow/rf_tro/rf_diff8.pkl \
    --gpu_id 0 --n_estimators 300 --max_depth 18 --n_streams 8 --mmap-npy

示例（PFM 目录）：
python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/pfm/rf_train_diff8_pfm.py \
    --disp_left_pfm_dir  /path/to/disp_left_pfm \
    --disp_right_pfm_dir /path/to/disp_right_pfm \
    --gt_pfm_dir         /path/to/gt_left_pfm \
    --left_image_dir     /path/to/left_imgs \
    --out_model          /root/autodl-tmp/Sceneflow/rf_tro/rf_diff8.pkl \
    --gpu_id 0 --n_estimators 300 --max_depth 18 --n_streams 8
"""
