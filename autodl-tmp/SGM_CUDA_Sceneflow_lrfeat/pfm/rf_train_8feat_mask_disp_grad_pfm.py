#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rf_train_8feat_mask_disp_grad_pfm.py
===================================

用途：使用 8 维特征训练 cuML RF：
- 1: cross_lr = -|dL + dR(x - dL)|
- 1: mask_invalid（float，1 表示无效）
- 4: dL 的窗口统计（k=7/11，每窗 2 维：|dL-median_k|, range_k）
- 1: 当前左目视差 dL
- 1: 左目梯度幅值（Sobel 3x3），像素级特征

输入：左右视差 (PFM/NPY float32) 与左目 GT 视差 (PFM float32) 以及左目图像（用于梯度）。
目标：y = -|dL - gt_left|（与原 TRO 训练一致）。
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
        return arr.astype(np.float32)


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
    smpl[valid0 & (~valid1)] = d0[valid0 & (~valid1)]
    smpl[(~valid0) & valid1] = d1[(~valid0) & valid1]
    valid_any = valid0 | valid1
    return smpl, valid_any


def compute_grad_mag_gpu(img_u8: np.ndarray) -> 'cp.ndarray':
    img = img_u8
    if img.dtype != np.float32:
        img = img.astype(np.float32)
    gpu = cp.asarray(img)
    if gpu.ndim == 3 and gpu.shape[2] == 3:
        b = gpu[..., 0]; g = gpu[..., 1]; r = gpu[..., 2]
        gray = 0.114 * b + 0.587 * g + 0.299 * r
    elif gpu.ndim == 2:
        gray = gpu
    else:
        gray = gpu[..., 0]
    gx = cpx_ndimg.sobel(gray, axis=1, mode='reflect')
    gy = cpx_ndimg.sobel(gray, axis=0, mode='reflect')
    mag = cp.sqrt(gx * gx + gy * gy)
    return mag.astype(cp.float32)


def build_feature_map_8(dL_f32: np.ndarray, dR_f32: np.ndarray, img_u8: np.ndarray) -> ('cp.ndarray', 'cp.ndarray'):
    H, W = dL_f32.shape
    feats = cp.empty((H, W, 8), dtype=cp.float32)

    dL_gpu = cp.asarray(dL_f32, dtype=cp.float32)
    dR_gpu = cp.asarray(dR_f32, dtype=cp.float32)

    xs = cp.arange(W, dtype=cp.float32)[None, :].repeat(H, axis=0)
    rows = cp.arange(H, dtype=cp.int32)[:, None].repeat(W, axis=1)
    xr = xs - dL_gpu
    dR_smpl, valid_lr = sample_dR_bilinear(dR_gpu, xr, rows)
    cross = -cp.abs(dL_gpu + dR_smpl)
    mask_invalid = (
        (~valid_lr)
        | (~cp.isfinite(dR_smpl))
        | (~cp.isfinite(dL_gpu))
        | (dL_gpu <= 0)
    )
    feats[..., 0] = cross
    feats[..., 1] = mask_invalid.astype(cp.float32)

    # k=7
    med7 = cpx_ndimg.median_filter(dL_gpu, size=7, mode='reflect')
    mdiff7 = cp.abs(dL_gpu - med7)
    max7 = cpx_ndimg.maximum_filter(dL_gpu, size=7, mode='reflect')
    min7 = cpx_ndimg.minimum_filter(dL_gpu, size=7, mode='reflect')
    rng7 = cp.maximum(max7 - min7, 0.0)
    feats[..., 2] = mdiff7
    feats[..., 3] = rng7

    # k=11
    med11 = cpx_ndimg.median_filter(dL_gpu, size=11, mode='reflect')
    mdiff11 = cp.abs(dL_gpu - med11)
    max11 = cpx_ndimg.maximum_filter(dL_gpu, size=11, mode='reflect')
    min11 = cpx_ndimg.minimum_filter(dL_gpu, size=11, mode='reflect')
    rng11 = cp.maximum(max11 - min11, 0.0)
    feats[..., 4] = mdiff11
    feats[..., 5] = rng11

    # 当前视差 + 左目梯度
    feats[..., 6] = dL_gpu
    grad_gpu = compute_grad_mag_gpu(img_u8)
    feats[..., 7] = grad_gpu

    return feats, mask_invalid


def read_matching_paths(left_list, right_dir, gt_dir, img_dir):
    pairs = []
    for lp in left_list:
        name = os.path.basename(lp)
        rp = os.path.join(right_dir, name)
        if not os.path.exists(rp):
            continue
        stem = os.path.splitext(name)[0]
        gp1 = os.path.join(gt_dir, stem + '.pfm')
        gp2 = os.path.join(gt_dir, stem + '.PFM')
        gp = gp1 if os.path.exists(gp1) else (gp2 if os.path.exists(gp2) else None)
        if gp is None:
            continue
        # 图像匹配 png/jpg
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
        pairs.append((lp, rp, gp, ip))
    return pairs


def main():
    ap = argparse.ArgumentParser(description='RF 训练（8维：cross + mask + k7/11(|med|,range) + disp + grad）')
    ap.add_argument('--disp_left_pfm_dir', default=None)
    ap.add_argument('--disp_right_pfm_dir', default=None)
    ap.add_argument('--disp_left_npy_dir', default=None)
    ap.add_argument('--disp_right_npy_dir', default=None)
    ap.add_argument('--gt_pfm_dir', required=True)
    ap.add_argument('--left_image_dir', required=True)
    ap.add_argument('--out_model', required=True)
    ap.add_argument('--gpu_id', type=int, default=0)
    ap.add_argument('--n_estimators', type=int, default=300)
    ap.add_argument('--max_depth', type=int, default=18)
    ap.add_argument('--n_streams', type=int, default=8)
    ap.add_argument('--mmap-npy', action='store_true')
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
            dL = pfm_read(lp)
            dR = pfm_read(rp)
        if dL is None or dR is None or dL.shape != dR.shape:
            continue
        H, W = dL.shape
        if H < 3 or W < 3:
            continue

        img_u8 = cv2.imread(ip, cv2.IMREAD_UNCHANGED)
        if img_u8 is None:
            continue

        feat_full, mask_invalid = build_feature_map_8(dL, dR, img_u8)
        inner = feat_full[1:H-1, 1:W-1]

        gt = pfm_read(gp)
        if gt.shape != (H, W):
            continue
        gt_inner = gt[1:H-1, 1:W-1]

        # 目标：-abs(dL - gt)
        y_inner = -np.abs(dL[1:H-1, 1:W-1] - gt_inner)

        X_parts.append(cp.asarray(inner.reshape(-1, inner.shape[-1]), dtype=cp.float32))
        y_parts.append(cp.asarray(y_inner.reshape(-1), dtype=cp.float32))
        ok += 1

    if ok == 0:
        raise RuntimeError('无有效样本用于训练')

    X = cp.concatenate(X_parts, axis=0)
    y = cp.concatenate(y_parts, axis=0)

    feat_names = ['cross_lr', 'mask_invalid',
                  'med_diff_k7', 'range_k7',
                  'med_diff_k11', 'range_k11',
                  'disp_pred', 'grad_mag']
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
python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/pfm/rf_train_8feat_mask_disp_grad_pfm.py \
    --disp_left_npy_dir  /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/driving_111_lr/driving_111_lr_256_pfm/disp_left_npy \
    --disp_right_npy_dir /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/driving_111_lr/driving_111_lr_256_pfm/disp_right_npy \
    --gt_pfm_dir         /root/autodl-tmp/Sceneflow/driving_disparity/disparity/15mm_focallength/scene_backwards/fast/left \
    --left_image_dir     /root/autodl-tmp/Sceneflow/driving_frames_finalpass/frames_finalpass/15mm_focallength/scene_backwards/fast/left \
    --out_model          /root/autodl-tmp/Sceneflow/rf_tro/rf_tro_8feat_mask_disp_grad.pkl \
    --gpu_id 0 --n_estimators 300 --max_depth 18 --n_streams 8 --mmap-npy

示例（PFM 目录）：
python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/pfm/rf_train_8feat_mask_disp_grad_pfm.py \
    --disp_left_pfm_dir  /path/to/disp_left_pfm \
    --disp_right_pfm_dir /path/to/disp_right_pfm \
    --gt_pfm_dir         /path/to/gt_left_pfm \
    --left_image_dir     /path/to/left_imgs \
    --out_model          /root/autodl-tmp/Sceneflow/rf_tro/rf_tro_8feat_mask_disp_grad.pkl \
    --gpu_id 0 --n_estimators 300 --max_depth 18 --n_streams 8
"""
