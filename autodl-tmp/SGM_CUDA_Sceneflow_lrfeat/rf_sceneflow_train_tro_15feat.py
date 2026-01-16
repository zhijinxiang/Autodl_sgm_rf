#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rf_sceneflow_train_tro_15feat.py
=================================
训练脚本（15维特征版）：
- 特征：cross_lr(1)、mask_invalid(1)、disp_pred(1)、窗口统计(3/7/11/15: med_diff/std/range，共12) = 15 维。
- 移除左目梯度两维（grad_mean/std）。
- 目标：y = -|dL - dGT|。
- GPU 加速：特征构建使用 CuPy + cupyx.scipy.ndimage。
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


def list_png_sorted(dirpath):
    files = [f for f in os.listdir(dirpath) if f.endswith('.png')]
    files.sort()
    return [os.path.join(dirpath, f) for f in files]


def align_two(a_list, b_list):
    A = {os.path.basename(p): p for p in a_list}
    B = {os.path.basename(p): p for p in b_list}
    common = sorted(set(A) & set(B))
    return [A[n] for n in common], [B[n] for n in common]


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
        arr = arr.reshape((h, w, channels))[::-1, ...]
        if arr.ndim == 3:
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
    both = valid0 & valid1
    smpl = cp.zeros_like(xr_gpu, dtype=cp.float32)
    smpl[both] = (1.0 - alpha[both]) * d0[both] + alpha[both] * d1[both]
    smpl[valid0 & (~valid1)] = d0[valid0 & (~valid1)]
    smpl[(~valid0) & valid1] = d1[(~valid0) & valid1]
    valid_any = valid0 | valid1
    return smpl, valid_any


def compute_cross_and_mask(dL_gpu: 'cp.ndarray', dR_gpu: 'cp.ndarray'):
    H, W = dL_gpu.shape
    xs = cp.arange(W, dtype=cp.float32)[None, :].repeat(H, axis=0)
    rows = cp.arange(H, dtype=cp.int32)[:, None].repeat(W, axis=1)
    xr = xs - dL_gpu
    dR_smpl, valid_lr = sample_dR_bilinear(dR_gpu, xr, rows)
    diff_lr = cp.abs(dL_gpu - dR_smpl)
    cross_lr = -diff_lr
    mask_invalid = (~valid_lr) | (dR_smpl <= 0) | (~cp.isfinite(dR_smpl))
    return cross_lr[..., None], mask_invalid.astype(cp.float32)[..., None]


def build_feature_map_15(dL_u16: np.ndarray, dR_u16: np.ndarray) -> 'cp.ndarray':
    H, W = dL_u16.shape
    n_feats = 15
    feats = cp.empty((H, W, n_feats), dtype=cp.float32)
    # disparity to GPU
    dL_gpu = cp.asarray(dL_u16, dtype=cp.float32); dL_gpu *= (1.0/256.0)
    dR_gpu = cp.asarray(dR_u16, dtype=cp.float32); dR_gpu *= (1.0/256.0)

    # 0-1: cross_lr, mask_invalid
    cross_lr, mask_invalid = compute_cross_and_mask(dL_gpu, dR_gpu)
    feats[..., 0] = cross_lr[..., 0]
    feats[..., 1] = mask_invalid[..., 0]

    # 2: disp_pred
    feats[..., 2] = dL_gpu

    # 3..14: window stats over dL (k=3,7,11,15) -> 12 dims
    idx = 3
    for k in (3, 7, 11, 15):
        med_k = cpx_ndimg.median_filter(dL_gpu, size=k, mode='reflect')
        cp.subtract(dL_gpu, med_k, out=med_k)
        cp.abs(med_k, out=med_k)
        feats[..., idx] = med_k; idx += 1

        mean_k = cpx_ndimg.uniform_filter(dL_gpu, size=k, mode='reflect')
        dL_sq = cp.square(dL_gpu)
        mean2_k = cpx_ndimg.uniform_filter(dL_sq, size=k, mode='reflect')
        cp.multiply(mean_k, mean_k, out=mean_k)
        cp.subtract(mean2_k, mean_k, out=mean2_k)
        cp.maximum(mean2_k, 0.0, out=mean2_k)
        cp.sqrt(mean2_k, out=mean2_k)
        feats[..., idx] = mean2_k; idx += 1

        max_k = cpx_ndimg.maximum_filter(dL_gpu, size=k, mode='reflect')
        min_k = cpx_ndimg.minimum_filter(dL_gpu, size=k, mode='reflect')
        cp.subtract(max_k, min_k, out=max_k)
        feats[..., idx] = max_k; idx += 1

    return feats


def get_feature_names_15():
    names = ['cross_lr', 'mask_invalid', 'disp_pred']
    for k in (3, 7, 11, 15):
        names += [f'med_diff_k{k}', f'std_k{k}', f'range_k{k}']
    return names


def main():
    ap = argparse.ArgumentParser(description='SceneFlow RF 训练（15维：cross/mask/disp + 窗口统计）')
    ap.add_argument('--disp_left_dir', required=True)
    ap.add_argument('--disp_right_dir', required=True)
    ap.add_argument('--gt_pfm_dir', required=True)
    ap.add_argument('--out_model', required=True)
    ap.add_argument('--gpu_id', type=int, default=0)
    ap.add_argument('--n_estimators', type=int, default=200)
    ap.add_argument('--max_depth', type=int, default=16)
    ap.add_argument('--n_streams', type=int, default=8)
    args = ap.parse_args()

    cp.cuda.Device(args.gpu_id).use()

    left_list = list_png_sorted(args.disp_left_dir)
    right_list = list_png_sorted(args.disp_right_dir)
    left_list, right_list = align_two(left_list, right_list)
    if not left_list:
        raise RuntimeError('无对齐的左右视差 PNG')

    X_parts = []
    y_parts = []
    ok = 0

    for lp, rp in tqdm(list(zip(left_list, right_list)), desc='构建特征', ncols=100):
        name = os.path.basename(lp)
        stem = os.path.splitext(name)[0]
        pfm1 = os.path.join(args.gt_pfm_dir, stem + '.pfm')
        pfm2 = os.path.join(args.gt_pfm_dir, stem + '.PFM')
        gp = pfm1 if os.path.exists(pfm1) else (pfm2 if os.path.exists(pfm2) else None)
        if gp is None:
            continue
        dL_u16 = cv2.imread(lp, cv2.IMREAD_UNCHANGED)
        dR_u16 = cv2.imread(rp, cv2.IMREAD_UNCHANGED)
        if dL_u16 is None or dR_u16 is None:
            continue
        if dL_u16.shape != dR_u16.shape:
            continue
        H, W = dL_u16.shape
        if H < 3 or W < 3:
            continue

        feat_full = build_feature_map_15(dL_u16, dR_u16)
        inner = feat_full[1:H-1, 1:W-1].reshape(-1, feat_full.shape[-1])

        gt = pfm_read(gp).astype(np.float32)
        if gt.shape != (H, W):
            continue
        gt_inner = gt[1:H-1, 1:W-1].reshape(-1)
        dL = dL_u16.astype(np.float32) / 256.0
        diff = np.abs(dL[1:H-1, 1:W-1].reshape(-1) - gt_inner)
        y = -diff

        X_parts.append(cp.asarray(inner, dtype=cp.float32))
        y_parts.append(cp.asarray(y, dtype=cp.float32))
        ok += 1

    if ok == 0:
        raise RuntimeError('无有效样本用于训练')

    X = cp.concatenate(X_parts, axis=0)
    y = cp.concatenate(y_parts, axis=0)

    print('[INFO] 特征列:')
    print(', '.join(get_feature_names_15()))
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
示例：
python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/rf_sceneflow_train_tro_15feat.py \
  --disp_left_dir  /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/driving_111_lr/disp_left \
  --disp_right_dir /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/driving_111_lr/disp_right \
  --gt_pfm_dir     /root/autodl-tmp/Sceneflow/driving_disparity/disparity/15mm_focallength/scene_backwards/fast/left \
  --out_model      /root/autodl-tmp/Sceneflow/rf_tro/rf_tro_15feat.pkl \
  --gpu_id 0 --n_estimators 200 --max_depth 16 --n_streams 8
"""
