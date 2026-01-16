#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rf_sceneflow_train_disp_left_only.py
====================================

训练脚本：仅使用视差域与左目特征，不包含 cross_lr 与 mask_invalid。
特征维度：
    1 (disp_pred) + 12 (窗口统计: 每窗3维×4窗[3,7,11,15]) + 可选2 (grad_mean, grad_std) = 13 或 15 维。
目标：y = -|dL - dGT|，与推理保持一致。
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


def compute_window_feats(dL_gpu: 'cp.ndarray') -> 'cp.ndarray':
    feats = []
    for half in (1, 3, 5, 7):  # k = 3,7,11,15
        k = 2 * half + 1
        med_k = cpx_ndimg.median_filter(dL_gpu, size=k, mode='reflect')
        med_diff = cp.abs(dL_gpu - med_k)
        mean_k = cpx_ndimg.uniform_filter(dL_gpu, size=k, mode='reflect')
        mean2_k = cpx_ndimg.uniform_filter(dL_gpu * dL_gpu, size=k, mode='reflect')
        var_k = cp.maximum(mean2_k - mean_k * mean_k, 0.0)
        std_k = cp.sqrt(var_k + 1e-6)
        max_k = cpx_ndimg.maximum_filter(dL_gpu, size=k, mode='reflect')
        min_k = cpx_ndimg.minimum_filter(dL_gpu, size=k, mode='reflect')
        range_k = cp.maximum(max_k - min_k, 0.0)
        feats.append(cp.stack([med_diff, std_k, range_k], axis=-1))
    return cp.concatenate(feats, axis=-1)


def get_feature_names(use_grad: bool) -> list:
    names = ['disp_pred']
    for k in (3, 7, 11, 15):
        names += [f'med_diff_k{k}', f'std_k{k}', f'range_k{k}']
    if use_grad:
        names += ['grad_mean_k9', 'grad_std_k9']
    return names


def compute_grad_feats(img_u8: np.ndarray) -> np.ndarray:
    gray = img_u8 if img_u8.ndim == 2 else cv2.cvtColor(img_u8, cv2.COLOR_BGR2GRAY)
    gradx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grady = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gradx * gradx + grady * grady)
    return mag.astype(np.float32)


def build_feature_map(dL_u16: np.ndarray, img_u8: np.ndarray | None) -> 'cp.ndarray':
    dL = dL_u16.astype(np.float32) / 256.0
    dL_gpu = cp.asarray(dL, dtype=cp.float32)
    win_feats = compute_window_feats(dL_gpu)
    disp_pred = dL_gpu[..., None]
    feats = [disp_pred, win_feats]
    if img_u8 is not None:
        mag = compute_grad_feats(img_u8)
        mag_gpu = cp.asarray(mag, dtype=cp.float32)
        mean9 = cpx_ndimg.uniform_filter(mag_gpu, size=9, mode='reflect')
        mean2_9 = cpx_ndimg.uniform_filter(mag_gpu * mag_gpu, size=9, mode='reflect')
        var9 = cp.maximum(mean2_9 - mean9 * mean9, 0.0)
        std9 = cp.sqrt(var9 + 1e-6)
        grad_block = cp.stack([mean9, std9], axis=-1)
        feats.append(grad_block)
    feat_full = cp.concatenate(feats, axis=-1)
    return feat_full


def read_matching_paths(left_list, gt_dir, img_dir):
    # 只用左视差与 GT（以及可选图像）对齐过滤，放弃右视差依赖
    pairs = []
    for lp in left_list:
        name = os.path.basename(lp)
        stem = os.path.splitext(name)[0]
        pfm1 = os.path.join(gt_dir, stem + '.pfm')
        pfm2 = os.path.join(gt_dir, stem + '.PFM')
        gp = pfm1 if os.path.exists(pfm1) else (pfm2 if os.path.exists(pfm2) else None)
        if gp is None:
            continue
        ip = None
        if img_dir is not None:
            cand = os.path.join(img_dir, name)
            if os.path.exists(cand):
                ip = cand
        pairs.append((lp, gp, ip))
    return pairs


def main():
    ap = argparse.ArgumentParser(description='SceneFlow RF 训练（仅视差域+左目特征，无 cross_lr/mask）')
    ap.add_argument('--disp_left_dir', required=True)
    ap.add_argument('--gt_pfm_dir', required=True)
    ap.add_argument('--left_image_dir', default=None)
    ap.add_argument('--out_model', required=True)
    ap.add_argument('--gpu_id', type=int, default=0)
    ap.add_argument('--n_estimators', type=int, default=200)
    ap.add_argument('--max_depth', type=int, default=16)
    ap.add_argument('--n_streams', type=int, default=8)
    args = ap.parse_args()

    cp.cuda.Device(args.gpu_id).use()

    left_list = list_png_sorted(args.disp_left_dir)
    if not left_list:
        raise RuntimeError('左视差目录无 PNG')
    pairs = read_matching_paths(left_list, args.gt_pfm_dir, args.left_image_dir)
    if not pairs:
        raise RuntimeError('未找到匹配的 左/GT (及可选图像)')

    X_parts = []
    y_parts = []
    ok = 0
    for lp, gp, ip in tqdm(pairs, desc='构建特征', ncols=100):
        dL_u16 = cv2.imread(lp, cv2.IMREAD_UNCHANGED)
        if dL_u16 is None:
            continue
        H, W = dL_u16.shape
        if H < 3 or W < 3:
            continue
        img_u8 = None
        if ip is not None:
            img_u8 = cv2.imread(ip, cv2.IMREAD_UNCHANGED)

        feat_full = build_feature_map(dL_u16, img_u8)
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

    feat_names = get_feature_names(use_grad=(args.left_image_dir is not None))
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
python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/rf_sceneflow_train_disp_left_only.py \
  --disp_left_dir  /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/driving_111_lr/disp_left \
  --gt_pfm_dir     /root/autodl-tmp/Sceneflow/driving_disparity/disparity/15mm_focallength/scene_backwards/fast/left \
  --left_image_dir /root/autodl-tmp/Sceneflow/driving_frames_finalpass/frames_finalpass/15mm_focallength/scene_backwards/fast/left \
  --out_model      /root/autodl-tmp/Sceneflow/rf_tro/rf_tro_disp_left_only.pkl \
  --gpu_id 0 \
  --n_estimators 200 \
  --max_depth 16 \
  --n_streams 8
"""
