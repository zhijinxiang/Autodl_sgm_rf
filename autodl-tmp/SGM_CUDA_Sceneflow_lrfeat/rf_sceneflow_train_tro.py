#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rf_sceneflow_train_tro.py
=========================

变体：用预测视差值作为特征替代 cross_RL_back。
- 保留 cross_LR(双线性)、mask_invalid、窗口统计、可选梯度特征。
- 新增特征 disp_pred (dL 本身的视差值)，删除 cross_RL_back。

特征维度：
    1 (cross_LR) + 1 (mask_invalid) + 1 (disp_pred) + 12 (窗口统计: 每窗3维×4窗[3,7,11,15]) + 可选2 (grad_mean, grad_std) = 15 或 17 维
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
    # 多尺度窗口统计：中值偏差、标准差、极差（四个尺度，共 12 维）
    feats = []
    for half in (1, 3, 5, 7):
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
    return cp.concatenate(feats, axis=-1)  # (H,W,12)


def get_feature_names(use_grad: bool) -> list:
    # 返回特征列名称，便于日志与对齐推理端
    names = ['cross_lr', 'mask_invalid', 'disp_pred']
    for k in (3, 7, 11, 15):
        names += [f'med_diff_k{k}', f'std_k{k}', f'range_k{k}']
    if use_grad:
        names += ['grad_mean_k9', 'grad_std_k9']
    return names


def sample_dR_bilinear(dR_gpu: 'cp.ndarray', xr_gpu: 'cp.ndarray', rows_gpu: 'cp.ndarray'):
    # 1D 双线性插值在右视差图上采样，返回采样值与有效掩码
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
    only0 = valid0 & (~valid1)
    only1 = valid1 & (~valid0)
    smpl[only0] = d0[only0]
    smpl[only1] = d1[only1]
    valid_any = valid0 | valid1
    return smpl, valid_any


def compute_cross_and_mask(dL_gpu: 'cp.ndarray', dR_gpu: 'cp.ndarray') -> ('cp.ndarray', 'cp.ndarray'):
    # 计算 cross_lr = -|dL - dR(x-dL)| 以及 mask_invalid（越界/无效/NaN）
    H, W = dL_gpu.shape
    xs = cp.arange(W, dtype=cp.float32)[None, :].repeat(H, axis=0)
    rows = cp.arange(H, dtype=cp.int32)[:, None].repeat(W, axis=1)
    xr = xs - dL_gpu
    dR_smpl, valid_lr = sample_dR_bilinear(dR_gpu, xr, rows)
    diff_lr = cp.abs(dL_gpu - dR_smpl)
    cross_lr = -diff_lr
    # 将非正视差视为无效（更稳健）：<= 0 覆盖原 0 判定
    mask_invalid = (~valid_lr) | (dR_smpl <= 0) | (~cp.isfinite(dR_smpl))
    cross_lr = cross_lr[..., None]
    mask_invalid = mask_invalid.astype(cp.float32)[..., None]
    return cross_lr, mask_invalid


def compute_grad_feats(img_u8: np.ndarray) -> np.ndarray:
    # Sobel 梯度幅值，用于纹理强度特征
    gray = img_u8 if img_u8.ndim == 2 else cv2.cvtColor(img_u8, cv2.COLOR_BGR2GRAY)
    gradx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grady = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gradx * gradx + grady * grady)
    return mag.astype(np.float32)


def build_feature_map(dL_u16: np.ndarray, dR_u16: np.ndarray, img_u8: np.ndarray | None) -> 'cp.ndarray':
    # 构建整张图的特征张量：(H,W,C)，包含 cross_lr、mask、disp_pred、多尺度窗口统计，可选梯度特征
    dL = dL_u16.astype(np.float32) / 256.0
    dR = dR_u16.astype(np.float32) / 256.0
    dL_gpu = cp.asarray(dL, dtype=cp.float32)
    dR_gpu = cp.asarray(dR, dtype=cp.float32)
    cross_lr, mask_invalid = compute_cross_and_mask(dL_gpu, dR_gpu)
    win_feats = compute_window_feats(dL_gpu)
    disp_pred = dL_gpu[..., None]
    feats = [cross_lr, mask_invalid, disp_pred, win_feats]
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


def read_matching_paths(left_list, right_dir, gt_dir, img_dir):
    # 过滤出同时存在 左/右/GT/(可选图像) 的样本路径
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
        if img_dir is not None:
            cand = os.path.join(img_dir, name)
            if os.path.exists(cand):
                ip = cand
        pairs.append((lp, rp, gp, ip))
    return pairs


def main():
    # 训练入口：加载数据、构建特征、拼接样本、训练 cuML RF 回归模型
    ap = argparse.ArgumentParser(description='SceneFlow RF 训练（disp_pred 特征版）')
    ap.add_argument('--disp_left_dir', required=True)
    ap.add_argument('--disp_right_dir', required=True)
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
    pairs = read_matching_paths(left_list, args.disp_right_dir, args.gt_pfm_dir, args.left_image_dir)
    if not pairs:
        raise RuntimeError('未找到匹配的 左/右/GT (及可选图像)')

    X_parts = []
    y_parts = []
    ok = 0
    for lp, rp, gp, ip in tqdm(pairs, desc='构建特征', ncols=100):
        dL_u16 = cv2.imread(lp, cv2.IMREAD_UNCHANGED)
        dR_u16 = cv2.imread(rp, cv2.IMREAD_UNCHANGED)
        if dL_u16 is None or dR_u16 is None:
            continue
        if dL_u16.shape != dR_u16.shape:
            continue
        H, W = dL_u16.shape
        if H < 3 or W < 3:
            continue
        img_u8 = None
        if ip is not None:
            img_u8 = cv2.imread(ip, cv2.IMREAD_UNCHANGED)
        feat_full = build_feature_map(dL_u16, dR_u16, img_u8)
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
python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/rf_sceneflow_train_tro.py \
  --disp_left_dir  /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/driving_111_lr/disp_left \
  --disp_right_dir /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/driving_111_lr/disp_right \
  --gt_pfm_dir     /root/autodl-tmp/Sceneflow/driving_disparity/disparity/15mm_focallength/scene_backwards/fast/left \
  --left_image_dir /root/autodl-tmp/Sceneflow/driving_frames_finalpass/frames_finalpass/15mm_focallength/scene_backwards/fast/left \
  --out_model      /root/autodl-tmp/Sceneflow/rf_tro/rf_tro.pkl \
  --gpu_id 0 \
  --n_estimators 300 \
  --max_depth 18 \
  --n_streams 8

"""