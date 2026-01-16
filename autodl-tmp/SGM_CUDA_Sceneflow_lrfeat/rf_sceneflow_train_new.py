#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rf_sceneflow_train_new.py
=========================

新增特征版本（LR 一致性增强）：
- 右图采样改为 1D 双线性插值（沿 x 轴）。
- 明确失效信号：mask_invalid ∈ {0,1}。
- 左右对称一致性：在左网格加入从右向左回带的一维 cross_RL_back。
- 可选图像梯度/纹理先验（需提供左图目录）：Sobel 梯度幅值在 k=9 窗口的 mean/std 两维。

输入：
  --disp_left_dir    左视差目录（uint16, 值=disp*256）
  --disp_right_dir   右视差目录（与左文件同名）
  --gt_pfm_dir       SceneFlow GT PFM 目录（与左文件同名 .pfm 或 .PFM）
  --left_image_dir   左图像目录（可选，提供则启用梯度特征）
  --out_model        输出模型路径 .pkl

特征维度：
    1 (cross_LR, 双线性) + 1 (mask_invalid) + 1 (cross_RL_back) + 2 (grad_mean, grad_std 可选) + 12 (窗口统计: 每窗3维×4窗[3,7,11,15]) = 15 或 17 维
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
        fmt = endian + ('f' * (w * h * channels))
        arr = np.frombuffer(data, dtype=np.dtype(endian + 'f4'))
        arr = arr.reshape((h, w, channels))
        arr = np.flipud(arr)
        # 压缩通道：Pf -> (h,w,1) / PF -> (h,w,3) 取第一通道
        if arr.ndim == 3 and arr.shape[2] == 1:
            arr = arr[..., 0]
        elif channels == 3:
            arr = arr[..., 0]
        return arr


def compute_window_feats(dL_gpu: 'cp.ndarray') -> 'cp.ndarray':
    H, W = dL_gpu.shape
    feats = []
    # 新窗口：3/7/11/15 => half_sizes = 1,3,5,7
    half_sizes = (1, 3, 5, 7)
    for half in half_sizes:
        k = 2 * half + 1
        # 中位与离中位数
        med_k = cpx_ndimg.median_filter(dL_gpu, size=k, mode='reflect')
        med_diff = cp.abs(dL_gpu - med_k)
        # 方差与标准差（基于均值）
        mean_k = cpx_ndimg.uniform_filter(dL_gpu, size=k, mode='reflect')
        mean2_k = cpx_ndimg.uniform_filter(dL_gpu * dL_gpu, size=k, mode='reflect')
        var_k = cp.maximum(mean2_k - mean_k * mean_k, 0.0)
        std_k = cp.sqrt(var_k + 1e-6)
        # range = max - min（窗口极值）
        max_k = cpx_ndimg.maximum_filter(dL_gpu, size=k, mode='reflect')
        min_k = cpx_ndimg.minimum_filter(dL_gpu, size=k, mode='reflect')
        range_k = cp.maximum(max_k - min_k, 0.0)
        block = cp.stack([med_diff, std_k, range_k], axis=-1)
        feats.append(block)
    return cp.concatenate(feats, axis=-1)  # (H,W,12)


def get_feature_names(use_grad: bool) -> list:
    names = ['cross_lr', 'mask_invalid', 'cross_rl_back']
    for k in (3, 7, 11, 15):
        names += [f'med_diff_k{k}', f'std_k{k}', f'range_k{k}']
    if use_grad:
        names += ['grad_mean_k9', 'grad_std_k9']
    return names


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
    # 仅在两侧都有效时插值；否则退化为单点
    both = valid0 & valid1
    smpl = cp.zeros_like(xr_gpu, dtype=cp.float32)
    smpl[both] = (1.0 - alpha[both]) * d0[both] + alpha[both] * d1[both]
    # 一侧无效时，用另一侧
    only0 = valid0 & (~valid1)
    only1 = valid1 & (~valid0)
    smpl[only0] = d0[only0]
    smpl[only1] = d1[only1]
    valid_any = valid0 | valid1
    return smpl, valid_any


def compute_cross_and_symmetry(dL_gpu: 'cp.ndarray', dR_gpu: 'cp.ndarray') -> ('cp.ndarray', 'cp.ndarray', 'cp.ndarray'):
    H, W = dL_gpu.shape
    xs = cp.arange(W, dtype=cp.float32)[None, :].repeat(H, axis=0)
    rows = cp.arange(H, dtype=cp.int32)[:, None].repeat(W, axis=1)

    # 左→右：xr = x - dL
    xr = xs - dL_gpu
    dR_smpl, valid_lr = sample_dR_bilinear(dR_gpu, xr, rows)
    diff_lr = cp.abs(dL_gpu - dR_smpl)
    cross_lr = -diff_lr
    mask_invalid = (~valid_lr) | (dR_smpl == 0) | (~cp.isfinite(dR_smpl))
    cross_lr = cross_lr[..., None]
    mask_invalid = mask_invalid.astype(cp.float32)[..., None]

    # 右→左一致性回带：在左网格用 xr 处采样右向残差
    # 右向定义：xl = u + dR(u,v)，残差 |dR(u,v) - dL(xl,v)|
    # 在左网格处，用 u≈xr 采样右向残差再带回
    # 先在右网格上计算右向残差的场
    us = xs  # 同维
    xl = us + dR_gpu
    j0 = cp.floor(xl).astype(cp.int32)
    alpha = xl - j0.astype(cp.float32)
    j1 = j0 + 1
    valid0 = (j0 >= 0) & (j0 < W)
    valid1 = (j1 >= 0) & (j1 < W)
    dL0 = cp.zeros_like(xl, dtype=cp.float32)
    dL1 = cp.zeros_like(xl, dtype=cp.float32)
    dL0[valid0] = dL_gpu[rows[valid0], j0[valid0]]
    dL1[valid1] = dL_gpu[rows[valid1], j1[valid1]]
    dL_smpl_rl = cp.zeros_like(xl, dtype=cp.float32)
    both = valid0 & valid1
    dL_smpl_rl[both] = (1.0 - alpha[both]) * dL0[both] + alpha[both] * dL1[both]
    dL_smpl_rl[valid0 & (~valid1)] = dL0[valid0 & (~valid1)]
    dL_smpl_rl[(~valid0) & valid1] = dL1[(~valid0) & valid1]
    diff_rl = cp.abs(dR_gpu - dL_smpl_rl)
    cross_rl_field = -diff_rl  # 定义在右网格

    # 回带到左网格：在 (x,y) 位置，用 xr 作为右的列坐标采样 cross_rl_field
    jx = cp.floor(xr).astype(cp.int32)
    valid_back = (jx >= 0) & (jx < W)
    cross_rl_back = cp.zeros((H, W), dtype=cp.float32)
    cross_rl_back[valid_back] = cross_rl_field[rows[valid_back], jx[valid_back]]
    cross_rl_back = cross_rl_back[..., None]

    return cross_lr, mask_invalid, cross_rl_back


def compute_grad_feats(img_u8: np.ndarray) -> np.ndarray:
    gray = img_u8 if img_u8.ndim == 2 else cv2.cvtColor(img_u8, cv2.COLOR_BGR2GRAY)
    gradx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grady = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gradx * gradx + grady * grady)
    return mag.astype(np.float32)


def build_feature_map(dL_u16: np.ndarray, dR_u16: np.ndarray, img_u8: np.ndarray | None) -> 'cp.ndarray':
    dL = dL_u16.astype(np.float32) / 256.0
    dR = dR_u16.astype(np.float32) / 256.0
    dL_gpu = cp.asarray(dL, dtype=cp.float32)
    dR_gpu = cp.asarray(dR, dtype=cp.float32)
    cross_lr, mask_invalid, cross_rl_back = compute_cross_and_symmetry(dL_gpu, dR_gpu)
    win_feats = compute_window_feats(dL_gpu)
    feats = [cross_lr, mask_invalid, cross_rl_back, win_feats]
    if img_u8 is not None:
        mag = compute_grad_feats(img_u8)
        mag_gpu = cp.asarray(mag, dtype=cp.float32)
        # k=9 统计
        mean9 = cpx_ndimg.uniform_filter(mag_gpu, size=9, mode='reflect')
        mean2_9 = cpx_ndimg.uniform_filter(mag_gpu * mag_gpu, size=9, mode='reflect')
        var9 = cp.maximum(mean2_9 - mean9 * mean9, 0.0)
        std9 = cp.sqrt(var9 + 1e-6)
        grad_block = cp.stack([mean9, std9], axis=-1)
        feats.append(grad_block)
    feat_full = cp.concatenate(feats, axis=-1)
    return feat_full


def read_matching_paths(left_list, right_dir, gt_dir, img_dir):
    pairs = []
    for lp in left_list:
        name = os.path.basename(lp)
        rp = os.path.join(right_dir, name)
        if not os.path.exists(rp):
            continue
        # gt pfm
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
    ap = argparse.ArgumentParser(description='SceneFlow RF 训练（增强特征版）')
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
            # 跳过尺寸不一致的样本
            continue
        gt_inner = gt[1:H-1, 1:W-1].reshape(-1)
        # 目标：将 GT 映射为 [0,255] 的置信度（若已有你的定义，可替换）
        # 这里保留为回归目标：|dL - GT| 的负值，便于学习与 cross 一致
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
    print('[INFO] 新特征列:')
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
python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/rf_sceneflow_train_new.py \
  --disp_left_dir /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/driving_111_lr/disp_left \
  --disp_right_dir /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/driving_111_lr/disp_right \
  --gt_pfm_dir /root/autodl-tmp/Sceneflow/driving_disparity/disparity/15mm_focallength/scene_backwards/fast/left \
  --left_image_dir /root/autodl-tmp/Sceneflow/driving_frames_finalpass/frames_finalpass/15mm_focallength/scene_backwards/fast/left \
  --out_model /root/autodl-tmp/Sceneflow/driving_111_lrfeat_win371115_grad/rf_lrfeat_win371115_grad.pkl \
  --gpu_id 0 \
  --n_estimators 300 \
  --max_depth 18 \
  --n_streams 8
"""