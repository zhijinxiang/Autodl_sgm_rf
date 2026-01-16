#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rf_sceneflow_train_tro_pfm_9feat_grad7.py
=========================================

用途：PFM/NPY 浮点视差的 RF 训练脚本（9 维特征）。
- 删除窗口统计中的标准差（std）。
- 加入左目图像梯度的 7x7 均值（grad_mean_k7）。
- 仍采用 PFM/NPY 视差输入，GT 为 PFM。

最终特征维度：
  1 (cross_lr) + 1 (disp_pred) + 6 (窗口统计: 每窗2维×3窗[3,7,11], med_diff/range) + 1 (grad_mean_k7) = 9 维

一致性度量：右目允许为负，cross 使用 |dL + dR(x - dL)|。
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
    smpl[valid0 & (~valid1)] = d0[valid0 & (~valid1)]
    smpl[(~valid0) & valid1] = d1[(~valid0) & valid1]
    valid_any = valid0 | valid1
    return smpl, valid_any


def compute_cross(dL_gpu: 'cp.ndarray', dR_gpu: 'cp.ndarray') -> 'cp.ndarray':
    H, W = dL_gpu.shape
    xs = cp.arange(W, dtype=cp.float32)[None, :].repeat(H, axis=0)
    rows = cp.arange(H, dtype=cp.int32)[:, None].repeat(W, axis=1)
    xr = xs - dL_gpu
    dR_smpl, _ = sample_dR_bilinear(dR_gpu, xr, rows)
    diff_lr = cp.abs(dL_gpu + dR_smpl)
    cross_lr = -diff_lr
    return cross_lr[..., None]


def compute_window_feats_med_range(dL_gpu: 'cp.ndarray') -> 'cp.ndarray':
    feats = []
    for half in (1, 3, 5):  # k = 3,7,11
        k = 2 * half + 1
        med_k = cpx_ndimg.median_filter(dL_gpu, size=k, mode='reflect')
        med_diff = cp.abs(dL_gpu - med_k)
        max_k = cpx_ndimg.maximum_filter(dL_gpu, size=k, mode='reflect')
        min_k = cpx_ndimg.minimum_filter(dL_gpu, size=k, mode='reflect')
        range_k = cp.maximum(max_k - min_k, 0.0)
        feats.append(cp.stack([med_diff, range_k], axis=-1))
    return cp.concatenate(feats, axis=-1)  # (H,W,6)


def compute_grad_mag(img_u8: np.ndarray) -> np.ndarray:
    gray = img_u8 if img_u8.ndim == 2 else cv2.cvtColor(img_u8, cv2.COLOR_BGR2GRAY)
    gradx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grady = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gradx * gradx + grady * grady)
    return mag.astype(np.float32)


def build_feature_map_9(dL_f32: np.ndarray, dR_f32: np.ndarray, img_u8: np.ndarray) -> 'cp.ndarray':
    dL_gpu = cp.asarray(dL_f32.astype(np.float32), dtype=cp.float32)
    dR_gpu = cp.asarray(dR_f32.astype(np.float32), dtype=cp.float32)
    cross_lr = compute_cross(dL_gpu, dR_gpu)
    win_feats = compute_window_feats_med_range(dL_gpu)
    disp_pred = dL_gpu[..., None]

    mag = compute_grad_mag(img_u8)
    mag_gpu = cp.asarray(mag, dtype=cp.float32)
    grad_mean7 = cpx_ndimg.uniform_filter(mag_gpu, size=7, mode='reflect')
    grad_mean7 = grad_mean7[..., None]

    feat_full = cp.concatenate([cross_lr, disp_pred, win_feats, grad_mean7], axis=-1)
    return feat_full  # (H,W,9)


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
        if img_dir is not None:
            cand = os.path.join(img_dir, stem + '.png')
            if not os.path.exists(cand):
                cand = os.path.join(img_dir, name)
            if os.path.exists(cand):
                ip = cand
        if ip is None:
            continue
        pairs.append((lp, rp, gp, ip))
    return pairs


def get_feature_names_9():
    names = ['cross_lr', 'disp_pred']
    for k in (3, 7, 11):
        names += [f'med_diff_k{k}', f'range_k{k}']
    names += ['grad_mean_k7']
    return names


def main():
    ap = argparse.ArgumentParser(description='SceneFlow RF 训练（9维：cross/disp + k3,7,11的med_diff/range + 左目grad_mean7）')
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
        raise RuntimeError('请提供 PFM 目录(--disp_left_pfm_dir/--disp_right_pfm_dir) 或 NPY 目录(--disp_left_npy_dir/--disp_right_npy_dir)')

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
        raise RuntimeError('未找到匹配的 左/右/GT/左图像')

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

        feat_full = build_feature_map_9(dL, dR, img_u8)
        inner = feat_full[1:H-1, 1:W-1].reshape(-1, feat_full.shape[-1])
        gt = pfm_read(gp).astype(np.float32)
        if gt.shape != (H, W):
            continue
        gt_inner = gt[1:H-1, 1:W-1].reshape(-1)
        diff = np.abs(dL[1:H-1, 1:W-1].reshape(-1) - gt_inner)
        y = -diff
        X_parts.append(cp.asarray(inner, dtype=cp.float32))
        y_parts.append(cp.asarray(y, dtype=cp.float32))
        ok += 1

    if ok == 0:
        raise RuntimeError('无有效样本用于训练')

    X = cp.concatenate(X_parts, axis=0)
    y = cp.concatenate(y_parts, axis=0)

    feat_names = get_feature_names_9()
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
示例：先用 PFM 生成脚本输出左右视差（左 0..256；右 -256..0）
python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/pfm/sgm_pred_create_pfm.py \
  --left  /path/to/left_imgs \
  --right /path/to/right_imgs \
  --output /path/to/disp_pfm_out \
  --num-disparities 256 \
  --block-size 7 \
  --split-signed-range \
  --vis --vis-right-abs

训练（PFM 目录，9维）：
python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/pfm/rf_sceneflow_train_tro_pfm_9feat_grad7.py \
    --disp_left_pfm_dir  /path/to/disp_pfm_out/disp_left_pfm \
    --disp_right_pfm_dir /path/to/disp_pfm_out/disp_right_pfm \
    --gt_pfm_dir         /path/to/sceneflow_gt_left_pfm_dir \
    --left_image_dir     /path/to/left_imgs \
    --out_model          /root/autodl-tmp/Sceneflow/rf_tro/rf_tro_9feat_grad7.pkl \
    --gpu_id 0 --n_estimators 300 --max_depth 18 --n_streams 8

训练（NPY 目录，来自 sgm_pred_create_pfm.py --export-npy）：
python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/pfm/rf_sceneflow_train_tro_pfm_9feat_grad7.py \
    --disp_left_npy_dir  /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/driving_111_lr/driving_111_lr_256_pfm/disp_left_npy \
    --disp_right_npy_dir /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/driving_111_lr/driving_111_lr_256_pfm/disp_right_npy \
    --gt_pfm_dir         /root/autodl-tmp/Sceneflow/driving_disparity/disparity/15mm_focallength/scene_backwards/fast/left \
    --left_image_dir      /root/autodl-tmp/Sceneflow/driving_frames_finalpass/frames_finalpass/15mm_focallength/scene_backwards/fast/left \
    --out_model          /root/autodl-tmp/Sceneflow/rf_tro/rf_tro_9feat_grad7.pkl \
    --gpu_id 0 --n_estimators 300 --max_depth 18 --n_streams 8 --mmap-npy
"""
