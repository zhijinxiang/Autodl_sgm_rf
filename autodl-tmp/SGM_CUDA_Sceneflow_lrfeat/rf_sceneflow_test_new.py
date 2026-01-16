#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rf_sceneflow_test_new.py
========================

推理脚本（增强特征版），与 rf_sceneflow_train_new.py 保持特征一致：
- 右图采样 1D 双线性。
- mask_invalid 一维。
- cross_RL_back 一维。
- 可选左图梯度两维（需提供左图目录）。
- 窗口统计改为 3/7/11/15，每窗三维：|d-median|, std, range。

输入：
  --disp_left_dir
  --disp_right_dir
  --model
  --out_dir
  --left_image_dir   可选，提供则启用梯度特征
输出：
  out_dir/confidence_pred/<name>.png  uint8 0-255
  可选 out_dir/confidence_vis/<name>.png 伪彩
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
    from cuml.fil import ForestInference
except Exception:
    ForestInference = None


def create_fil_from_cuml(model):
    try:
        if hasattr(model, 'as_fil'):
            return model.as_fil()
    except Exception:
        pass
    try:
        if ForestInference is not None and hasattr(ForestInference, 'load_from_cuml'):
            return ForestInference.load_from_cuml(model, output_class=False)
    except Exception:
        pass
    try:
        if hasattr(model, 'convert_to_fil_model'):
            return model.convert_to_fil_model()
    except Exception:
        pass
    return None


def list_png_sorted(dirpath):
    files = [f for f in os.listdir(dirpath) if f.endswith('.png')]
    files.sort()
    return [os.path.join(dirpath, f) for f in files]


def align_two(a_list, b_list):
    A = {os.path.basename(p): p for p in a_list}
    B = {os.path.basename(p): p for p in b_list}
    common = sorted(set(A) & set(B))
    return [A[n] for n in common], [B[n] for n in common]


def compute_window_feats(dL_gpu: 'cp.ndarray') -> 'cp.ndarray':
    H, W = dL_gpu.shape
    feats = []
    half_sizes = (1, 3, 5, 7)  # 对应 k=3,7,11,15
    for half in half_sizes:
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
        block = cp.stack([med_diff, std_k, range_k], axis=-1)
        feats.append(block)
    return cp.concatenate(feats, axis=-1)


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
    both = valid0 & valid1
    smpl = cp.zeros_like(xr_gpu, dtype=cp.float32)
    smpl[both] = (1.0 - alpha[both]) * d0[both] + alpha[both] * d1[both]
    smpl[valid0 & (~valid1)] = d0[valid0 & (~valid1)]
    smpl[(~valid0) & valid1] = d1[(~valid0) & valid1]
    valid_any = valid0 | valid1
    return smpl, valid_any


def compute_cross_and_symmetry(dL_gpu: 'cp.ndarray', dR_gpu: 'cp.ndarray') -> ('cp.ndarray', 'cp.ndarray', 'cp.ndarray'):
    H, W = dL_gpu.shape
    xs = cp.arange(W, dtype=cp.float32)[None, :].repeat(H, axis=0)
    rows = cp.arange(H, dtype=cp.int32)[:, None].repeat(W, axis=1)

    xr = xs - dL_gpu
    dR_smpl, valid_lr = sample_dR_bilinear(dR_gpu, xr, rows)
    diff_lr = cp.abs(dL_gpu - dR_smpl)
    cross_lr = -diff_lr
    mask_invalid = (~valid_lr) | (dR_smpl == 0) | (~cp.isfinite(dR_smpl))
    cross_lr = cross_lr[..., None]
    mask_invalid = mask_invalid.astype(cp.float32)[..., None]

    us = xs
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
    cross_rl_field = -diff_rl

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
        mean9 = cpx_ndimg.uniform_filter(mag_gpu, size=9, mode='reflect')
        mean2_9 = cpx_ndimg.uniform_filter(mag_gpu * mag_gpu, size=9, mode='reflect')
        var9 = cp.maximum(mean2_9 - mean9 * mean9, 0.0)
        std9 = cp.sqrt(var9 + 1e-6)
        grad_block = cp.stack([mean9, std9], axis=-1)
        feats.append(grad_block)
    feat_full = cp.concatenate(feats, axis=-1)
    return feat_full


def main():
    ap = argparse.ArgumentParser(description='SceneFlow RF 推理（增强特征版）')
    ap.add_argument('--disp_left_dir', required=True)
    ap.add_argument('--disp_right_dir', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--left_image_dir', default=None)
    ap.add_argument('--gpu_id', type=int, default=0)
    ap.add_argument('--vis', action='store_true')
    ap.add_argument('--use_fil', action='store_true')
    ap.add_argument('--fil_batch_size', type=int, default=0)
    ap.add_argument('--tau', type=float, default=2.0, help='置信度映射温度 τ，conf=exp(y/τ)，y为模型输出(-|err|)')
    args = ap.parse_args()

    cp.cuda.Device(args.gpu_id).use()

    left_list = list_png_sorted(args.disp_left_dir)
    right_list = list_png_sorted(args.disp_right_dir)
    left_list, right_list = align_two(left_list, right_list)
    if not left_list:
        raise RuntimeError('无对齐视差 PNG')

    os.makedirs(args.out_dir, exist_ok=True)
    out_conf_dir = os.path.join(args.out_dir, 'confidence_pred')
    out_vis_dir = os.path.join(args.out_dir, 'confidence_vis')
    os.makedirs(out_conf_dir, exist_ok=True)
    if args.vis:
        os.makedirs(out_vis_dir, exist_ok=True)

    model = joblib.load(args.model)
    fil = None
    if args.use_fil:
        fil = create_fil_from_cuml(model)
        if fil is not None:
            print('[INFO] 已创建 FIL 推理对象')
        else:
            print('[WARN] 未能创建 FIL，回退到 cuML RF 预测')

    ok = 0
    # 打印特征列名（一次）
    printed_names = False
    for lp, rp in tqdm(list(zip(left_list, right_list)), desc='推理', ncols=100):
        name = os.path.basename(lp)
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
        if args.left_image_dir:
            ip = os.path.join(args.left_image_dir, name)
            if os.path.exists(ip):
                img_u8 = cv2.imread(ip, cv2.IMREAD_UNCHANGED)
        feat_full = build_feature_map(dL_u16, dR_u16, img_u8)
        inner = feat_full[1:H-1, 1:W-1].reshape(-1, feat_full.shape[-1])
        if not printed_names:
            feat_names = get_feature_names(use_grad=bool(args.left_image_dir))
            print('[INFO] 新特征列:')
            print(', '.join(feat_names))
            printed_names = True

        if fil is not None and hasattr(fil, 'predict'):
            if args.fil_batch_size > 0 and inner.shape[0] > args.fil_batch_size:
                parts = []
                for s in range(0, inner.shape[0], args.fil_batch_size):
                    parts.append(fil.predict(inner[s:s+args.fil_batch_size]))
                preds_flat = cp.concatenate(parts, axis=0)
            else:
                preds_flat = fil.predict(inner)
        else:
            preds_flat = model.predict(inner, convert_dtype=False)

        # 将模型输出 y 映射为置信度：y ≈ -|err|
        # 使用指数映射 conf = exp(y/τ) ∈ (0,1] 再缩放到 [0,255]
        conf_map = cp.zeros((H, W), dtype=cp.float32)
        y_inner = preds_flat.reshape(H-2, W-2)
        conf_inner = cp.exp(y_inner / float(args.tau))
        conf_inner = cp.clip(conf_inner, 0.0, 1.0)
        conf_map[1:H-1, 1:W-1] = conf_inner
        conf_u8 = (conf_map * 255.0).astype(cp.uint8).get()
        out_c = os.path.join(out_conf_dir, name)
        cv2.imwrite(out_c, conf_u8)
        if args.vis:
            try:
                import matplotlib.cm as cm
                colored = (cm.inferno(conf_u8.astype(np.float32)/255.0)[...,:3]*255).astype(np.uint8)
                out_v = os.path.join(out_vis_dir, name)
                cv2.imwrite(out_v, colored)
            except Exception as e:
                print('[WARN] 可视化失败', e)
        ok += 1

    print(f'[DONE] 成功 {ok}/{len(left_list)}')


if __name__ == '__main__':
    main()

"""
python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/rf_sceneflow_test_new.py \
  --disp_left_dir /root/autodl-tmp/3.bike/bike_disp/disp_left \
  --disp_right_dir /root/autodl-tmp/3.bike/bike_disp/disp_right \
  --left_image_dir /root/autodl-tmp/3.bike/left \
  --model /root/autodl-tmp/Sceneflow/driving_111_lrfeat_win371115_grad/rf_lrfeat_win371115_grad.pkl \
  --out_dir /root/autodl-tmp/3.bike/bike_lr_conf_predict_grad \
  --gpu_id 0 \
  --vis \
  --use_fil \
  --fil_batch_size 80000

python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/rf_sceneflow_test_new.py \
  --disp_left_dir /root/autodl-tmp/2.1black_bright/black_bright_lr_disp/disp_left \
  --disp_right_dir /root/autodl-tmp/2.1black_bright/black_bright_lr_disp/disp_right \
  --left_image_dir /root/autodl-tmp/2.1black_bright/left \
  --model /root/autodl-tmp/Sceneflow/driving_111_lrfeat_win371115_grad/rf_lrfeat_win371115_grad.pkl \
  --out_dir /root/autodl-tmp/2.1black_bright/black_bright_lr_conf_predict_grad \
  --gpu_id 0 \
  --vis \
  --use_fil \
  --fil_batch_size 80000

python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/rf_sceneflow_test_new.py \
  --disp_left_dir /root/autodl-tmp/2.1black_bright/black_bright_lr_disp/disp_left \
  --disp_right_dir /root/autodl-tmp/2.1black_bright/black_bright_lr_disp/disp_right \
  --left_image_dir /root/autodl-tmp/2.1black_bright/left \
  --model /root/autodl-tmp/Sceneflow/driving_111_lrfeat_win371115_grad/rf_lrfeat_win371115_grad.pkl \
  --out_dir /root/autodl-tmp/2.1black_bright/black_bright_lr_conf_predict_grad_tau5 \
  --gpu_id 0 \
  --vis \
  --use_fil \
  --fil_batch_size 80000 \
  --tau 5.0
"""