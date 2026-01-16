#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rf_sceneflow_test_tro_15feat_fast.py
====================================
推理脚本（15维特征，加速版）：
- 特征：cross_lr、mask_invalid、disp_pred、窗口统计(3/7/11/15: med_diff/std/range)，共 15 维；不含左目梯度。
- 加速：可选 FIL 推理；异步保存；预分配并尽量原地计算。
- 输出：out_dir/confidence_pred/<name>.png（uint8, 0-255），末尾打印 FPS。
"""
import os
import sys
import argparse
import time
import cv2
import numpy as np
import joblib
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor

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
        if ForestInference is not None and hasattr(ForestInference, 'load_from_cuml'):
            return ForestInference.load_from_cuml(model, output_class=False)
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
    feats = cp.empty((H, W, 15), dtype=cp.float32)

    dL_gpu = cp.asarray(dL_u16, dtype=cp.float32); dL_gpu *= (1.0/256.0)
    dR_gpu = cp.asarray(dR_u16, dtype=cp.float32); dR_gpu *= (1.0/256.0)

    # cross & mask
    cross_lr, mask_invalid = compute_cross_and_mask(dL_gpu, dR_gpu)
    feats[..., 0] = cross_lr[..., 0]
    feats[..., 1] = mask_invalid[..., 0]

    # disp_pred
    feats[..., 2] = dL_gpu

    # window stats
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


def main():
    ap = argparse.ArgumentParser(description='SceneFlow RF 推理（15维：cross/mask/disp + 窗口统计，加速版）')
    ap.add_argument('--disp_left_dir', required=True)
    ap.add_argument('--disp_right_dir', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--gpu_id', type=int, default=0)
    ap.add_argument('--use_fil', action='store_true')
    ap.add_argument('--fil_batch_size', type=int, default=300000)
    ap.add_argument('--tau', type=float, default=2.0)
    ap.add_argument('--save_workers', type=int, default=4)
    ap.add_argument('--max_images', type=int, default=0, help='>0 时仅处理前 N 张用于测速')
    args = ap.parse_args()

    cp.cuda.Device(args.gpu_id).use()

    left_list = list_png_sorted(args.disp_left_dir)
    right_list = list_png_sorted(args.disp_right_dir)
    left_list, right_list = align_two(left_list, right_list)
    if not left_list:
        raise RuntimeError('无对齐的左右视差 PNG')
    if args.max_images and args.max_images > 0:
        left_list = left_list[:args.max_images]
        right_list = right_list[:args.max_images]

    out_conf_dir = os.path.join(args.out_dir, 'confidence_pred')
    os.makedirs(out_conf_dir, exist_ok=True)

    model = joblib.load(args.model)
    fil = None
    if args.use_fil:
        fil = create_fil_from_cuml(model)
        if fil is not None:
            print('[INFO] 使用 NVIDIA FIL 进行推理加速')
        else:
            print('[WARN] FIL 创建失败，回退到 cuML RF')

    writer_pool = ThreadPoolExecutor(max_workers=args.save_workers)

    # 预热 GPU
    _ = cpx_ndimg.median_filter(cp.zeros((64,64), dtype=cp.float32), size=3)

    ok = 0
    t0 = time.time()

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

        feat_full = build_feature_map_15(dL_u16, dR_u16)
        inner = feat_full[1:H-1, 1:W-1].reshape(-1, feat_full.shape[-1])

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

        y_inner = preds_flat.reshape(H-2, W-2)
        cp.multiply(y_inner, (1.0/float(args.tau)), out=y_inner)
        cp.exp(y_inner, out=y_inner)
        cp.clip(y_inner, 0.0, 1.0, out=y_inner)
        cp.multiply(y_inner, 255.0, out=y_inner)
        conf_u8_inner = y_inner.astype(cp.uint8)

        conf_out = cp.zeros((H, W), dtype=cp.uint8)
        conf_out[1:H-1, 1:W-1] = conf_u8_inner
        res_numpy = conf_out.get()
        writer_pool.submit(cv2.imwrite, os.path.join(out_conf_dir, name), res_numpy)
        ok += 1

    writer_pool.shutdown(wait=True)
    total_s = time.time() - t0
    fps = ok / total_s if total_s > 0 else 0.0
    print(f'[DONE] 成功 {ok}/{len(left_list)} 用时 {total_s:.2f}s, {fps:.2f} FPS')


if __name__ == '__main__':
    main()

"""
示例：
python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/rf_sceneflow_test_tro_15feat_fast.py \
  --disp_left_dir  /root/autodl-tmp/给文浩用于跑mask/3.bike/disp/disp_left \
  --disp_right_dir /root/autodl-tmp/给文浩用于跑mask/3.bike/disp/disp_right \
  --model          /root/autodl-tmp/Sceneflow/rf_tro/rf_tro_15feat.pkl \
  --out_dir        /root/autodl-tmp/给文浩用于跑mask/3.bike/conf_15feat \
  --gpu_id 0 --use_fil --fil_batch_size 300000 --tau 5.0 --save_workers 6 --max_images 100
"""
