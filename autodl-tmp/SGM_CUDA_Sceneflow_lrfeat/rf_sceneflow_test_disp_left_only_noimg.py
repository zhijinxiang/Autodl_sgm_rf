#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rf_sceneflow_test_disp_left_only_noimg.py
=========================================
推理脚本（不使用左目图像特征）：
- 特征仅包含：disp_pred、窗口统计 (k=3/7/11/15: med_diff/std/range)，共 13 维。
- 不包含 cross_lr、mask_invalid、左目梯度。
- 输出：out_dir/confidence_pred/<name>.png (uint8, 0-255)。
- 支持 FIL 推理与线程池异步保存，固定只跑前 500 张用于测速。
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

MAX_IMAGES = 500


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


def build_feature_map_optimized(dL_u16: np.ndarray) -> 'cp.ndarray':
    H, W = dL_u16.shape
    n_feats = 13  # 1 disp + 4 windows * 3 stats
    feat_full = cp.empty((H, W, n_feats), dtype=cp.float32)

    # 视差归一化到 float32
    dL_gpu = cp.asarray(dL_u16, dtype=cp.float32)
    dL_gpu *= (1.0 / 256.0)
    feat_full[..., 0] = dL_gpu

    # 窗口统计特征
    idx = 1
    for k in (3, 7, 11, 15):
        # median diff
        med_k = cpx_ndimg.median_filter(dL_gpu, size=k, mode='reflect')
        cp.subtract(dL_gpu, med_k, out=med_k)
        cp.abs(med_k, out=med_k)
        feat_full[..., idx] = med_k
        idx += 1

        # std
        mean_k = cpx_ndimg.uniform_filter(dL_gpu, size=k, mode='reflect')
        dL_sq = cp.square(dL_gpu)
        mean2_k = cpx_ndimg.uniform_filter(dL_sq, size=k, mode='reflect')
        cp.multiply(mean_k, mean_k, out=mean_k)
        cp.subtract(mean2_k, mean_k, out=mean2_k)
        cp.maximum(mean2_k, 0.0, out=mean2_k)
        cp.sqrt(mean2_k, out=mean2_k)
        feat_full[..., idx] = mean2_k
        idx += 1

        # range
        max_k = cpx_ndimg.maximum_filter(dL_gpu, size=k, mode='reflect')
        min_k = cpx_ndimg.minimum_filter(dL_gpu, size=k, mode='reflect')
        cp.subtract(max_k, min_k, out=max_k)
        feat_full[..., idx] = max_k
        idx += 1

    return feat_full


def main():
    ap = argparse.ArgumentParser(description='SceneFlow RF 推理（无左目特征）')
    ap.add_argument('--disp_left_dir', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--gpu_id', type=int, default=0)
    ap.add_argument('--use_fil', action='store_true')
    ap.add_argument('--fil_batch_size', type=int, default=100000)
    ap.add_argument('--tau', type=float, default=2.0)
    ap.add_argument('--save_workers', type=int, default=4, help='异步保存图片的线程数')
    args = ap.parse_args()

    cp.cuda.Device(args.gpu_id).use()

    left_list = list_png_sorted(args.disp_left_dir)
    if not left_list:
        raise RuntimeError('左视差目录无 PNG')
    left_list = left_list[:MAX_IMAGES]

    out_conf_dir = os.path.join(args.out_dir, 'confidence_pred')
    os.makedirs(out_conf_dir, exist_ok=True)

    print(f"[INFO] 加载模型: {args.model}")
    model = joblib.load(args.model)
    fil = None
    if args.use_fil:
        fil = create_fil_from_cuml(model)
        if fil is not None:
            print('[INFO] 使用 NVIDIA FIL 加速推理')
        else:
            print('[WARN] FIL 创建失败，回退到 cuML RF')

    writer_pool = ThreadPoolExecutor(max_workers=args.save_workers)

    # 预热 GPU
    dummy = cp.zeros((100, 100), dtype=cp.float32)
    _ = cpx_ndimg.median_filter(dummy, size=3)

    print('[INFO] 开始推理循环...')
    start_ts = time.time()
    ok = 0

    for lp in tqdm(left_list, desc='推理', ncols=100):
        try:
            name = os.path.basename(lp)
            dL_u16 = cv2.imread(lp, cv2.IMREAD_UNCHANGED)
            if dL_u16 is None:
                continue
            H, W = dL_u16.shape
            if H < 3 or W < 3:
                continue

            feat_full = build_feature_map_optimized(dL_u16)
            inner = feat_full[1:H-1, 1:W-1].reshape(-1, feat_full.shape[-1])

            if fil is not None and hasattr(fil, 'predict'):
                if args.fil_batch_size > 0 and inner.shape[0] > args.fil_batch_size:
                    preds_flat = fil.predict(inner)
                else:
                    preds_flat = fil.predict(inner)
            else:
                preds_flat = model.predict(inner, convert_dtype=False)

            y_inner = preds_flat.reshape(H-2, W-2)
            scale = 1.0 / float(args.tau)
            cp.multiply(y_inner, scale, out=y_inner)
            cp.exp(y_inner, out=y_inner)
            cp.clip(y_inner, 0.0, 1.0, out=y_inner)
            cp.multiply(y_inner, 255.0, out=y_inner)
            conf_u8_inner = y_inner.astype(cp.uint8)

            conf_out = cp.zeros((H, W), dtype=cp.uint8)
            conf_out[1:H-1, 1:W-1] = conf_u8_inner

            res_numpy = conf_out.get()
            out_path = os.path.join(out_conf_dir, name)
            writer_pool.submit(cv2.imwrite, out_path, res_numpy)
            ok += 1
        except Exception as e:
            print(f"[ERR] 处理 {name} 失败: {e}")
            continue

    writer_pool.shutdown(wait=True)
    total_s = time.time() - start_ts
    avg_ms = (total_s / max(ok, 1)) * 1000.0
    fps = ok / total_s if total_s > 0 else 0.0
    print(f'[DONE] 成功 {ok}/{len(left_list)} 用时 {total_s:.2f}s, 平均 {avg_ms:.2f} ms/张, {fps:.2f} FPS')


if __name__ == '__main__':
    main()

"""
python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/rf_sceneflow_test_disp_left_only_noimg.py \
  --disp_left_dir /root/autodl-tmp/给文浩用于跑mask/3.bike/disp/disp_left \
  --model /root/autodl-tmp/Sceneflow/rf_tro/rf_tro_disp_left_only.pkl \
  --out_dir /root/autodl-tmp/给文浩用于跑mask/3.bike/conf_disp_left_only \
  --gpu_id 0 \
  --use_fil \
  --fil_batch_size 400000 \
  --tau 5.0
"""