#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rf_test_cudasgm.py (LR 特征版)
=============================

推理阶段使用训练好的随机森林模型 (cuML / FIL) 对左视差生成置信度图。
与原版差异：第 1 维特征替换为 cross = -abs(d_L - d_R(x - d_L, y))。
其余 16 维窗口统计仍基于左视差。

输入：
  --disp_left_dir   左视差目录 (uint16 disp*256)
  --disp_right_dir  右视差目录 (与左文件同名)
  --model           训练好的模型

输出：
  out_dir/confidence_pred/<name>.png (uint8 0-255)
  可选 out_dir/confidence_vis/<name>.png 伪彩
"""
import os
import sys
import argparse
import cv2
import numpy as np
from tqdm import tqdm
import joblib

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
    """Attempt to create a FIL predictor from a cuML RF model.
    Tries multiple APIs to be compatible across cuML versions.
    Returns a FIL-like object with .predict() or None if not available.
    """
    # Preferred modern API on newer cuML
    try:
        if hasattr(model, 'as_fil'):
            fil = model.as_fil()
            return fil
    except Exception:
        pass

    # Older static API
    try:
        if ForestInference is not None and hasattr(ForestInference, 'load_from_cuml'):
            fil = ForestInference.load_from_cuml(model, output_class=False)
            return fil
    except Exception:
        pass

    # Very old fallback on model instance
    try:
        if hasattr(model, 'convert_to_fil_model'):
            fil = model.convert_to_fil_model()
            return fil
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
    H,W = dL_gpu.shape
    feats = []
    disp2 = dL_gpu * dL_gpu
    half_sizes = (1,2,4,7)
    for half in half_sizes:
        k = 2*half + 1
        mean_k = cpx_ndimg.uniform_filter(dL_gpu, size=k, mode='reflect')
        mean2_k = cpx_ndimg.uniform_filter(disp2, size=k, mode='reflect')
        var_k = cp.maximum(mean2_k - mean_k*mean_k, 0.0)
        std_k = cp.sqrt(var_k + 1e-6)
        med_k = cpx_ndimg.median_filter(dL_gpu, size=k, mode='reflect')
        da_k = cp.abs(dL_gpu - mean_k)
        med_diff = cp.abs(dL_gpu - med_k)
        mad_k = cpx_ndimg.uniform_filter(med_diff, size=k, mode='reflect')
        block = cp.stack([da_k, std_k, med_diff, mad_k], axis=-1)
        feats.append(block)
    return cp.concatenate(feats, axis=-1)  # (H,W,16)


def compute_cross_feature(dL_gpu: 'cp.ndarray', dR_gpu: 'cp.ndarray') -> 'cp.ndarray':
    H,W = dL_gpu.shape
    xs = cp.arange(W, dtype=cp.float32)[None,:].repeat(H,axis=0)
    xr = xs - dL_gpu
    xr_int = cp.floor(xr).astype(cp.int32)
    valid = (xr_int>=0)&(xr_int<W)
    rows = cp.arange(H,dtype=cp.int32)[:,None].repeat(W,axis=1)
    dR_sample = cp.zeros((H,W), dtype=cp.float32)
    dR_sample[valid] = dR_gpu[rows[valid], xr_int[valid]]
    invalid = (~valid) | (dR_sample==0) | ~cp.isfinite(dR_sample)
    diff = cp.abs(dL_gpu - dR_sample)
    cross = -diff
    cross[invalid] = -128.0
    return cross[...,None]


def build_feature_map(dL_u16: np.ndarray, dR_u16: np.ndarray) -> 'cp.ndarray':
    dL = dL_u16.astype(np.float32)/256.0
    dR = dR_u16.astype(np.float32)/256.0
    dL_gpu = cp.asarray(dL, dtype=cp.float32)
    dR_gpu = cp.asarray(dR, dtype=cp.float32)
    cross = compute_cross_feature(dL_gpu, dR_gpu)      # (H,W,1)
    win_feats = compute_window_feats(dL_gpu)           # (H,W,16)
    feat_full = cp.concatenate([cross, win_feats], axis=-1)  # (H,W,17)
    return feat_full


def infer_one(l_path, r_path, model, fil, out_conf, out_vis=None, fil_batch_size=0):
    dL_u16 = cv2.imread(l_path, cv2.IMREAD_UNCHANGED)
    dR_u16 = cv2.imread(r_path, cv2.IMREAD_UNCHANGED)
    if dL_u16 is None or dR_u16 is None:
        print('[跳过] 读取失败', l_path)
        return False
    if dL_u16.shape != dR_u16.shape:
        print('[跳过] 尺寸不匹配', l_path)
        return False
    H,W = dL_u16.shape
    if H<3 or W<3:
        print('[跳过] 尺寸过小', l_path)
        return False
    feat_full = build_feature_map(dL_u16, dR_u16)
    inner = feat_full[1:H-1,1:W-1].reshape(-1,17)
    if fil is not None and hasattr(fil, 'predict'):
        if fil_batch_size>0 and inner.shape[0] > fil_batch_size:
            parts=[]
            for s in range(0, inner.shape[0], fil_batch_size):
                parts.append(fil.predict(inner[s:s+fil_batch_size]))
            preds_flat = cp.concatenate(parts, axis=0)
        else:
            preds_flat = fil.predict(inner)
    else:
        preds_flat = model.predict(inner, convert_dtype=False)
    conf_map = cp.zeros((H,W), dtype=cp.float32)
    conf_map[1:H-1,1:W-1] = preds_flat.reshape(H-2,W-2)
    conf_u8 = cp.clip(conf_map,0,255).astype(cp.uint8).get()
    cv2.imwrite(out_conf, conf_u8)
    if out_vis is not None:
        try:
            import matplotlib.cm as cm
            colored = (cm.inferno(conf_u8.astype(np.float32)/255.0)[...,:3]*255).astype(np.uint8)
            cv2.imwrite(out_vis, colored)
        except Exception as e:
            print('[WARN] 可视化失败', e)
    return True


def main():
    ap = argparse.ArgumentParser(description='CUDA SGM RF 置信度推理 (LR 特征版)')
    ap.add_argument('--disp_left_dir', required=True)
    ap.add_argument('--disp_right_dir', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--gpu_id', type=int, default=0)
    ap.add_argument('--vis', action='store_true')
    ap.add_argument('--use_fil', action='store_true')
    ap.add_argument('--fil_batch_size', type=int, default=0)
    args = ap.parse_args()

    if not os.path.isdir(args.disp_left_dir) or not os.path.isdir(args.disp_right_dir):
        raise RuntimeError('输入视差目录不存在')
    os.makedirs(args.out_dir, exist_ok=True)
    out_conf_dir = os.path.join(args.out_dir, 'confidence_pred')
    out_vis_dir = os.path.join(args.out_dir, 'confidence_vis')
    os.makedirs(out_conf_dir, exist_ok=True)
    if args.vis: os.makedirs(out_vis_dir, exist_ok=True)

    cp.cuda.Device(args.gpu_id).use()
    print('[INFO] 加载模型:', args.model)
    model = joblib.load(args.model)
    fil = None
    if args.use_fil:
        fil = create_fil_from_cuml(model)
        if fil is not None:
            print('[INFO] 已创建 FIL 推理对象')
        else:
            print('[WARN] 未能创建 FIL，回退到 cuML RF 预测')

    left_list = list_png_sorted(args.disp_left_dir)
    right_list = list_png_sorted(args.disp_right_dir)
    left_list, right_list = align_two(left_list, right_list)
    if not left_list:
        raise RuntimeError('无对齐视差 PNG')

    ok = 0
    for lp, rp in tqdm(list(zip(left_list, right_list)), desc='推理', ncols=100):
        name = os.path.basename(lp)
        out_c = os.path.join(out_conf_dir, name)
        out_v = os.path.join(out_vis_dir, name) if args.vis else None
        if infer_one(lp, rp, model, fil, out_c, out_v, args.fil_batch_size):
            ok += 1
    print(f'[DONE] 成功 {ok}/{len(left_list)}')

if __name__ == '__main__':
    main()

"""
python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/rf_test_cudasgm.py \
  --disp_left_dir /root/autodl-tmp/2.1black_bright/black_bright_lr_disp/disp_left \
  --disp_right_dir /root/autodl-tmp/2.1black_bright/black_bright_lr_disp/disp_right \
  --model /root/autodl-tmp/Sceneflow/driving_111_lrfeat_results/rf_sceneflow_lrfeat.pkl \
  --out_dir /root/autodl-tmp/2.1black_bright/black_bright_lr_disp/conf_predict \
  --gpu_id 0 \
  --vis \
  --use_fil \
  --fil_batch_size 200000
# 输出: infer_out/confidence_pred 与 confidence_vis
"""