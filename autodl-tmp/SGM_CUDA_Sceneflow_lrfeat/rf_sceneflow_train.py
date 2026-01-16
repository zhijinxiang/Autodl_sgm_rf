#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rf_sceneflow_train.py (LR 特征版)
=================================

修改点：原始第 1 维特征 d (视差值) 替换为跨视差特征 cross = -abs(d_L - d_R(x - d_L, y))。
其余 16 维窗口统计仍基于左视差 d_L。

跨视差采样说明：
  对左图像素 (x,y) 及其左视差 d_L(x,y)，对应右图匹配像素坐标近似为 x_r = x - d_L(x,y)。
  使用最近邻 (floor) 采样右视差 d_R(y, x_r)。若越界或无效 (d_R==0) 则 cross=0。

输入：
  --disp-left-root   左视差根目录 (uint16: disp*256)
  --disp-right-root  右视差根目录 (与左文件同名结构)
  --conf-root        置信度 (uint8 0-255)

输出：训练好的 cuML RandomForestRegressor 模型 (joblib/pkl)。
"""
import os
import sys
import argparse
from pathlib import Path
import numpy as np
import cv2
from tqdm import tqdm
import joblib

cp = None
cpx_ndimg = None

def init_gpu(gpu_id: int):
    global cp, cpx_ndimg
    if gpu_id is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
    import cupy as _cp
    from cupyx.scipy import ndimage as _cpx_ndimg
    _cp.cuda.Device(0).use()
    cp = _cp
    cpx_ndimg = _cpx_ndimg
    from cuml.ensemble import RandomForestRegressor as cuRF
    return cuRF

def list_files(root: Path, pattern: str):
    return sorted([p for p in root.glob(pattern) if p.is_file()])

def align_three(left_list, right_list, conf_list):
    L = {p.name: p for p in left_list}
    R = {p.name: p for p in right_list}
    C = {p.name: p for p in conf_list}
    common = sorted(set(L) & set(R) & set(C))
    return [L[n] for n in common], [R[n] for n in common], [C[n] for n in common]


def compute_features_gpu(dispL: 'cp.ndarray') -> 'cp.ndarray':
    """基于左视差构造 16 维窗口统计特征 (不含跨视差)。"""
    H, W = dispL.shape
    feats = []
    disp2 = dispL * dispL
    half_sizes = (1,2,4,7)
    for half in half_sizes:
        k = 2*half + 1
        mean_k = cpx_ndimg.uniform_filter(dispL, size=k, mode='reflect')
        mean2_k = cpx_ndimg.uniform_filter(disp2, size=k, mode='reflect')
        var_k = cp.maximum(mean2_k - mean_k*mean_k, 0.0)
        std_k = cp.sqrt(var_k + 1e-6)
        med_k = cpx_ndimg.median_filter(dispL, size=k, mode='reflect')
        da_k = cp.abs(dispL - mean_k)
        med_diff = cp.abs(dispL - med_k)
        mad_k = cpx_ndimg.uniform_filter(med_diff, size=k, mode='reflect')
        block = cp.stack([da_k, std_k, med_diff, mad_k], axis=-1)
        feats.append(block)
    return cp.concatenate(feats, axis=-1)  # (H,W,16)


def compute_cross_feature(dispL: 'cp.ndarray', dispR: 'cp.ndarray') -> 'cp.ndarray':
    """计算跨视差特征 cross = -abs(dL - dR(x - dL, y))。
    dispL/dispR: (H,W) float32。
    返回 shape (H,W,1)。"""
    H,W = dispL.shape
    # 构建坐标网格
    xs = cp.arange(W, dtype=cp.float32)[None, :].repeat(H, axis=0)
    # 右视差采样位置
    xr = xs - dispL  # 可能非整数
    xr_int = cp.floor(xr).astype(cp.int32)
    valid = (xr_int >= 0) & (xr_int < W)
    # gather dR
    # 为简化使用索引构造 (H,W) 映射
    rows = cp.arange(H, dtype=cp.int32)[:, None].repeat(W, axis=1)
    dR_sample = cp.zeros((H,W), dtype=cp.float32)
    dR_sample[valid] = dispR[rows[valid], xr_int[valid]]
    # 无效或 dR_sample==0 视为 0 -> cross=0
    invalid = (~valid) | (dR_sample==0) | ~cp.isfinite(dR_sample)
    diff = cp.abs(dispL - dR_sample)
    cross = -diff
    cross[invalid] = -128.0
    return cross[..., None]


def build_dataset(left_paths, right_paths, conf_paths, max_disp: float | None, sample_step: int):
    all_feats = []
    all_conf = []
    for lp, rp, cp_path in tqdm(list(zip(left_paths, right_paths, conf_paths)), desc='Load+Feat', ncols=100):
        dL_u16 = cv2.imread(str(lp), cv2.IMREAD_UNCHANGED)
        dR_u16 = cv2.imread(str(rp), cv2.IMREAD_UNCHANGED)
        conf_u8 = cv2.imread(str(cp_path), cv2.IMREAD_GRAYSCALE)
        if dL_u16 is None or dR_u16 is None or conf_u8 is None:
            print('[跳过] 读取失败:', lp)
            continue
        if dL_u16.shape != dR_u16.shape or dL_u16.shape != conf_u8.shape:
            print('[跳过] 尺寸不匹配:', lp)
            continue
        dL = dL_u16.astype(np.float32)/256.0
        dR = dR_u16.astype(np.float32)/256.0
        if max_disp is not None:
            invalid = (dL_u16==0) | (dL > max_disp) | ~np.isfinite(dL)
        else:
            invalid = (dL_u16==0) | ~np.isfinite(dL)
        if sample_step>1:
            dL = dL[::sample_step, ::sample_step]
            dR = dR[::sample_step, ::sample_step]
            conf_u8 = conf_u8[::sample_step, ::sample_step]
            invalid = invalid[::sample_step, ::sample_step]
        valid_mask = ~invalid
        if not np.any(valid_mask):
            continue
        dL_gpu = cp.asarray(dL, dtype=cp.float32)
        dR_gpu = cp.asarray(dR, dtype=cp.float32)
        cross = compute_cross_feature(dL_gpu, dR_gpu)  # (H,W,1)
        win_feats = compute_features_gpu(dL_gpu)       # (H,W,16)
        feat_full = cp.concatenate([cross, win_feats], axis=-1)  # (H,W,17)
        feat_sel = feat_full[valid_mask]
        conf_vals = conf_u8[valid_mask].astype(np.float32)
        all_feats.append(feat_sel)
        all_conf.append(cp.asarray(conf_vals, dtype=cp.float32))
    if not all_feats:
        raise RuntimeError('无有效样本，检查输入路径或过滤条件。')
    features_gpu = cp.concatenate(all_feats, axis=0)
    targets_gpu = cp.concatenate(all_conf, axis=0)
    return features_gpu, targets_gpu


def save_model(model, path: Path):
    try:
        joblib.dump(model, path)
        print('[INFO] 模型保存:', path)
    except Exception as exc:
        print('[WARN] joblib 保存失败，使用 pickle:', exc)
        import pickle
        with open(str(path)+'.pkl','wb') as f: pickle.dump(model,f)


def main():
    ap = argparse.ArgumentParser(description='SceneFlow RF 训练 (LR 特征版)')
    ap.add_argument('--disp-left-root', required=True)
    ap.add_argument('--disp-right-root', required=True)
    ap.add_argument('--conf-root', required=True)
    ap.add_argument('--glob-disp', default='**/*.png')
    ap.add_argument('--glob-conf', default='**/*.png')
    ap.add_argument('--gpu-id', type=int, default=0)
    ap.add_argument('--n-estimators', type=int, default=100)
    ap.add_argument('--max-depth', type=int, default=16)
    ap.add_argument('--max-disp', type=float, default=None)
    ap.add_argument('--sample-step', type=int, default=1)
    ap.add_argument('--model-out', required=True)
    args = ap.parse_args()

    cuRF = init_gpu(args.gpu_id)
    left_root = Path(args.disp_left_root)
    right_root = Path(args.disp_right_root)
    conf_root = Path(args.conf_root)
    left_files = list_files(left_root, args.glob_disp)
    right_files = list_files(right_root, args.glob_disp)
    conf_files = list_files(conf_root, args.glob_conf)
    left_files, right_files, conf_files = align_three(left_files, right_files, conf_files)
    print(f'[INFO] 对齐样本数: {len(left_files)}')
    if len(left_files)==0:
        print('[ERR] 无对齐样本'); sys.exit(1)
    features_gpu, targets_gpu = build_dataset(left_files, right_files, conf_files, args.max_disp, args.sample_step)
    print(f'[INFO] 特征 shape={features_gpu.shape}, 标签 shape={targets_gpu.shape}')
    rf = cuRF(n_estimators=args.n_estimators, max_depth=args.max_depth, random_state=42)
    print(f'[INFO] 开始训练: n_estimators={args.n_estimators} max_depth={args.max_depth}')
    rf.fit(features_gpu, targets_gpu, convert_dtype=False)
    print('[DONE] 训练结束')
    save_model(rf, Path(args.model_out))

if __name__ == '__main__':
    main()

"""
python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/rf_sceneflow_train.py \
  --disp-left-root /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/driving_111_lr/disp_left \
  --disp-right-root /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/driving_111_lr/disp_right \
  --conf-root /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/driving_111_lr/conf_results/conf_u8 \
  --glob-disp "**/*.png" \
  --glob-conf "**/*.png" \
  --gpu-id 0 \
  --n-estimators 200 \
  --max-depth 20 \
  --sample-step 1 \
  --max-disp 256 \
  --model-out /root/autodl-tmp/Sceneflow/driving_111_lrfeat_results/rf_sceneflow_lrfeat.pkl
"""