#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rf_sceneflow_test_tro.py
========================

推理脚本（disp_pred 特征版），与 rf_sceneflow_train_tro.py 对齐：
- cross_RL_back 改为直接使用预测视差值 disp_pred (= dL)。
- 保留 cross_LR(双线性)、mask_invalid、一组窗口统计(3/7/11/15，每窗3维)，可选左图梯度两维。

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
    # 尝试将 cuML RF 模型转换为 FIL，加速推理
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
    # 按文件名排序列出 PNG 路径
    files = [f for f in os.listdir(dirpath) if f.endswith('.png')]
    files.sort()
    return [os.path.join(dirpath, f) for f in files]


def align_two(a_list, b_list):
    # 按文件名求交集并对齐左右视差列表
    A = {os.path.basename(p): p for p in a_list}
    B = {os.path.basename(p): p for p in b_list}
    common = sorted(set(A) & set(B))
    return [A[n] for n in common], [B[n] for n in common]


def compute_window_feats(dL_gpu: 'cp.ndarray') -> 'cp.ndarray':
    # 多尺度窗口统计：中值偏差、标准差、极差（四个尺度，共 12 维）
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
    # 返回特征列名称，便于日志与可视化
    names = ['cross_lr', 'mask_invalid', 'disp_pred']
    for k in (3, 7, 11, 15):
        names += [f'med_diff_k{k}', f'std_k{k}', f'range_k{k}']
    if use_grad:
        names += ['grad_mean_k9', 'grad_std_k9']
    return names


def sample_dR_bilinear(dR_gpu: 'cp.ndarray', xr_gpu: 'cp.ndarray', rows_gpu: 'cp.ndarray'):
    # 在右视差图上做 1D 双线性采样，返回采样值及有效掩码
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


def compute_cross_and_mask(dL_gpu: 'cp.ndarray', dR_gpu: 'cp.ndarray') -> ('cp.ndarray', 'cp.ndarray'):
    # 计算 cross_lr = -|dL - dR(x-dL)| 和 mask_invalid（越界/无效/NaN）
    H, W = dL_gpu.shape
    xs = cp.arange(W, dtype=cp.float32)[None, :].repeat(H, axis=0)
    rows = cp.arange(H, dtype=cp.int32)[:, None].repeat(W, axis=1)
    xr = xs - dL_gpu
    dR_smpl, valid_lr = sample_dR_bilinear(dR_gpu, xr, rows)
    diff_lr = cp.abs(dL_gpu - dR_smpl)
    cross_lr = -diff_lr
    # 推理同样采用非正视差为无效的规则
    mask_invalid = (~valid_lr) | (dR_smpl <= 0) | (~cp.isfinite(dR_smpl))
    cross_lr = cross_lr[..., None]
    mask_invalid = mask_invalid.astype(cp.float32)[..., None]
    return cross_lr, mask_invalid


def compute_grad_feats(img_u8: np.ndarray) -> np.ndarray:
    # Sobel 梯度幅值，用于纹理特征
    gray = img_u8 if img_u8.ndim == 2 else cv2.cvtColor(img_u8, cv2.COLOR_BGR2GRAY)
    gradx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grady = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gradx * gradx + grady * grady)
    return mag.astype(np.float32)


def build_feature_map(dL_u16: np.ndarray, dR_u16: np.ndarray, img_u8: np.ndarray | None) -> 'cp.ndarray':
    # 构建整图特征张量：(H,W,C)，含 cross_lr、mask、disp_pred、多尺度窗口统计，可选梯度特征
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


def main():
    # 推理入口：加载模型与数据，构建特征，运行 RF/FIL 预测并生成置信度图
    ap = argparse.ArgumentParser(description='SceneFlow RF 推理（disp_pred 特征版）')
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
            print('[INFO] 特征列:')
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
示例：
python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/rf_sceneflow_test_tro.py \
  --disp_left_dir /root/autodl-tmp/给文浩用于跑mask/1.chairloopeuroc/disp/disp_left \
  --disp_right_dir /root/autodl-tmp/给文浩用于跑mask/1.chairloopeuroc/disp/disp_right \
  --left_image_dir /root/autodl-tmp/给文浩用于跑mask/1.chairloopeuroc/cam0/data \
  --model /root/autodl-tmp/Sceneflow/rf_tro/rf_tro.pkl \
  --out_dir /root/autodl-tmp/给文浩用于跑mask/1.chairloopeuroc/conf_tau5 \
  --gpu_id 0 \
  --vis \
  --use_fil \
  --fil_batch_size 80000 \
  --tau 5.0

python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/rf_sceneflow_test_tro.py \
  --disp_left_dir /root/autodl-tmp/给文浩用于跑mask/2.2black_blackeuroc/disp/disp_left \
  --disp_right_dir /root/autodl-tmp/给文浩用于跑mask/2.2black_blackeuroc/disp/disp_right \
  --left_image_dir /root/autodl-tmp/给文浩用于跑mask/2.2black_blackeuroc/mav0/cam0/data \
  --model /root/autodl-tmp/Sceneflow/rf_tro/rf_tro.pkl \
  --out_dir /root/autodl-tmp/给文浩用于跑mask/2.2black_blackeuroc/conf_tau5 \
  --gpu_id 0 \
  --vis \
  --use_fil \
  --fil_batch_size 80000 \
  --tau 5.0

python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/rf_sceneflow_test_tro.py \
  --disp_left_dir /root/autodl-tmp/给文浩用于跑mask/3.bike/disp/disp_left \
  --disp_right_dir /root/autodl-tmp/给文浩用于跑mask/3.bike/disp/disp_right \
  --left_image_dir /root/autodl-tmp/给文浩用于跑mask/3.bike/mav0/cam0/data \
  --model /root/autodl-tmp/Sceneflow/rf_tro/rf_tro.pkl \
  --out_dir /root/autodl-tmp/给文浩用于跑mask/3.bike/conf_tau5 \
  --gpu_id 0 \
  --vis \
  --use_fil \
  --fil_batch_size 80000 \
  --tau 5.0

python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/rf_sceneflow_test_tro.py \
  --disp_left_dir /root/autodl-tmp/给文浩用于跑mask/5.long_underground/disp/disp_left \
  --disp_right_dir /root/autodl-tmp/给文浩用于跑mask/5.long_underground/disp/disp_right \
  --left_image_dir /root/autodl-tmp/给文浩用于跑mask/5.long_underground/mav0/cam0/data \
  --model /root/autodl-tmp/Sceneflow/rf_tro/rf_tro.pkl \
  --out_dir /root/autodl-tmp/给文浩用于跑mask/5.long_underground/conf_tau5 \
  --gpu_id 0 \
  --vis \
  --use_fil \
  --fil_batch_size 80000 \
  --tau 5.0

python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/rf_sceneflow_test_tro.py \
  --disp_left_dir /root/autodl-tmp/给文浩用于跑mask/6.centralbuilding/disp/disp_left \
  --disp_right_dir /root/autodl-tmp/给文浩用于跑mask/6.centralbuilding/disp/disp_right \
  --left_image_dir /root/autodl-tmp/给文浩用于跑mask/6.centralbuilding/mav0/cam0/data \
  --model /root/autodl-tmp/Sceneflow/rf_tro/rf_tro.pkl \
  --out_dir /root/autodl-tmp/给文浩用于跑mask/6.centralbuilding/conf_tau5 \
  --gpu_id 0 \
  --vis \
  --use_fil \
  --fil_batch_size 80000 \
  --tau 5.0

python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/rf_sceneflow_test_tro.py \
  --disp_left_dir /root/autodl-tmp/给文浩用于跑mask/7.carpark/disp/disp_left \
  --disp_right_dir /root/autodl-tmp/给文浩用于跑mask/7.carpark/disp/disp_right \
  --left_image_dir /root/autodl-tmp/给文浩用于跑mask/7.carpark/mav0/cam0/data \
  --model /root/autodl-tmp/Sceneflow/rf_tro/rf_tro.pkl \
  --out_dir /root/autodl-tmp/给文浩用于跑mask/7.carpark/conf_tau5 \
  --gpu_id 0 \
  --vis \
  --use_fil \
  --fil_batch_size 80000 \
  --tau 5.0
"""
