# #!/usr/bin/env python3
# # -*- coding: utf-8 -*-
# """
# rf_sceneflow_fast_confidence.py
# ================================

# 精简加速版推理脚本：仅生成 confidence_pred，不做可视化，不读取左图梯度。
# 在保持与 rf_sceneflow_test_tro.py 相同的特征核心（不含梯度）与输出规则下，
# 减少不必要的 CPU/GPU 往返与日志开销，支持 FIL 推理与批量预测以提升速度。

# 输出：
#     out_dir/confidence_pred/<name>.png  uint8 0-255
# """
# import os
# import sys
# import argparse
# import cv2
# import numpy as np
# import joblib
# import time
# from tqdm import tqdm

# try:
#     import cupy as cp
#     from cupyx.scipy import ndimage as cpx_ndimg
# except Exception as exc:
#     print('[FATAL] 需要 cupy 与 cupyx.scipy.ndimage:', exc)
#     sys.exit(1)

# try:
#     from cuml.fil import ForestInference
# except Exception:
#     ForestInference = None


# def create_fil_from_cuml(model):
#     # 转换 cuML RF 模型到 FIL 以提升推理速度
#     try:
#         if hasattr(model, 'as_fil'):
#             return model.as_fil()
#     except Exception:
#         pass
#     try:
#         if ForestInference is not None and hasattr(ForestInference, 'load_from_cuml'):
#             return ForestInference.load_from_cuml(model, output_class=False)
#     except Exception:
#         pass
#     try:
#         if hasattr(model, 'convert_to_fil_model'):
#             return model.convert_to_fil_model()
#     except Exception:
#         pass
#     return None


# def list_png_sorted(dirpath):
#     files = [f for f in os.listdir(dirpath) if f.endswith('.png')]
#     files.sort()
#     return [os.path.join(dirpath, f) for f in files]


# def align_two(a_list, b_list):
#     A = {os.path.basename(p): p for p in a_list}
#     B = {os.path.basename(p): p for p in b_list}
#     common = sorted(set(A) & set(B))
#     return [A[n] for n in common], [B[n] for n in common]


# def sample_dR_bilinear(dR_gpu: 'cp.ndarray', xr_gpu: 'cp.ndarray', rows_gpu: 'cp.ndarray'):
#     H, W = dR_gpu.shape
#     j0 = cp.floor(xr_gpu).astype(cp.int32)
#     alpha = xr_gpu - j0.astype(cp.float32)
#     j1 = j0 + 1
#     valid0 = (j0 >= 0) & (j0 < W)
#     valid1 = (j1 >= 0) & (j1 < W)
#     d0 = cp.zeros_like(xr_gpu, dtype=cp.float32)
#     d1 = cp.zeros_like(xr_gpu, dtype=cp.float32)
#     d0[valid0] = dR_gpu[rows_gpu[valid0], j0[valid0]]
#     d1[valid1] = dR_gpu[rows_gpu[valid1], j1[valid1]]
#     both = valid0 & valid1
#     smpl = cp.zeros_like(xr_gpu, dtype=cp.float32)
#     smpl[both] = (1.0 - alpha[both]) * d0[both] + alpha[both] * d1[both]
#     smpl[valid0 & (~valid1)] = d0[valid0 & (~valid1)]
#     smpl[(~valid0) & valid1] = d1[(~valid0) & valid1]
#     valid_any = valid0 | valid1
#     return smpl, valid_any


# def compute_cross_and_mask(dL_gpu: 'cp.ndarray', dR_gpu: 'cp.ndarray'):
#     H, W = dL_gpu.shape
#     xs = cp.arange(W, dtype=cp.float32)[None, :].repeat(H, axis=0)
#     rows = cp.arange(H, dtype=cp.int32)[:, None].repeat(W, axis=1)
#     xr = xs - dL_gpu
#     dR_smpl, valid_lr = sample_dR_bilinear(dR_gpu, xr, rows)
#     diff_lr = cp.abs(dL_gpu - dR_smpl)
#     cross_lr = -diff_lr
#     mask_invalid = (~valid_lr) | (dR_smpl <= 0) | (~cp.isfinite(dR_smpl))
#     cross_lr = cross_lr[..., None]
#     mask_invalid = mask_invalid.astype(cp.float32)[..., None]
#     return cross_lr, mask_invalid


# def compute_window_feats(dL_gpu: 'cp.ndarray') -> 'cp.ndarray':
#     feats = []
#     for half in (1, 3, 5, 7):  # k = 3,7,11,15
#         k = 2 * half + 1
#         med_k = cpx_ndimg.median_filter(dL_gpu, size=k, mode='reflect')
#         med_diff = cp.abs(dL_gpu - med_k)
#         mean_k = cpx_ndimg.uniform_filter(dL_gpu, size=k, mode='reflect')
#         mean2_k = cpx_ndimg.uniform_filter(dL_gpu * dL_gpu, size=k, mode='reflect')
#         var_k = cp.maximum(mean2_k - mean_k * mean_k, 0.0)
#         std_k = cp.sqrt(var_k + 1e-6)
#         max_k = cpx_ndimg.maximum_filter(dL_gpu, size=k, mode='reflect')
#         min_k = cpx_ndimg.minimum_filter(dL_gpu, size=k, mode='reflect')
#         range_k = cp.maximum(max_k - min_k, 0.0)
#         feats.append(cp.stack([med_diff, std_k, range_k], axis=-1))
#     return cp.concatenate(feats, axis=-1)


# def compute_grad_feats(img_u8: np.ndarray) -> np.ndarray:
#     gray = img_u8 if img_u8.ndim == 2 else cv2.cvtColor(img_u8, cv2.COLOR_BGR2GRAY)
#     gradx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
#     grady = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
#     mag = np.sqrt(gradx * gradx + grady * grady)
#     return mag.astype(np.float32)


# def build_feature_map(dL_u16: np.ndarray, dR_u16: np.ndarray, img_u8: np.ndarray | None) -> 'cp.ndarray':
#     dL = dL_u16.astype(np.float32) / 256.0
#     dR = dR_u16.astype(np.float32) / 256.0
#     dL_gpu = cp.asarray(dL, dtype=cp.float32)
#     dR_gpu = cp.asarray(dR, dtype=cp.float32)
#     cross_lr, mask_invalid = compute_cross_and_mask(dL_gpu, dR_gpu)
#     win_feats = compute_window_feats(dL_gpu)
#     disp_pred = dL_gpu[..., None]
#     feats = [cross_lr, mask_invalid, disp_pred, win_feats]
#     if img_u8 is not None:
#         mag = compute_grad_feats(img_u8)
#         mag_gpu = cp.asarray(mag, dtype=cp.float32)
#         mean9 = cpx_ndimg.uniform_filter(mag_gpu, size=9, mode='reflect')
#         mean2_9 = cpx_ndimg.uniform_filter(mag_gpu * mag_gpu, size=9, mode='reflect')
#         var9 = cp.maximum(mean2_9 - mean9 * mean9, 0.0)
#         std9 = cp.sqrt(var9 + 1e-6)
#         grad_block = cp.stack([mean9, std9], axis=-1)
#         feats.append(grad_block)
#     feat_full = cp.concatenate(feats, axis=-1)
#     return feat_full


# def main():
#     ap = argparse.ArgumentParser(description='SceneFlow RF 快速推理（保持功能一致，读取左图梯度，仅输出 confidence_pred）')
#     ap.add_argument('--disp_left_dir', required=True)
#     ap.add_argument('--disp_right_dir', required=True)
#     ap.add_argument('--model', required=True)
#     ap.add_argument('--out_dir', required=True)
#     ap.add_argument('--left_image_dir', default=None)
#     ap.add_argument('--gpu_id', type=int, default=0)
#     ap.add_argument('--use_fil', action='store_true')
#     ap.add_argument('--fil_batch_size', type=int, default=100000)
#     ap.add_argument('--tau', type=float, default=2.0)
#     ap.add_argument('--max_images', type=int, default=500, help='仅处理前N张用于速度测试，默认500；<=0表示不限制')
#     args = ap.parse_args()

#     cp.cuda.Device(args.gpu_id).use()

#     left_list = list_png_sorted(args.disp_left_dir)
#     right_list = list_png_sorted(args.disp_right_dir)
#     left_list, right_list = align_two(left_list, right_list)
#     if not left_list:
#         raise RuntimeError('无对齐视差 PNG')
#     if args.max_images and args.max_images > 0:
#         left_list = left_list[:args.max_images]
#         right_list = right_list[:args.max_images]

#     out_conf_dir = os.path.join(args.out_dir, 'confidence_pred')
#     os.makedirs(out_conf_dir, exist_ok=True)

#     model = joblib.load(args.model)
#     fil = None
#     if args.use_fil:
#         fil = create_fil_from_cuml(model)
#         if fil is not None:
#             print('[INFO] 使用 FIL 推理')
#         else:
#             print('[WARN] FIL 创建失败，使用 cuML RF')

#     ok = 0
#     start_ts = time.time()
#     for lp, rp in tqdm(list(zip(left_list, right_list)), desc='推理', ncols=100):
#         name = os.path.basename(lp)
#         dL_u16 = cv2.imread(lp, cv2.IMREAD_UNCHANGED)
#         dR_u16 = cv2.imread(rp, cv2.IMREAD_UNCHANGED)
#         if dL_u16 is None or dR_u16 is None:
#             continue
#         if dL_u16.shape != dR_u16.shape:
#             continue
#         H, W = dL_u16.shape
#         if H < 3 or W < 3:
#             continue

#         img_u8 = None
#         if args.left_image_dir:
#             ip = os.path.join(args.left_image_dir, name)
#             if os.path.exists(ip):
#                 img_u8 = cv2.imread(ip, cv2.IMREAD_UNCHANGED)

#         feat_full = build_feature_map(dL_u16, dR_u16, img_u8)
#         inner = feat_full[1:H-1, 1:W-1].reshape(-1, feat_full.shape[-1])

#         if fil is not None and hasattr(fil, 'predict'):
#             if args.fil_batch_size > 0 and inner.shape[0] > args.fil_batch_size:
#                 parts = []
#                 for s in range(0, inner.shape[0], args.fil_batch_size):
#                     parts.append(fil.predict(inner[s:s+args.fil_batch_size]))
#                 preds_flat = cp.concatenate(parts, axis=0)
#             else:
#                 preds_flat = fil.predict(inner)
#         else:
#             preds_flat = model.predict(inner, convert_dtype=False)

#         y_inner = preds_flat.reshape(H-2, W-2)
#         conf_inner = cp.clip(cp.exp(y_inner / float(args.tau)), 0.0, 1.0)
#         conf_u8_inner = (conf_inner * 255.0).astype(cp.uint8)
#         # 仅将 inner 写出，避免整图回传再赋值
#         conf_out = cp.zeros((H, W), dtype=cp.uint8)
#         conf_out[1:H-1, 1:W-1] = conf_u8_inner
#         conf_u8 = conf_out.get()
#         cv2.imwrite(os.path.join(out_conf_dir, name), conf_u8)
#         ok += 1

#     total_s = time.time() - start_ts
#     avg_ms = (total_s / max(ok, 1)) * 1000.0
#     fps = ok / total_s if total_s > 0 else 0.0
#     print(f'[DONE] 成功 {ok}/{len(left_list)} 用时 {total_s:.2f}s, 平均 {avg_ms:.2f} ms/张, {fps:.2f} FPS')


# if __name__ == '__main__':
#     main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rf_sceneflow_fast_confidence_optimized.py
=========================================

极致优化版推理脚本：
1. Async I/O: 异步保存图片，不阻塞 GPU。
2. GPU Gradient: 梯度计算全在 GPU 完成，减少 PCI-E 传输。
3. Memory: 预分配特征显存，减少 concatenate/stack 开销。
4. Caching: 缓存坐标网格。
"""
import os
import sys
import argparse
import cv2
import numpy as np
import joblib
import time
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


# --- 全局缓存，避免每帧重复创建网格 ---
_GRID_CACHE = {}

def get_grid_gpu(H, W, dtype=cp.float32):
    key = (H, W)
    if key not in _GRID_CACHE:
        xs = cp.arange(W, dtype=dtype)[None, :].repeat(H, axis=0)
        rows = cp.arange(H, dtype=cp.int32)[:, None].repeat(W, axis=1)
        _GRID_CACHE[key] = (xs, rows)
    return _GRID_CACHE[key]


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


def sample_dR_bilinear_opt(dR_gpu, xr_gpu, rows_gpu):
    """优化版双线性采样，复用 rows_gpu"""
    H, W = dR_gpu.shape
    j0 = cp.floor(xr_gpu).astype(cp.int32)
    alpha = xr_gpu - j0.astype(cp.float32)
    j1 = j0 + 1
    
    # 边界检查
    valid0 = (j0 >= 0) & (j0 < W)
    valid1 = (j1 >= 0) & (j1 < W)
    
    # 提取值
    d0 = cp.zeros_like(xr_gpu, dtype=cp.float32)
    d1 = cp.zeros_like(xr_gpu, dtype=cp.float32)
    
    # 利用高级索引
    # 注意：这里会产生同步，但在 Python 层面难以进一步优化，除非写 CUDA Kernel
    d0[valid0] = dR_gpu[rows_gpu[valid0], j0[valid0]]
    d1[valid1] = dR_gpu[rows_gpu[valid1], j1[valid1]]
    
    # 插值
    smpl = (1.0 - alpha) * d0 + alpha * d1
    
    # 修正边界情况 (Python 逻辑直接翻译)
    # smpl[valid0 & (~valid1)] = d0... 这种逻辑在上面公式里其实已经被 0 覆盖了
    # 只要 d1 在无效区域是 0，alpha * d1 就是 0。
    # 唯一需要处理的是 valid0 True 但 valid1 False (即最右侧边缘)
    # 此时 alpha 通常接近 1? 不，alpha 是小数。
    # 为了保持原逻辑严格一致：
    mask_v0_nv1 = valid0 & (~valid1)
    if mask_v0_nv1.any():
        smpl[mask_v0_nv1] = d0[mask_v0_nv1]
    
    mask_nv0_v1 = (~valid0) & valid1
    if mask_nv0_v1.any():
        smpl[mask_nv0_v1] = d1[mask_nv0_v1]

    valid_any = valid0 | valid1
    return smpl, valid_any


def compute_grad_feats_gpu(img_gpu):
    """GPU 端计算梯度，避免 CPU Sobel"""
    # 转灰度: 简单的加权平均
    if img_gpu.ndim == 3:
        gray = 0.114 * img_gpu[..., 0] + 0.587 * img_gpu[..., 1] + 0.299 * img_gpu[..., 2]
    else:
        gray = img_gpu.astype(cp.float32)
    
    # Sobel
    gradx = cpx_ndimg.sobel(gray, axis=1)
    grady = cpx_ndimg.sobel(gray, axis=0)
    mag = cp.hypot(gradx, grady)
    return mag


def build_feature_map_optimized(dL_u16, dR_u16, img_u8=None):
    """
    预分配内存 + GPU 计算优化
    通道布局:
    0: cross_lr
    1: mask_invalid
    2: disp_pred (dL)
    3-5: k=3 (med_diff, std, range)
    6-8: k=7
    9-11: k=11
    12-14: k=15
    [15-16]: grad (mean, std) if img exists
    """
    H, W = dL_u16.shape
    has_img = img_u8 is not None
    n_feats = 15 + (2 if has_img else 0)
    
    # 1. 预分配大显存
    feat_full = cp.empty((H, W, n_feats), dtype=cp.float32)
    
    # 2. 归一化视差 (立即上传 GPU)
    dL_gpu = cp.asarray(dL_u16, dtype=cp.float32)
    dL_gpu *= (1.0 / 256.0)
    dR_gpu = cp.asarray(dR_u16, dtype=cp.float32)
    dR_gpu *= (1.0 / 256.0)
    
    # 特征 2: Disp Pred
    feat_full[..., 2] = dL_gpu

    # 3. Cross LR & Mask
    xs, rows = get_grid_gpu(H, W)
    xr = xs - dL_gpu
    dR_smpl, valid_lr = sample_dR_bilinear_opt(dR_gpu, xr, rows)
    
    # diff = abs(dL - dR_smpl)
    # cross_lr = -diff
    cp.subtract(dL_gpu, dR_smpl, out=feat_full[..., 0]) # temp store in ch0
    cp.abs(feat_full[..., 0], out=feat_full[..., 0])
    cp.negative(feat_full[..., 0], out=feat_full[..., 0]) # finish cross_lr
    
    # mask_invalid
    # valid_lr & (dR_smpl > 0) & isfinite
    # 为了速度，组合逻辑: invalid = (~valid) | (dR <= 0) | nan
    mask_inv = (~valid_lr)
    mask_inv |= (dR_smpl <= 0)
    mask_inv |= cp.isnan(dR_smpl)
    feat_full[..., 1] = mask_inv.astype(cp.float32)

    # 4. 窗口统计 (Loop k)
    # 起始索引 3
    idx = 3
    for k in (3, 7, 11, 15):
        # Med Diff
        med_k = cpx_ndimg.median_filter(dL_gpu, size=k, mode='reflect')
        # abs(dL - med)
        cp.subtract(dL_gpu, med_k, out=med_k) # med_k is now diff
        cp.abs(med_k, out=med_k)
        feat_full[..., idx] = med_k
        idx += 1
        
        # Std
        mean_k = cpx_ndimg.uniform_filter(dL_gpu, size=k, mode='reflect')
        dL_sq = cp.square(dL_gpu)
        mean2_k = cpx_ndimg.uniform_filter(dL_sq, size=k, mode='reflect')
        # var = mean2 - mean^2
        cp.multiply(mean_k, mean_k, out=mean_k)
        cp.subtract(mean2_k, mean_k, out=mean2_k)
        cp.maximum(mean2_k, 0.0, out=mean2_k)
        cp.sqrt(mean2_k, out=mean2_k)
        feat_full[..., idx] = mean2_k
        idx += 1
        
        # Range
        max_k = cpx_ndimg.maximum_filter(dL_gpu, size=k, mode='reflect')
        min_k = cpx_ndimg.minimum_filter(dL_gpu, size=k, mode='reflect')
        cp.subtract(max_k, min_k, out=max_k)
        feat_full[..., idx] = max_k
        idx += 1

    # 5. 梯度特征 (如果存在)
    if has_img:
        # 上传 uint8 -> GPU -> Float32
        img_gpu = cp.asarray(img_u8, dtype=cp.float32)
        mag_gpu = compute_grad_feats_gpu(img_gpu)
        
        # Mean 9
        mean9 = cpx_ndimg.uniform_filter(mag_gpu, size=9, mode='reflect')
        feat_full[..., idx] = mean9
        idx += 1
        
        # Std 9
        mag_sq = cp.square(mag_gpu)
        mean2_9 = cpx_ndimg.uniform_filter(mag_sq, size=9, mode='reflect')
        cp.multiply(mean9, mean9, out=mean9)
        cp.subtract(mean2_9, mean9, out=mean2_9)
        cp.maximum(mean2_9, 0.0, out=mean2_9)
        cp.sqrt(mean2_9, out=mean2_9)
        feat_full[..., idx] = mean2_9
        idx += 1
        
    return feat_full


def main():
    ap = argparse.ArgumentParser(description='SceneFlow RF 极致优化版推理')
    ap.add_argument('--disp_left_dir', required=True)
    ap.add_argument('--disp_right_dir', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--left_image_dir', default=None)
    ap.add_argument('--gpu_id', type=int, default=0)
    ap.add_argument('--use_fil', action='store_true')
    ap.add_argument('--fil_batch_size', type=int, default=100000)
    ap.add_argument('--tau', type=float, default=2.0)
    ap.add_argument('--max_images', type=int, default=500)
    ap.add_argument('--save_workers', type=int, default=4, help='图片保存线程数')
    args = ap.parse_args()

    cp.cuda.Device(args.gpu_id).use()

    left_list = list_png_sorted(args.disp_left_dir)
    right_list = list_png_sorted(args.disp_right_dir)
    left_list, right_list = align_two(left_list, right_list)
    if not left_list:
        raise RuntimeError('无对齐视差 PNG')
    if args.max_images > 0:
        left_list = left_list[:args.max_images]
        right_list = right_list[:args.max_images]

    out_conf_dir = os.path.join(args.out_dir, 'confidence_pred')
    os.makedirs(out_conf_dir, exist_ok=True)

    print(f"[INFO] Loading Model: {args.model}")
    model = joblib.load(args.model)
    fil = None
    if args.use_fil:
        fil = create_fil_from_cuml(model)
        if fil is not None:
            print('[INFO] Using NVIDIA FIL Acceleration')
        else:
            print('[WARN] FIL failed, fallback to cuML RF')

    ok = 0
    start_ts = time.time()
    
    # 启动写盘线程池
    writer_pool = ThreadPoolExecutor(max_workers=args.save_workers)

    print(f"[INFO] Start Inference on {len(left_list)} images...")
    
    # 预热 GPU (可选，避免第一次延迟)
    dummy = cp.zeros((128, 128), dtype=cp.float32)
    _ = cpx_ndimg.median_filter(dummy, size=3)

    for lp, rp in tqdm(list(zip(left_list, right_list)), desc='Infer', ncols=100):
        try:
            name = os.path.basename(lp)
            # 读取仍用 CPU，OpenCV 解码相对较快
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

            # --- 核心特征构建 (GPU) ---
            feat_full = build_feature_map_optimized(dL_u16, dR_u16, img_u8)
            
            # --- 准备推理数据 ---
            # 裁剪并展平
            inner = feat_full[1:H-1, 1:W-1].reshape(-1, feat_full.shape[-1])

            # --- 推理 ---
            if fil is not None and hasattr(fil, 'predict'):
                if args.fil_batch_size > 0 and inner.shape[0] > args.fil_batch_size:
                    preds_flat = fil.predict(inner) # 尝试整块推理，FIL通常能处理
                else:
                    preds_flat = fil.predict(inner)
            else:
                preds_flat = model.predict(inner, convert_dtype=False)

            # --- 后处理 (GPU) ---
            # y -> sigmoid approx -> uint8
            y_inner = preds_flat.reshape(H-2, W-2)
            
            # in-place 操作节省显存
            scale = 1.0 / float(args.tau)
            cp.multiply(y_inner, scale, out=y_inner)
            cp.exp(y_inner, out=y_inner)
            cp.clip(y_inner, 0.0, 1.0, out=y_inner)
            cp.multiply(y_inner, 255.0, out=y_inner)
            
            conf_u8_inner = y_inner.astype(cp.uint8)
            
            # 填回原尺寸
            conf_out = cp.zeros((H, W), dtype=cp.uint8)
            conf_out[1:H-1, 1:W-1] = conf_u8_inner
            
            # --- 异步保存 ---
            res_numpy = conf_out.get() # Sync GPU->CPU
            out_path = os.path.join(out_conf_dir, name)
            writer_pool.submit(cv2.imwrite, out_path, res_numpy)
            
            ok += 1
            
        except Exception as e:
            print(f"[ERR] {name}: {e}")
            continue

    writer_pool.shutdown(wait=True)
    
    total_s = time.time() - start_ts
    avg_ms = (total_s / max(ok, 1)) * 1000.0
    fps = ok / total_s if total_s > 0 else 0.0
    print(f'[DONE] 成功 {ok}/{len(left_list)} 用时 {total_s:.2f}s, 平均 {avg_ms:.2f} ms/张, {fps:.2f} FPS')


if __name__ == '__main__':
    main()

"""
python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/rf_sceneflow_fast_confidence_500.py \
  --disp_left_dir /root/autodl-tmp/给文浩用于跑mask/3.bike/disp/disp_left \
  --disp_right_dir /root/autodl-tmp/给文浩用于跑mask/3.bike/disp/disp_right \
  --left_image_dir /root/autodl-tmp/给文浩用于跑mask/3.bike/mav0/cam0/data \
  --model /root/autodl-tmp/Sceneflow/rf_tro/rf_tro.pkl \
  --out_dir /root/autodl-tmp/给文浩用于跑mask/3.bike/conf_tau5_fast \
  --gpu_id 0 \
  --use_fil \
  --fil_batch_size 400000 \
  --tau 5.0 \
  --max_images 500
  """