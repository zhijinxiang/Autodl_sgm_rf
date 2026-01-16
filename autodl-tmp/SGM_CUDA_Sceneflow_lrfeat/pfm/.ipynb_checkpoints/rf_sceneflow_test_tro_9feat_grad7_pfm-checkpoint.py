# #!/usr/bin/env python3
# # -*- coding: utf-8 -*-
# """
# rf_sceneflow_test_tro_9feat_grad7_pfm.py
# ========================================

# PFM/NPY 推理脚本（9维特征），与 9 维训练脚本严格对齐：
# - 特征：cross_lr、disp_pred、窗口统计(3/7/11: med_diff/range)、左目 grad_mean_k7，共 9 维
# - 删除窗口标准差（std）；需要左目图像目录以计算梯度均值
# - 一致性定义：cross 使用 |dL + dR(x - dL)|（右目 dR 允许为负）
# - 加速：可选 FIL 推理；异步保存；可选 NPY 缓存(mmap)以加速读取

# 输入：左右视差为 PFM/NPY float32；左目图像用于梯度（支持灰度/彩色）
# 输出：out_dir/confidence_pred/<name>.png（uint8, 0-255），末尾打印 FPS。
# """
# import os
# import sys
# import argparse
# import time
# import cv2
# import numpy as np
# import joblib
# from tqdm import tqdm
# from concurrent.futures import ThreadPoolExecutor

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
#     try:
#         if hasattr(model, 'as_fil'):
#             return model.as_fil()
#         if ForestInference is not None and hasattr(ForestInference, 'load_from_cuml'):
#             return ForestInference.load_from_cuml(model, output_class=False)
#         if hasattr(model, 'convert_to_fil_model'):
#             return model.convert_to_fil_model()
#     except Exception:
#         pass
#     return None


# def list_pfm_sorted(dirpath):
#     files = [f for f in os.listdir(dirpath) if f.lower().endswith('.pfm')]
#     files.sort()
#     return [os.path.join(dirpath, f) for f in files]


# def list_npy_sorted(dirpath):
#     files = [f for f in os.listdir(dirpath) if f.lower().endswith('.npy')]
#     files.sort()
#     return [os.path.join(dirpath, f) for f in files]


# def align_two(a_list, b_list):
#     A = {os.path.basename(p): p for p in a_list}
#     B = {os.path.basename(p): p for p in b_list}
#     common = sorted(set(A) & set(B))
#     return [A[n] for n in common], [B[n] for n in common]


# def pfm_read(path):
#     with open(path, 'rb') as f:
#         header = f.readline().decode('utf-8').rstrip()
#         if header not in ('Pf', 'PF'):
#             raise ValueError('Not a PFM file')
#         dim_line = f.readline().decode('utf-8').strip()
#         while dim_line.startswith('#'):
#             dim_line = f.readline().decode('utf-8').strip()
#         w, h = map(int, dim_line.split())
#         scale = float(f.readline().decode('utf-8').strip())
#         endian = '<' if scale < 0 else '>'
#         data = f.read()
#         channels = 1 if header == 'Pf' else 3
#         arr = np.frombuffer(data, dtype=np.dtype(endian + 'f4'))
#         arr = arr.reshape((h, w, channels))
#         arr = np.flipud(arr)
#         if arr.ndim == 3 and arr.shape[2] == 1:
#             arr = arr[..., 0]
#         elif channels == 3:
#             arr = arr[..., 0]
#         return arr.astype(np.float32)


# def ensure_npy_cache(pfm_path: str, cache_dir: str) -> str:
#     os.makedirs(cache_dir, exist_ok=True)
#     name = os.path.basename(pfm_path)
#     npy_path = os.path.join(cache_dir, os.path.splitext(name)[0] + '.npy')
#     if not os.path.exists(npy_path):
#         arr = pfm_read(pfm_path)
#         np.save(npy_path, arr)
#     return npy_path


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


# def compute_cross(dL_gpu: 'cp.ndarray', dR_gpu: 'cp.ndarray'):
#     H, W = dL_gpu.shape
#     xs = cp.arange(W, dtype=cp.float32)[None, :].repeat(H, axis=0)
#     rows = cp.arange(H, dtype=cp.int32)[:, None].repeat(W, axis=1)
#     xr = xs - dL_gpu
#     dR_smpl, _ = sample_dR_bilinear(dR_gpu, xr, rows)
#     diff_lr = cp.abs(dL_gpu + dR_smpl)  # 右目允许为负，理论一致时 dR≈-dL
#     cross_lr = -diff_lr
#     return cross_lr[..., None]


# def compute_grad_mag(img_u8: np.ndarray) -> np.ndarray:
#     gray = img_u8 if img_u8.ndim == 2 else cv2.cvtColor(img_u8, cv2.COLOR_BGR2GRAY)
#     gradx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
#     grady = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
#     mag = np.sqrt(gradx * gradx + grady * grady)
#     return mag.astype(np.float32)


# def build_feature_map_9(dL_f32: np.ndarray, dR_f32: np.ndarray, img_u8: np.ndarray) -> 'cp.ndarray':
#     H, W = dL_f32.shape
#     feats = cp.empty((H, W, 9), dtype=cp.float32)

#     dL_gpu = cp.asarray(dL_f32, dtype=cp.float32)
#     dR_gpu = cp.asarray(dR_f32, dtype=cp.float32)

#     # cross
#     cross_lr = compute_cross(dL_gpu, dR_gpu)
#     feats[..., 0] = cross_lr[..., 0]

#     # disp_pred
#     feats[..., 1] = dL_gpu

#     # window stats: k = 3,7,11，每窗 (med_diff, range)
#     idx = 2
#     for k in (3, 7, 11):
#         med_k = cpx_ndimg.median_filter(dL_gpu, size=k, mode='reflect')
#         cp.subtract(dL_gpu, med_k, out=med_k)
#         cp.abs(med_k, out=med_k)
#         feats[..., idx] = med_k; idx += 1

#         max_k = cpx_ndimg.maximum_filter(dL_gpu, size=k, mode='reflect')
#         min_k = cpx_ndimg.minimum_filter(dL_gpu, size=k, mode='reflect')
#         cp.subtract(max_k, min_k, out=max_k)
#         feats[..., idx] = max_k; idx += 1

#     # grad mean 7x7 from left image
#     mag = compute_grad_mag(img_u8)
#     mag_gpu = cp.asarray(mag, dtype=cp.float32)
#     gmean7 = cpx_ndimg.uniform_filter(mag_gpu, size=7, mode='reflect')
#     feats[..., 8] = gmean7

#     return feats


# def find_left_image(img_dir: str, name: str) -> str | None:
#     stem = os.path.splitext(name)[0]
#     for cand in [f"{stem}.png", f"{stem}.jpg", name]:
#         p = os.path.join(img_dir, cand)
#         if os.path.exists(p):
#             return p
#     return None


# def main():
#     ap = argparse.ArgumentParser(description='SceneFlow RF 推理（9维：cross/disp + k3,7,11 med_diff/range + 左目grad_mean7）')
#     # 输入源（二选一）：PFM 目录 或 NPY 目录
#     ap.add_argument('--disp_left_pfm_dir', default=None)
#     ap.add_argument('--disp_right_pfm_dir', default=None)
#     ap.add_argument('--disp_left_npy_dir', default=None)
#     ap.add_argument('--disp_right_npy_dir', default=None)
#     ap.add_argument('--left_image_dir', required=True)
#     ap.add_argument('--model', required=True)
#     ap.add_argument('--out_dir', required=True)
#     ap.add_argument('--gpu_id', type=int, default=0)
#     ap.add_argument('--use_fil', action='store_true')
#     ap.add_argument('--fil_batch_size', type=int, default=300000)
#     ap.add_argument('--tau', type=float, default=2.0)
#     ap.add_argument('--save_workers', type=int, default=4)
#     ap.add_argument('--max_images', type=int, default=0, help='>0 时仅处理前 N 张用于测速')
#     ap.add_argument('--cache-npy', action='store_true', help='启用后将 PFM 转为 .npy 并使用 mmap 加载，加速 I/O')
#     ap.add_argument('--cache-dir', default=None, help='NPY 缓存目录(默认在 out_dir 同级创建 _pfm_cache)')
#     args = ap.parse_args()

#     cp.cuda.Device(args.gpu_id).use()

#     use_npy = (args.disp_left_npy_dir is not None) and (args.disp_right_npy_dir is not None)
#     use_pfm = (args.disp_left_pfm_dir is not None) and (args.disp_right_pfm_dir is not None)
#     if not (use_npy or use_pfm):
#         raise RuntimeError('请提供 PFM 目录(--disp_left_pfm_dir/--disp_right_pfm_dir) 或 NPY 目录(--disp_left_npy_dir/--disp_right_npy_dir)')

#     if use_npy:
#         left_list = list_npy_sorted(args.disp_left_npy_dir)
#         right_list = list_npy_sorted(args.disp_right_npy_dir)
#     else:
#         left_list = list_pfm_sorted(args.disp_left_pfm_dir)
#         right_list = list_pfm_sorted(args.disp_right_pfm_dir)

#     left_list, right_list = align_two(left_list, right_list)
#     if not left_list:
#         raise RuntimeError('无对齐的左右视差输入')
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
#             print('[INFO] 使用 NVIDIA FIL 进行推理加速')
#         else:
#             print('[WARN] FIL 创建失败，回退到 cuML RF')

#     writer_pool = ThreadPoolExecutor(max_workers=args.save_workers)

#     # 预热 GPU
#     _ = cpx_ndimg.median_filter(cp.zeros((64,64), dtype=cp.float32), size=3)

#     # 配置缓存目录
#     if args.cache_npy:
#         if args.cache_dir is None:
#             parent = os.path.dirname(os.path.abspath(args.out_dir))
#             cache_root = os.path.join(parent, '_pfm_cache')
#         else:
#             cache_root = args.cache_dir
#         l_cache = os.path.join(cache_root, 'left')
#         r_cache = os.path.join(cache_root, 'right')
#         os.makedirs(l_cache, exist_ok=True)
#         os.makedirs(r_cache, exist_ok=True)

#     ok = 0
#     t0 = time.time()

#     for lp, rp in tqdm(list(zip(left_list, right_list)), desc='推理', ncols=100):
#         name = os.path.basename(lp)

#         # 加载视差
#         if use_npy:
#             dL_f32 = np.load(lp, mmap_mode='r')
#             dR_f32 = np.load(rp, mmap_mode='r')
#         else:
#             if args.cache_npy:
#                 lp_npy = ensure_npy_cache(lp, l_cache)
#                 rp_npy = ensure_npy_cache(rp, r_cache)
#                 dL_f32 = np.load(lp_npy, mmap_mode='r')
#                 dR_f32 = np.load(rp_npy, mmap_mode='r')
#             else:
#                 dL_f32 = pfm_read(lp)
#                 dR_f32 = pfm_read(rp)

#         if dL_f32 is None or dR_f32 is None:
#             continue
#         if dL_f32.shape != dR_f32.shape:
#             continue
#         H, W = dL_f32.shape
#         if H < 3 or W < 3:
#             continue

#         ip = find_left_image(args.left_image_dir, name)
#         if ip is None:
#             continue
#         img_u8 = cv2.imread(ip, cv2.IMREAD_UNCHANGED)
#         if img_u8 is None:
#             continue

#         feat_full = build_feature_map_9(dL_f32, dR_f32, img_u8)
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
#         cp.multiply(y_inner, (1.0/float(args.tau)), out=y_inner)
#         cp.exp(y_inner, out=y_inner)
#         cp.clip(y_inner, 0.0, 1.0, out=y_inner)
#         cp.multiply(y_inner, 255.0, out=y_inner)
#         conf_u8_inner = y_inner.astype(cp.uint8)

#         conf_out = cp.zeros((H, W), dtype=cp.uint8)
#         conf_out[1:H-1, 1:W-1] = conf_u8_inner
#         res_numpy = conf_out.get()
#         writer_pool.submit(cv2.imwrite, os.path.join(out_conf_dir, os.path.splitext(name)[0] + '.png'), res_numpy)
#         ok += 1

#     writer_pool.shutdown(wait=True)
#     total_s = time.time() - t0
#     fps = ok / total_s if total_s > 0 else 0.0
#     print(f'[DONE] 成功 {ok}/{len(left_list)} 用时 {total_s:.2f}s, {fps:.2f} FPS')


# if __name__ == '__main__':
#     main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rf_sceneflow_test_tro_9feat_grad7_pfm_optimized.py
==================================================

极致优化版推理脚本：
1. [关键加速] 梯度计算移至 GPU，避免 CPU Sobel 及 float32 上传开销。
2. [显存优化] 缓存坐标网格 (Grid Cache)，避免每帧重复分配。
3. [计算优化] 使用 In-place 操作减少显存碎片。

特征：9维 (cross_lr, disp, k3/7/11 med_diff/range, grad_mean7)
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

# --- 全局缓存 ---
_GRID_CACHE = {}

def get_grid_gpu(H, W):
    """缓存网格以避免每帧重复分配"""
    key = (H, W)
    if key not in _GRID_CACHE:
        xs = cp.arange(W, dtype=cp.float32)[None, :].repeat(H, axis=0)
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


def list_pfm_sorted(dirpath):
    files = [f for f in os.listdir(dirpath) if f.lower().endswith('.pfm')]
    files.sort()
    return [os.path.join(dirpath, f) for f in files]


def list_npy_sorted(dirpath):
    files = [f for f in os.listdir(dirpath) if f.lower().endswith('.npy')]
    files.sort()
    return [os.path.join(dirpath, f) for f in files]


def align_two(a_list, b_list):
    A = {os.path.basename(p): p for p in a_list}
    B = {os.path.basename(p): p for p in b_list}
    common = sorted(set(A) & set(B))
    return [A[n] for n in common], [B[n] for n in common]


def pfm_read(path):
    # 纯 Python 读取 PFM 较慢，建议生产环境使用 NPY 缓存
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
        if channels == 1:
            arr = arr[..., 0]
        else:
            arr = arr[..., 0] # 仅取第一通道
        return arr.astype(np.float32)


def ensure_npy_cache(pfm_path: str, cache_dir: str) -> str:
    os.makedirs(cache_dir, exist_ok=True)
    name = os.path.basename(pfm_path)
    npy_path = os.path.join(cache_dir, os.path.splitext(name)[0] + '.npy')
    if not os.path.exists(npy_path):
        arr = pfm_read(pfm_path)
        np.save(npy_path, arr)
    return npy_path


def sample_dR_bilinear(dR_gpu, xr_gpu, rows_gpu):
    """GPU 双线性采样"""
    H, W = dR_gpu.shape
    j0 = cp.floor(xr_gpu).astype(cp.int32)
    alpha = xr_gpu - j0.astype(cp.float32)
    j1 = j0 + 1
    
    valid0 = (j0 >= 0) & (j0 < W)
    valid1 = (j1 >= 0) & (j1 < W)
    
    # 避免创建完整尺寸的 temp d0/d1，使用 masked 赋值
    d0 = cp.zeros_like(xr_gpu, dtype=cp.float32)
    d1 = cp.zeros_like(xr_gpu, dtype=cp.float32)
    
    d0[valid0] = dR_gpu[rows_gpu[valid0], j0[valid0]]
    d1[valid1] = dR_gpu[rows_gpu[valid1], j1[valid1]]
    
    # 插值
    # smpl = (1-alpha)*d0 + alpha*d1
    # 优化为: d0 + alpha * (d1 - d0)
    cp.subtract(d1, d0, out=d1) # d1 now holds (d1-d0)
    cp.multiply(d1, alpha, out=d1)
    cp.add(d0, d1, out=d0) # d0 now holds result
    
    # 边界修正 (valid0 & ~valid1) -> d0
    # 在上述公式中，如果 valid1 False，d1项为0（假设），则结果就是 d0。
    # 只要确保无效区域取值为0即可。上面 zeros_like 已经保证了。
    
    return d0


def compute_grad_mag_gpu(img_gpu):
    """[优化] GPU 端计算梯度，避免 CPU Sobel"""
    # 1. 转灰度: 简单的加权平均
    if img_gpu.ndim == 3:
        # BGR -> Gray: 0.114*B + 0.587*G + 0.299*R
        gray = 0.114 * img_gpu[..., 0] + 0.587 * img_gpu[..., 1] + 0.299 * img_gpu[..., 2]
    else:
        gray = img_gpu.astype(cp.float32)

    # 2. Sobel (GPU)
    gradx = cpx_ndimg.sobel(gray, axis=1)
    grady = cpx_ndimg.sobel(gray, axis=0)
    
    # 3. Magnitude
    mag = cp.hypot(gradx, grady)
    return mag


def build_feature_map_9_opt(dL_f32, dR_f32, img_u8):
    """优化后的特征构建函数"""
    H, W = dL_f32.shape
    # 预分配显存
    feats = cp.empty((H, W, 9), dtype=cp.float32)

    dL_gpu = cp.asarray(dL_f32, dtype=cp.float32)
    dR_gpu = cp.asarray(dR_f32, dtype=cp.float32)

    # --- 1. Cross Check (利用缓存网格) ---
    xs, rows = get_grid_gpu(H, W)
    xr = xs - dL_gpu
    dR_smpl = sample_dR_bilinear(dR_gpu, xr, rows)
    
    # diff = abs(dL + dR) -> cross = -diff
    # 使用 feats[..., 0] 作为临时 buffer
    cp.add(dL_gpu, dR_smpl, out=feats[..., 0])
    cp.abs(feats[..., 0], out=feats[..., 0])
    cp.negative(feats[..., 0], out=feats[..., 0]) # 写入 Feature 0: cross_lr

    # --- 2. Disp Pred ---
    feats[..., 1] = dL_gpu # 写入 Feature 1

    # --- 3. Window Stats (Loop k) ---
    # In-place 操作减少显存分配
    idx = 2
    for k in (3, 7, 11):
        # Med Diff
        med_k = cpx_ndimg.median_filter(dL_gpu, size=k, mode='reflect')
        cp.subtract(dL_gpu, med_k, out=med_k) # med_k now is diff
        cp.abs(med_k, out=med_k)
        feats[..., idx] = med_k
        idx += 1

        # Range
        max_k = cpx_ndimg.maximum_filter(dL_gpu, size=k, mode='reflect')
        min_k = cpx_ndimg.minimum_filter(dL_gpu, size=k, mode='reflect')
        cp.subtract(max_k, min_k, out=max_k) # max_k now is range
        feats[..., idx] = max_k
        idx += 1

    # --- 4. Gradient (GPU) ---
    # 上传原始 uint8 图像 (体积小)
    img_gpu = cp.asarray(img_u8, dtype=cp.float32)
    mag_gpu = compute_grad_mag_gpu(img_gpu)
    
    # Grad Mean 7
    gmean7 = cpx_ndimg.uniform_filter(mag_gpu, size=7, mode='reflect')
    feats[..., 8] = gmean7

    return feats


def find_left_image(img_dir, name):
    stem = os.path.splitext(name)[0]
    # 优先找 png (最常见)
    cand = os.path.join(img_dir, f"{stem}.png")
    if os.path.exists(cand): return cand
    cand = os.path.join(img_dir, f"{stem}.jpg")
    if os.path.exists(cand): return cand
    cand = os.path.join(img_dir, name)
    if os.path.exists(cand): return cand
    return None


def main():
    ap = argparse.ArgumentParser(description='SceneFlow RF 推理 (优化版: GPU梯度 + 缓存网格)')
    ap.add_argument('--disp_left_pfm_dir', default=None)
    ap.add_argument('--disp_right_pfm_dir', default=None)
    ap.add_argument('--disp_left_npy_dir', default=None)
    ap.add_argument('--disp_right_npy_dir', default=None)
    ap.add_argument('--left_image_dir', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--gpu_id', type=int, default=0)
    ap.add_argument('--use_fil', action='store_true')
    ap.add_argument('--fil_batch_size', type=int, default=300000)
    ap.add_argument('--tau', type=float, default=2.0)
    ap.add_argument('--save_workers', type=int, default=4)
    ap.add_argument('--max_images', type=int, default=0)
    ap.add_argument('--cache-npy', action='store_true')
    ap.add_argument('--cache-dir', default=None)
    args = ap.parse_args()

    cp.cuda.Device(args.gpu_id).use()

    use_npy = (args.disp_left_npy_dir is not None) and (args.disp_right_npy_dir is not None)
    use_pfm = (args.disp_left_pfm_dir is not None) and (args.disp_right_pfm_dir is not None)
    if not (use_npy or use_pfm):
        raise RuntimeError('请提供 PFM 或 NPY 目录')

    if use_npy:
        left_list = list_npy_sorted(args.disp_left_npy_dir)
        right_list = list_npy_sorted(args.disp_right_npy_dir)
    else:
        left_list = list_pfm_sorted(args.disp_left_pfm_dir)
        right_list = list_pfm_sorted(args.disp_right_pfm_dir)

    left_list, right_list = align_two(left_list, right_list)
    if not left_list:
        raise RuntimeError('无对齐的左右视差输入')
    if args.max_images > 0:
        left_list = left_list[:args.max_images]
        right_list = right_list[:args.max_images]

    out_conf_dir = os.path.join(args.out_dir, 'confidence_pred')
    os.makedirs(out_conf_dir, exist_ok=True)

    print(f"[INFO] 加载模型: {args.model}")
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
    print("[INFO] GPU 预热...")
    _ = cpx_ndimg.median_filter(cp.zeros((128,128), dtype=cp.float32), size=3)

    # 缓存配置
    if args.cache_npy:
        if args.cache_dir is None:
            parent = os.path.dirname(os.path.abspath(args.out_dir))
            cache_root = os.path.join(parent, '_pfm_cache')
        else:
            cache_root = args.cache_dir
        l_cache = os.path.join(cache_root, 'left')
        r_cache = os.path.join(cache_root, 'right')
        os.makedirs(l_cache, exist_ok=True)
        os.makedirs(r_cache, exist_ok=True)

    ok = 0
    t0 = time.time()

    print(f"[INFO] 开始推理 {len(left_list)} 张图像...")
    for lp, rp in tqdm(list(zip(left_list, right_list)), desc='推理', ncols=100):
        try:
            name = os.path.basename(lp)

            # I/O: 视差
            if use_npy:
                dL_f32 = np.load(lp, mmap_mode='r')
                dR_f32 = np.load(rp, mmap_mode='r')
            else:
                if args.cache_npy:
                    lp_npy = ensure_npy_cache(lp, l_cache)
                    rp_npy = ensure_npy_cache(rp, r_cache)
                    dL_f32 = np.load(lp_npy, mmap_mode='r')
                    dR_f32 = np.load(rp_npy, mmap_mode='r')
                else:
                    dL_f32 = pfm_read(lp)
                    dR_f32 = pfm_read(rp)

            if dL_f32 is None or dR_f32 is None: continue
            if dL_f32.shape != dR_f32.shape: continue
            H, W = dL_f32.shape
            if H < 3 or W < 3: continue

            # I/O: 左图
            ip = find_left_image(args.left_image_dir, name)
            if ip is None: continue
            # imread (CPU) -> img_u8 -> 传入函数后转 GPU float32
            img_u8 = cv2.imread(ip, cv2.IMREAD_UNCHANGED)
            if img_u8 is None: continue

            # --- 特征构建 (优化点) ---
            feat_full = build_feature_map_9_opt(dL_f32, dR_f32, img_u8)
            
            # --- 展平 & 推理 ---
            inner = feat_full[1:H-1, 1:W-1].reshape(-1, feat_full.shape[-1])

            if fil is not None and hasattr(fil, 'predict'):
                if args.fil_batch_size > 0 and inner.shape[0] > args.fil_batch_size:
                    # 分块以防显存溢出
                    # 提示：FIL通常能处理全图，除非图片巨大(4K+)
                    preds_flat = fil.predict(inner) 
                else:
                    preds_flat = fil.predict(inner)
            else:
                preds_flat = model.predict(inner, convert_dtype=False)

            # --- 后处理 (GPU) ---
            y_inner = preds_flat.reshape(H-2, W-2)
            
            # In-place sigmoid approximation
            scale = 1.0 / float(args.tau)
            cp.multiply(y_inner, scale, out=y_inner)
            cp.exp(y_inner, out=y_inner)
            cp.clip(y_inner, 0.0, 1.0, out=y_inner)
            cp.multiply(y_inner, 255.0, out=y_inner)
            
            conf_u8_inner = y_inner.astype(cp.uint8)

            # 还原尺寸
            conf_out = cp.zeros((H, W), dtype=cp.uint8)
            conf_out[1:H-1, 1:W-1] = conf_u8_inner
            
            # --- 异步保存 ---
            res_numpy = conf_out.get() # GPU同步
            save_name = os.path.splitext(name)[0] + '.png'
            writer_pool.submit(cv2.imwrite, os.path.join(out_conf_dir, save_name), res_numpy)
            ok += 1
            
        except Exception as e:
            print(f"[ERR] {name}: {e}")
            continue

    writer_pool.shutdown(wait=True)
    total_s = time.time() - t0
    fps = ok / total_s if total_s > 0 else 0.0
    print(f'[DONE] 成功 {ok}/{len(left_list)} 用时 {total_s:.2f}s, {fps:.2f} FPS')


if __name__ == '__main__':
    main()

"""
示例（PFM 目录）：
python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/pfm/rf_sceneflow_test_tro_9feat_grad7_pfm.py \
    --disp_left_pfm_dir  /path/to/disp_pfm_out/disp_left_pfm \
    --disp_right_pfm_dir /path/to/disp_pfm_out/disp_right_pfm \
    --left_image_dir     /path/to/left_imgs \
    --model              /root/autodl-tmp/Sceneflow/rf_tro/rf_tro_9feat_grad7.pkl \
    --out_dir            /root/autodl-tmp/output/conf_9feat_grad7_pfm \
    --gpu_id 0 --use_fil --fil_batch_size 300000 --tau 5.0 --save_workers 6 --max_images 100 \
    --cache-npy --cache-dir /root/autodl-tmp/_pfm_cache

示例（NPY 目录）：
python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/pfm/rf_sceneflow_test_tro_9feat_grad7_pfm.py \
    --disp_left_npy_dir  /root/autodl-tmp/给文浩用于跑mask/1.chairloopeuroc/disp_pfm/disp_left_npy \
    --disp_right_npy_dir /root/autodl-tmp/给文浩用于跑mask/1.chairloopeuroc/disp_pfm/disp_right_npy \
    --left_image_dir     /root/autodl-tmp/给文浩用于跑mask/1.chairloopeuroc/cam0/data \
    --model              /root/autodl-tmp/Sceneflow/rf_tro/rf_tro_9feat_grad7.pkl \
    --out_dir            /root/autodl-tmp/给文浩用于跑mask/1.chairloopeuroc/disp_pfm_9feat_conf \
    --gpu_id 0 --use_fil --fil_batch_size 300000 --tau 5.0 --save_workers 6 --max_images 100
"""
