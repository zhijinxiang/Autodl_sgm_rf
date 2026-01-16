# #!/usr/bin/env python3
# # -*- coding: utf-8 -*-
# """
# rf_sceneflow_test_disp_left_only.py
# ===================================

# 推理脚本（与 rf_sceneflow_train_disp_left_only.py 对齐）：
# - 特征仅包含：disp_pred、窗口统计(k=3/7/11/15: med_diff/std/range)、可选左图梯度(9x9 mean/std)。
# - 不包含 cross_lr 与 mask_invalid。
# - 输出：out_dir/confidence_pred/<name>.png (uint8, 0-255)。
# - 支持 FIL 推理与批量分块，加速树模型预测。
# - 固定只跑前 500 张用于测速。
# """
# import os
# import sys
# import argparse
# import time
# import cv2
# import numpy as np
# import joblib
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


# MAX_IMAGES = 500  # 仅处理前 500 张


# def create_fil_from_cuml(model):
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


# def build_feature_map(dL_u16: np.ndarray, img_u8: np.ndarray | None) -> 'cp.ndarray':
#     dL = dL_u16.astype(np.float32) / 256.0
#     dL_gpu = cp.asarray(dL, dtype=cp.float32)
#     win_feats = compute_window_feats(dL_gpu)
#     disp_pred = dL_gpu[..., None]
#     feats = [disp_pred, win_feats]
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
#     ap = argparse.ArgumentParser(description='SceneFlow RF 推理（仅视差域+左目特征，无 cross_lr/mask）')
#     ap.add_argument('--disp_left_dir', required=True)
#     ap.add_argument('--model', required=True)
#     ap.add_argument('--out_dir', required=True)
#     ap.add_argument('--left_image_dir', default=None)
#     ap.add_argument('--gpu_id', type=int, default=0)
#     ap.add_argument('--use_fil', action='store_true')
#     ap.add_argument('--fil_batch_size', type=int, default=100000)
#     ap.add_argument('--tau', type=float, default=2.0)
#     args = ap.parse_args()

#     cp.cuda.Device(args.gpu_id).use()

#     left_list = list_png_sorted(args.disp_left_dir)
#     if not left_list:
#         raise RuntimeError('左视差目录无 PNG')
#     left_list = left_list[:MAX_IMAGES]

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
#     for lp in tqdm(left_list, desc='推理', ncols=100):
#         name = os.path.basename(lp)
#         dL_u16 = cv2.imread(lp, cv2.IMREAD_UNCHANGED)
#         if dL_u16 is None:
#             continue
#         H, W = dL_u16.shape
#         if H < 3 or W < 3:
#             continue

#         img_u8 = None
#         if args.left_image_dir:
#             ip = os.path.join(args.left_image_dir, name)
#             if os.path.exists(ip):
#                 img_u8 = cv2.imread(ip, cv2.IMREAD_UNCHANGED)

#         feat_full = build_feature_map(dL_u16, img_u8)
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
rf_sceneflow_test_disp_left_only_optimized.py
=============================================
优化点：
1. Async I/O: 使用线程池异步保存 PNG，避免阻塞 GPU 推理循环。
2. GPU Gradient: 将梯度计算 (Sobel) 从 CPU 移至 GPU (CuPy)，减少 host-device 同步。
3. Memory: 预分配特征显存，减少 concatenate 开销。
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


def compute_grad_feats_gpu(img_gpu: 'cp.ndarray') -> 'cp.ndarray':
    """完全在 GPU 上计算梯度幅值"""
    # 1. 转灰度 (如果需要)
    if img_gpu.ndim == 3:
        # BGR -> Gray: 0.114*B + 0.587*G + 0.299*R
        # 简单加权或取平均，这里为了速度使用简单的加权近似 opencv
        # CuPy 不支持 cvtColor，手动计算：
        # gray = 0.299*R + 0.587*G + 0.114*B (OpenCV 顺序 BGR)
        gray = 0.114 * img_gpu[..., 0] + 0.587 * img_gpu[..., 1] + 0.299 * img_gpu[..., 2]
    else:
        gray = img_gpu.astype(cp.float32)

    # 2. Sobel 算子 (GPU)
    # cupyx.scipy.ndimage.sobel 相当于 cv2.Sobel
    gradx = cpx_ndimg.sobel(gray, axis=1)
    grady = cpx_ndimg.sobel(gray, axis=0)
    
    # 3. 幅值
    mag = cp.hypot(gradx, grady)
    return mag


def build_feature_map_optimized(dL_u16: np.ndarray, img_u8: np.ndarray | None) -> 'cp.ndarray':
    H, W = dL_u16.shape
    
    # 预计算特征总维度
    # Disp(1) + 4窗口 * 3特征(med_diff, std, range) = 13
    # 如果有 Image: +2 (mean9, std9) = 15
    n_feats = 13
    if img_u8 is not None:
        n_feats += 2
        
    # 预分配大显存，避免反复 stack/concat
    feat_full = cp.empty((H, W, n_feats), dtype=cp.float32)
    
    # --- 1. 视差预处理 ---
    dL_gpu = cp.asarray(dL_u16, dtype=cp.float32)
    dL_gpu *= (1.0 / 256.0)
    
    # 特征 0: 视差本身
    feat_full[..., 0] = dL_gpu

    # --- 2. 窗口统计特征 (k=3,7,11,15) ---
    # 索引追踪
    idx = 1
    # 循环利用中间变量，减少显存压力
    # 提示: median_filter 是最慢的一步，cupyx 实现不如 hand-written kernel 快，但 python 层面只能这样
    for k in (3, 7, 11, 15):
        # Median Diff
        med_k = cpx_ndimg.median_filter(dL_gpu, size=k, mode='reflect')
        # feat_full[..., idx] = cp.abs(dL_gpu - med_k) # 这样写会产生临时数组
        cp.subtract(dL_gpu, med_k, out=med_k)
        cp.abs(med_k, out=med_k)
        feat_full[..., idx] = med_k
        idx += 1
        
        # Std
        mean_k = cpx_ndimg.uniform_filter(dL_gpu, size=k, mode='reflect')
        # mean2 calculation: efficient squaring
        dL_sq = cp.square(dL_gpu)
        mean2_k = cpx_ndimg.uniform_filter(dL_sq, size=k, mode='reflect')
        
        # var = mean2 - mean^2
        cp.multiply(mean_k, mean_k, out=mean_k) # mean_k becomes mean^2
        cp.subtract(mean2_k, mean_k, out=mean2_k) # mean2_k becomes var
        cp.maximum(mean2_k, 0.0, out=mean2_k)
        cp.sqrt(mean2_k, out=mean2_k) # mean2_k becomes std
        feat_full[..., idx] = mean2_k
        idx += 1
        
        # Range
        max_k = cpx_ndimg.maximum_filter(dL_gpu, size=k, mode='reflect')
        min_k = cpx_ndimg.minimum_filter(dL_gpu, size=k, mode='reflect')
        cp.subtract(max_k, min_k, out=max_k)
        feat_full[..., idx] = max_k # range
        idx += 1

    # --- 3. 图像梯度特征 (GPU计算) ---
    if img_u8 is not None:
        # 立即上传原始 uint8 数据，减少 CPU->GPU 带宽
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
    ap = argparse.ArgumentParser(description='SceneFlow RF 推理 (优化版)')
    ap.add_argument('--disp_left_dir', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--left_image_dir', default=None)
    ap.add_argument('--gpu_id', type=int, default=0)
    ap.add_argument('--use_fil', action='store_true')
    ap.add_argument('--fil_batch_size', type=int, default=100000)
    ap.add_argument('--tau', type=float, default=2.0)
    # 新增线程数参数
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

    ok = 0
    # 启动线程池用于保存图片
    writer_pool = ThreadPoolExecutor(max_workers=args.save_workers)
    
    # 预热 GPU (可选)
    dummy = cp.zeros((100, 100), dtype=cp.float32)
    _ = cpx_ndimg.median_filter(dummy, size=3)

    print("[INFO] 开始推理循环...")
    start_ts = time.time()
    
    for lp in tqdm(left_list, desc='推理', ncols=100):
        try:
            name = os.path.basename(lp)
            # 这里 imread 还是在主线程，因为 cv2.imread 耗时相对较短，且需要立即使用
            dL_u16 = cv2.imread(lp, cv2.IMREAD_UNCHANGED)
            if dL_u16 is None:
                continue
            H, W = dL_u16.shape
            if H < 3 or W < 3:
                continue

            img_u8 = None
            if args.left_image_dir:
                ip = os.path.join(args.left_image_dir, name)
                if os.path.exists(ip):
                    img_u8 = cv2.imread(ip, cv2.IMREAD_UNCHANGED)

            # --- 特征提取 (GPU) ---
            feat_full = build_feature_map_optimized(dL_u16, img_u8)
            
            # --- 展平准备推理 ---
            # 裁剪掉边缘 1 像素 (H-2, W-2)
            # 注意: 这里 copy() 可能触发同步，但在 FIL 之前是必要的
            inner = feat_full[1:H-1, 1:W-1].reshape(-1, feat_full.shape[-1])

            # --- 推理 ---
            if fil is not None and hasattr(fil, 'predict'):
                # FIL 处理大数组通常很快，不需要太小的 batch
                if args.fil_batch_size > 0 and inner.shape[0] > args.fil_batch_size:
                    # 只有当显存极度紧张时才分块
                    preds_flat = fil.predict(inner) # FIL 内部通常优化得很好，尝试一次性
                    # 如果显存爆了，再用上面的循环分块逻辑
                else:
                    preds_flat = fil.predict(inner)
            else:
                preds_flat = model.predict(inner, convert_dtype=False)

            # --- 后处理 (GPU) ---
            # 直接在 GPU 上操作，避免过早回到 CPU
            # preds_flat 是 (N,) float32
            # 恢复形状 (H-2, W-2)
            y_inner = preds_flat.reshape(H-2, W-2)
            
            # Sigmoid / Softmax 近似
            # conf = exp(y/tau) -> clip -> u8
            scale = 1.0 / float(args.tau)
            cp.multiply(y_inner, scale, out=y_inner)
            cp.exp(y_inner, out=y_inner)
            cp.clip(y_inner, 0.0, 1.0, out=y_inner)
            cp.multiply(y_inner, 255.0, out=y_inner)
            conf_u8_inner = y_inner.astype(cp.uint8)

            # 填充回原尺寸 (H, W)
            conf_out = cp.zeros((H, W), dtype=cp.uint8)
            conf_out[1:H-1, 1:W-1] = conf_u8_inner
            
            # --- 异步保存 ---
            # .get() 会同步当前流，直到 GPU 计算完成
            # 但写入磁盘交给线程池
            res_numpy = conf_out.get()
            out_path = os.path.join(out_conf_dir, name)
            writer_pool.submit(cv2.imwrite, out_path, res_numpy)
            
            ok += 1
            
        except Exception as e:
            print(f"[ERR] 处理 {name} 失败: {e}")
            continue

    # 等待所有写操作完成
    writer_pool.shutdown(wait=True)
    
    total_s = time.time() - start_ts
    avg_ms = (total_s / max(ok, 1)) * 1000.0
    fps = ok / total_s if total_s > 0 else 0.0
    print(f'[DONE] 成功 {ok}/{len(left_list)} 用时 {total_s:.2f}s, 平均 {avg_ms:.2f} ms/张, {fps:.2f} FPS')


if __name__ == '__main__':
    main()
"""
python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/rf_sceneflow_test_disp_left_only.py \
  --disp_left_dir /root/autodl-tmp/给文浩用于跑mask/3.bike/disp/disp_left \
  --left_image_dir /root/autodl-tmp/给文浩用于跑mask/3.bike/mav0/cam0/data \
  --model /root/autodl-tmp/Sceneflow/rf_tro/rf_tro_disp_left_only.pkl \
  --out_dir /root/autodl-tmp/给文浩用于跑mask/3.bike/conf_disp_left_only \
  --gpu_id 0 \
  --use_fil \
  --fil_batch_size 400000 \
    --tau 5.0
"""
