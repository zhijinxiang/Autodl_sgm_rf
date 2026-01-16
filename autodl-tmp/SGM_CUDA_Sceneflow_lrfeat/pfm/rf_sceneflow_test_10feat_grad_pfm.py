#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rf_sceneflow_test_10feat_grad_pfm.py
====================================

用途：基于 10 维特征（8feat + 左目梯度均值/标准差）进行置信度推理，支持 PFM/NPY 输入，尽可能快：
- cross_lr = -|dL + dR(x - dL)|
- mask_invalid
- k=3/7/11 的 |dL-median_k|, range_k
- grad_mean_k9, grad_std_k9（左目梯度幅值 9x9 均值/标准差）

加速要点：
- 可选 NVIDIA FIL (`--use_fil`)；支持批量预测 `--fil_batch_size`。
- 可选 PFM->NPY 缓存 (`--cache-npy`) 以 mmap 加载。
- GPU 上进行窗口统计与梯度统计；保存异步线程池。
"""

import os
import sys
import argparse
import time
import numpy as np
import joblib
import cv2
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
        return arr.astype(np.float32)


def ensure_npy_cache(pfm_path: str, cache_dir: str) -> str:
    os.makedirs(cache_dir, exist_ok=True)
    name = os.path.basename(pfm_path)
    npy_path = os.path.join(cache_dir, os.path.splitext(name)[0] + '.npy')
    if not os.path.exists(npy_path):
        arr = pfm_read(pfm_path)
        np.save(npy_path, arr)
    return npy_path


_grid_cache = {}

def get_grid(H: int, W: int):
    key = (H, W)
    if key in _grid_cache:
        return _grid_cache[key]
    xs = cp.arange(W, dtype=cp.float32)[None, :].repeat(H, axis=0)
    rows = cp.arange(H, dtype=cp.int32)[:, None].repeat(W, axis=1)
    _grid_cache[key] = (xs, rows)
    return xs, rows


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


def compute_grad_mag(img_path: str) -> np.ndarray:
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f'读取图像失败: {img_path}')
    gradx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    grady = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gradx * gradx + grady * grady)
    return mag.astype(np.float32)


def build_feature_map_10(dL_f32: np.ndarray, dR_f32: np.ndarray, grad_mag: np.ndarray) -> 'cp.ndarray':
    H, W = dL_f32.shape
    feats = cp.empty((H, W, 10), dtype=cp.float32)

    dL_gpu = cp.asarray(dL_f32, dtype=cp.float32)
    dR_gpu = cp.asarray(dR_f32, dtype=cp.float32)

    xs, rows = get_grid(H, W)
    xr = xs - dL_gpu
    dR_smpl, valid_lr = sample_dR_bilinear(dR_gpu, xr, rows)
    cross = -cp.abs(dL_gpu + dR_smpl)
    mask_invalid = (
        (~valid_lr)
        | (~cp.isfinite(dR_smpl))
        | (~cp.isfinite(dL_gpu))
        | (dL_gpu <= 0)
    )
    feats[..., 0] = cross
    feats[..., 1] = mask_invalid.astype(cp.float32)

    idx = 2
    for k in (3, 7, 11):
        med_k = cpx_ndimg.median_filter(dL_gpu, size=k, mode='reflect')
        mdiff = cp.abs(dL_gpu - med_k)
        max_k = cpx_ndimg.maximum_filter(dL_gpu, size=k, mode='reflect')
        min_k = cpx_ndimg.minimum_filter(dL_gpu, size=k, mode='reflect')
        rng = cp.maximum(max_k - min_k, 0.0)
        feats[..., idx] = mdiff; idx += 1
        feats[..., idx] = rng;   idx += 1

    grad_gpu = cp.asarray(grad_mag, dtype=cp.float32)
    mean9 = cpx_ndimg.uniform_filter(grad_gpu, size=9, mode='reflect')
    mean2_9 = cpx_ndimg.uniform_filter(grad_gpu * grad_gpu, size=9, mode='reflect')
    var9 = cp.maximum(mean2_9 - mean9 * mean9, 0.0)
    std9 = cp.sqrt(var9 + 1e-6)
    feats[..., 8] = mean9
    feats[..., 9] = std9
    return feats


def np_save_png(path, arr_u8):
    try:
        cv2.imwrite(path, arr_u8)
    except Exception as e:
        print('[ERR] 保存失败:', path, e)


def find_image(left_img_dir: str, name: str) -> str | None:
    stem, ext = os.path.splitext(name)
    for cand in (
        os.path.join(left_img_dir, stem + '.png'),
        os.path.join(left_img_dir, stem + '.jpg'),
        os.path.join(left_img_dir, stem + '.jpeg'),
        os.path.join(left_img_dir, stem + '.bmp'),
        os.path.join(left_img_dir, name),
    ):
        if os.path.exists(cand):
            return cand
    return None


def main():
    ap = argparse.ArgumentParser(description='RF 推理（10维：8feat + 左目梯度均值/标准差，支持直接 NPY 输入）')
    ap.add_argument('--disp_left_pfm_dir', default=None)
    ap.add_argument('--disp_right_pfm_dir', default=None)
    ap.add_argument('--disp_left_npy_dir', default=None)
    ap.add_argument('--disp_right_npy_dir', default=None)
    ap.add_argument('--left_image_dir', required=True, help='左目原始图像目录（用于梯度特征）')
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
        raise RuntimeError('请提供 PFM 目录或 NPY 目录（左右需成对）')

    if use_npy:
        left_list = list_npy_sorted(args.disp_left_npy_dir)
        right_list = list_npy_sorted(args.disp_right_npy_dir)
    else:
        # 首选按 PFM 读取
        left_list = list_pfm_sorted(args.disp_left_pfm_dir)
        right_list = list_pfm_sorted(args.disp_right_pfm_dir)
        # 若目录中实际是 NPY，则自动切换为 NPY 模式（兼容误用 pfm_dir 传入 NPY 目录的情况）
        if (not left_list or not right_list):
            left_npy_try = list_npy_sorted(args.disp_left_pfm_dir)
            right_npy_try = list_npy_sorted(args.disp_right_pfm_dir)
            if left_npy_try and right_npy_try:
                print('[INFO] 检测到目录内为 .npy 文件，自动切换为 NPY 模式')
                left_list, right_list = left_npy_try, right_npy_try
                use_npy = True

    left_list, right_list = align_two(left_list, right_list)
    if not left_list:
        raise RuntimeError('无对齐的左右视差输入')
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

    _ = cpx_ndimg.median_filter(cp.zeros((64, 64), dtype=cp.float32), size=3)

    if args.cache_npy and use_pfm:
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

    for lp, rp in tqdm(list(zip(left_list, right_list)), desc='推理', ncols=100):
        name = os.path.basename(lp)
        img_path = find_image(args.left_image_dir, name)
        if img_path is None:
            print('[WARN] 未找到对应左目图像，跳过:', name)
            continue

        if use_npy:
            dL_f32 = np.load(lp, mmap_mode='r')
            dR_f32 = np.load(rp, mmap_mode='r')
        else:
            if args.cache_npy:
                l_cache = os.path.join(cache_root, 'left')
                r_cache = os.path.join(cache_root, 'right')
                lp_npy = ensure_npy_cache(lp, l_cache)
                rp_npy = ensure_npy_cache(rp, r_cache)
                dL_f32 = np.load(lp_npy, mmap_mode='r')
                dR_f32 = np.load(rp_npy, mmap_mode='r')
            else:
                dL_f32 = pfm_read(lp)
                dR_f32 = pfm_read(rp)

        if dL_f32 is None or dR_f32 is None:
            continue
        if dL_f32.shape != dR_f32.shape:
            continue
        H, W = dL_f32.shape
        if H < 3 or W < 3:
            continue

        grad_mag = compute_grad_mag(img_path)
        if grad_mag.shape != (H, W):
            continue

        feat_full = build_feature_map_10(dL_f32, dR_f32, grad_mag)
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
        out_path = os.path.join(out_conf_dir, os.path.splitext(name)[0] + '.png')
        writer_pool.submit(np_save_png, out_path, res_numpy)
        ok += 1

    writer_pool.shutdown(wait=True)
    total_s = time.time() - t0
    fps = ok / total_s if total_s > 0 else 0.0
    print(f'[DONE] 成功 {ok}/{len(left_list)} 用时 {total_s:.2f}s, {fps:.2f} FPS')


if __name__ == '__main__':
    main()

"""
python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/pfm/rf_sceneflow_test_10feat_grad_pfm.py \
  --disp_left_npy_dir  /root/autodl-tmp/给文浩用于跑mask/1.chairloopeuroc/disp_pfm/disp_left_npy \
  --disp_right_npy_dir /root/autodl-tmp/给文浩用于跑mask/1.chairloopeuroc/disp_pfm/disp_right_npy \
  --left_image_dir     /root/autodl-tmp/给文浩用于跑mask/1.chairloopeuroc/cam0/data \
  --model              /root/autodl-tmp/Sceneflow/rf_tro/rf_tro_10feat_mask.pkl \
  --out_dir            /root/autodl-tmp/给文浩用于跑mask/1.chairloopeuroc/disp_pfm_10feat_conf \
  --gpu_id 0 --use_fil --fil_batch_size 300000 --tau 5.0 --save_workers 6 --max_images 100

python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/pfm/rf_sceneflow_test_10feat_grad_pfm.py \
  --disp_left_npy_dir  /root/autodl-tmp/1731829163106537216/pfm/disp_left_npy \
  --disp_right_npy_dir /root/autodl-tmp/1731829163106537216/pfm/disp_right_npy \
  --left_image_dir     /root/autodl-tmp/1731829163106537216/left \
  --model              /root/autodl-tmp/Sceneflow/rf_tro/rf_tro_10feat_mask.pkl \
  --out_dir            /root/autodl-tmp/1731829163106537216/disp_pfm_10feat_conf \
  --gpu_id 0 --use_fil --fil_batch_size 300000 --tau 5.0 --save_workers 6 --max_images 1

python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/pfm/rf_sceneflow_test_10feat_grad_pfm.py \
  --disp_left_npy_dir  /root/autodl-tmp/EUROC用于跑最新的随机森林用于做视频/MH_01_easy/pfm/disp_left_npy \
  --disp_right_npy_dir /root/autodl-tmp/EUROC用于跑最新的随机森林用于做视频/MH_01_easy/pfm/disp_right_npy \
  --left_image_dir     /root/autodl-tmp/EUROC用于跑最新的随机森林用于做视频/MH_01_easy/mav0/cam0/data \
  --model              /root/autodl-tmp/Sceneflow/rf_tro/rf_tro_10feat_mask.pkl \
  --out_dir            /root/autodl-tmp/EUROC用于跑最新的随机森林用于做视频/MH_01_easy/disp_pfm_10feat_conf \
  --gpu_id 0 --use_fil --fil_batch_size 300000 --tau 5.0 --save_workers 6 --max_images 0

python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/pfm/rf_sceneflow_test_10feat_grad_pfm.py \
  --disp_left_npy_dir  /root/autodl-tmp/EUROC用于跑最新的随机森林用于做视频/MH_01_easy/disp_pfm/disp_left_npy \
  --disp_right_npy_dir /root/autodl-tmp/EUROC用于跑最新的随机森林用于做视频/MH_01_easy/disp_pfm/disp_right_npy \
  --left_image_dir     /root/autodl-tmp/EUROC用于跑最新的随机森林用于做视频/MH_01_easy/mav0/rectified/cam0/data \
  --model              /root/autodl-tmp/Sceneflow/rf_tro/rf_tro_10feat_mask.pkl \
  --out_dir            /root/autodl-tmp/EUROC用于跑最新的随机森林用于做视频/MH_01_easy/disp_pfm_10feat_conf \
  --gpu_id 0 --use_fil --fil_batch_size 300000 --tau 5.0 --save_workers 6 --max_images 0

python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/pfm/rf_sceneflow_test_10feat_grad_pfm.py \
  --disp_left_npy_dir  /root/autodl-tmp/EUROC用于跑最新的随机森林用于做视频/MH_03_medium/disp_pfm/disp_left_npy \
  --disp_right_npy_dir /root/autodl-tmp/EUROC用于跑最新的随机森林用于做视频/MH_03_medium/disp_pfm/disp_right_npy \
  --left_image_dir     /root/autodl-tmp/EUROC用于跑最新的随机森林用于做视频/MH_03_medium/mav0/rectified/cam0/data \
  --model              /root/autodl-tmp/Sceneflow/rf_tro/rf_tro_10feat_mask.pkl \
  --out_dir            /root/autodl-tmp/EUROC用于跑最新的随机森林用于做视频/MH_03_medium/disp_pfm_10feat_conf \
  --gpu_id 0 --use_fil --fil_batch_size 300000 --tau 5.0 --save_workers 6 --max_images 0

python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/pfm/rf_sceneflow_test_10feat_grad_pfm.py \
  --disp_left_npy_dir  /root/autodl-tmp/EUROC用于跑最新的随机森林用于做视频/MH_05_difficult/disp_pfm/disp_left_npy \
  --disp_right_npy_dir /root/autodl-tmp/EUROC用于跑最新的随机森林用于做视频/MH_05_difficult/disp_pfm/disp_right_npy \
  --left_image_dir     /root/autodl-tmp/EUROC用于跑最新的随机森林用于做视频/MH_05_difficult/mav0/rectified/cam0/data \
  --model              /root/autodl-tmp/Sceneflow/rf_tro/rf_tro_10feat_mask.pkl \
  --out_dir            /root/autodl-tmp/EUROC用于跑最新的随机森林用于做视频/MH_05_difficult/disp_pfm_10feat_conf \
  --gpu_id 0 --use_fil --fil_batch_size 300000 --tau 5.0 --save_workers 6 --max_images 0
"""
