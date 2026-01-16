#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sgm_pred_create_pfm.py
======================

与 `sgm_pred_create.py` 功能一致：批量计算左右视差。但这里将结果保存为 PFM 浮点格式 (Pf)，便于直接 float32 可视化/分析。
新增选项：可同时导出 `.npy`（float32，便于推理 mmap 加速）。
输出结构示例：
  --output <root>
      disp_left_pfm/   (与左图同名，后缀 .pfm，float32)
      disp_right_pfm/  (与左图同名，后缀 .pfm，float32)

保存注意：PFM 以行倒序存储；写入时使用小端（scale=-1）。

用法示例：
python sgm_pred_create_pfm.py \
  --left /data/KITTI2015/training/image_2 \
  --right /data/KITTI2015/training/image_3 \
  --output /data/sgm_lr_out_pfm \
  --num-disparities 128 --block-size 7

同时导出 .npy：
python sgm_pred_create_pfm.py \
    --left /data/KITTI2015/training/image_2 \
    --right /data/KITTI2015/training/image_3 \
    --output /data/sgm_lr_out_pfm \
    --num-disparities 128 --block-size 7 \
    --export-npy
"""
import argparse
import sys
from pathlib import Path
from typing import Optional
import cv2
import numpy as np

_ROOT_PARENT = Path(__file__).resolve().parent.parent
if str(_ROOT_PARENT) not in sys.path:
    sys.path.insert(0, str(_ROOT_PARENT))
try:
    from stereo_algorithm import StereoAlgorithm
except ModuleNotFoundError as e:
    raise ModuleNotFoundError(f"无法导入 StereoAlgorithm 模块: {e}. 请确认 stereo_algorithm.py 位于 {_ROOT_PARENT}")

# StereoAlgorithm 是否支持 min_disparity 参数（首次尝试后确定），避免重复 TypeError
_STEREO_SUPPORTS_MIN_DISP = True


def write_pfm(path: Path, image: np.ndarray) -> None:
    """将单通道 float32 数组写为 PFM (Pf)。
    PFM 约定：如果使用小端字节序，scale 写负值；数据需上下翻转。
    """
    if image.ndim != 2:
        raise ValueError("仅支持灰度 PFM (H, W)")
    data = np.flipud(image).astype(np.float32)
    height, width = data.shape
    scale = -1.0  # 小端序写负数
    with open(path, "wb") as f:
        f.write(b"Pf\n")
        f.write(f"{width} {height}\n".encode())
        f.write(f"{scale}\n".encode())
        data.tofile(f)


def disp_to_color(disp: np.ndarray, vmin: float, vmax: float, ignore_le0: bool) -> np.ndarray:
    """将视差 float32 映射为伪彩 BGR 图，便于快速可视化。"""
    arr = disp.astype(np.float32)
    if ignore_le0:
        mask = arr <= 0
        arr = arr.copy()
        arr[mask] = np.nan
    # 简单线性归一化到 [0, 255]
    arr_norm = (arr - vmin) / (vmax - vmin + 1e-6)
    arr_norm = np.clip(arr_norm, 0.0, 1.0)
    arr_u8 = (arr_norm * 255).astype(np.uint8)
    colored = cv2.applyColorMap(arr_u8, cv2.COLORMAP_INFERNO)
    return colored


def disp_to_gray(disp: np.ndarray, vmin: float, vmax: float, ignore_le0: bool) -> np.ndarray:
    """将视差 float32 映射为 8-bit 灰度图 (H, W)，值域 [0,255]。"""
    arr = disp.astype(np.float32)
    if ignore_le0:
        mask = arr <= 0
        arr = arr.copy()
        arr[mask] = np.nan
    arr_norm = (arr - vmin) / (vmax - vmin + 1e-6)
    arr_norm = np.clip(arr_norm, 0.0, 1.0)
    gray = (arr_norm * 255).astype(np.uint8)
    return gray


def _robust_range_for_vis(
    disp: np.ndarray,
    default_min: float,
    default_max: float,
    auto: bool,
    p_low: float,
    p_high: float,
    search_min: float | None = None,
    search_max: float | None = None,
    ignore_zero: bool = True,
    ignore_le0: bool = False,
):
    """按百分位生成稳定的可视化范围，避免一黑一白。
    - 当 auto=False 时直接返回默认范围。
    - 当 auto=True 时，先在给定 search 区间内筛选，再按百分位估计 [vmin, vmax]。
    - 可选择忽略 0 或 <=0 的值以减小无效/遮挡对直方图的影响。
    """
    if not auto:
        return float(default_min), float(default_max)

    arr = disp.astype(np.float32)
    m = np.isfinite(arr)
    if search_min is not None:
        m &= arr >= float(search_min)
    if search_max is not None:
        m &= arr <= float(search_max)
    if ignore_le0:
        m &= arr > 0
    elif ignore_zero:
        m &= arr != 0
    vals = arr[m]
    if vals.size >= 20:
        vmin = float(np.percentile(vals, p_low))
        vmax = float(np.percentile(vals, p_high))
        if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
            vmin, vmax = float(default_min), float(default_max)
    elif vals.size > 0:
        vmin, vmax = float(np.min(vals)), float(np.max(vals))
        if vmin == vmax:
            # 退化时稍微留一点 margin
            vmin -= 1.0
            vmax += 1.0
    else:
        vmin, vmax = float(default_min), float(default_max)
    return vmin, vmax


def compute_disparities(
    left: np.ndarray,
    right: np.ndarray,
    num_disp: int,
    block_size: int,
    min_disp_left: int,
    min_disp_right: int,
):
    # 计算左右视差，返回 (d_left, d_right)，以 float32 像素单位（可含亚像素）
    # 左右目允许使用不同的 min_disp，以便实现 [0,N] 与 [-N,0] 的分区搜索
    algo_l = StereoAlgorithm(
        algo='cuda-sgm', num_disparities=num_disp, block_size=block_size,
        min_disp=min_disp_left, cuda_available=True
    )
    d_left = algo_l.compute(left, right).astype(np.float32)

    algo_r = StereoAlgorithm(
        algo='cuda-sgm', num_disparities=num_disp, block_size=block_size,
        min_disp=min_disp_right, cuda_available=True
    )
    d_right = algo_r.compute(right, left).astype(np.float32)
    return d_left, d_right


def main():
    ap = argparse.ArgumentParser(description="Batch SGM (left+right) disparity generation to PFM (float32)")
    ap.add_argument('--left', required=True, help='左图文件夹')
    ap.add_argument('--right', required=True, help='右图文件夹')
    ap.add_argument('--output', required=True, help='输出根目录')
    ap.add_argument('--num-disparities', type=int, default=128)
    ap.add_argument('--min-disparity', type=int, default=0, help='视差搜索起点，可为负，搜索区间为 [min_disp, min_disp + num_disp)（作为默认左右共用值）')
    ap.add_argument('--left-min-disparity', type=int, default=None, help='左目最小视差（优先级高于 --min-disparity）')
    ap.add_argument('--right-min-disparity', type=int, default=None, help='右目最小视差（优先级高于 --min-disparity）')
    ap.add_argument('--split-signed-range', action='store_true',
                    help='启用后强制左目范围 [0, N]、右目范围 [-N, 0]，其中 N=num-disparities；并在未显式指定可视化范围时同步设置可视化范围。')
    ap.add_argument('--block-size', type=int, default=7)
    ap.add_argument('--crop-m16', action='store_true', help='裁剪到 16 倍数尺寸(左右同步)')
    ap.add_argument('--vis', action='store_true', help='同时保存伪彩/灰度 PNG 便于快速查看')
    ap.add_argument('--vis-vmin', type=float, default=0.0, help='全局可视化最小值 (默认用于左目)')
    ap.add_argument('--vis-vmax', type=float, default=256.0, help='全局可视化最大值 (默认用于左目)')
    # 左右目可选独立范围；未提供时：左用 vis-vmin/vmax；右默认为 [-vis-vmax, 0]
    ap.add_argument('--vis-left-vmin', type=float, default=None, help='左目可视化最小值，缺省用 --vis-vmin')
    ap.add_argument('--vis-left-vmax', type=float, default=None, help='左目可视化最大值，缺省用 --vis-vmax')
    ap.add_argument('--vis-right-vmin', type=float, default=None, help='右目可视化最小值，缺省为 -vis-vmax')
    ap.add_argument('--vis-right-vmax', type=float, default=None, help='右目可视化最大值，缺省为 0')
    ap.add_argument('--vis-ignore-nonpositive', action='store_true', help='左目可视化忽略 <=0 视差（置为透明）')
    ap.add_argument('--vis-auto-range', action='store_true',
                    help='按百分位自适应每帧左右目可视化范围，缓解一黑一白（未提供显式范围时强烈推荐）。')
    ap.add_argument('--vis-percentile-low', type=float, default=2.0, help='自适应范围下限百分位（默认 2）')
    ap.add_argument('--vis-percentile-high', type=float, default=98.0, help='自适应范围上限百分位（默认 98）')
    ap.add_argument('--vis-right-abs', action='store_true',
                    help='右目仅在可视化时取绝对值，并在未手动范围时使用与左目一致的归一化范围。')
    ap.add_argument('--export-npy', action='store_true', help='同时导出 .npy（float32）到 disp_left_npy/ 与 disp_right_npy/')
    ap.add_argument('--vis-right-only', action='store_true',
                    help='仅生成右目可视化（不输出左目可视化 PNG/灰度），其余输出保持不变。')
    args = ap.parse_args()

    # 规范化 num_disparities（16 的倍数，上限 256）
    nd_in = int(args.num_disparities)
    nd_norm = int(np.ceil(max(16, nd_in) / 16.0) * 16)
    if nd_norm > 256:
        print(f"[WARN] CUDA SGM 不支持 num-disparities={nd_in}，上限为 256。已自动设为 256。")
        nd_norm = 256
    elif nd_norm != nd_in:
        print(f"[INFO] 将 num-disparities 从 {nd_in} 规范为 {nd_norm} (16 的倍数)")
    num_disparities = nd_norm
    # 计算左右最小视差（支持独立设置或一键分区）
    if args.split_signed_range:
        min_disp_left = 0
        min_disp_right = -num_disparities
    else:
        default_min = int(args.min_disparity)
        min_disp_left = int(args.left_min_disparity) if args.left_min_disparity is not None else default_min
        min_disp_right = int(args.right_min_disparity) if args.right_min_disparity is not None else default_min

    left_dir = Path(args.left)
    right_dir = Path(args.right)
    out_root = Path(args.output)
    out_left = out_root / 'disp_left_pfm'
    out_right = out_root / 'disp_right_pfm'
    out_left_npy = out_root / 'disp_left_npy'
    out_right_npy = out_root / 'disp_right_npy'
    vis_left = out_root / 'disp_left_vis'
    vis_right = out_root / 'disp_right_vis'
    vis_left_gray = out_root / 'disp_left_gray'
    vis_right_gray = out_root / 'disp_right_gray'
    out_left.mkdir(parents=True, exist_ok=True)
    out_right.mkdir(parents=True, exist_ok=True)
    if args.export_npy:
        out_left_npy.mkdir(parents=True, exist_ok=True)
        out_right_npy.mkdir(parents=True, exist_ok=True)
    if args.vis:
        if not args.vis_right_only:
            vis_left.mkdir(parents=True, exist_ok=True)
            vis_left_gray.mkdir(parents=True, exist_ok=True)
        vis_right.mkdir(parents=True, exist_ok=True)
        vis_right_gray.mkdir(parents=True, exist_ok=True)

    if not left_dir.exists() or not right_dir.exists():
        print('[ERR] 输入目录不存在')
        sys.exit(1)

    has_cuda = hasattr(cv2, 'cuda') and cv2.cuda.getCudaEnabledDeviceCount() > 0
    if not has_cuda:
        print('[ERR] CUDA 不可用')
        sys.exit(1)

    left_imgs = sorted([p for p in left_dir.glob('*') if p.suffix.lower() in {'.png', '.jpg', '.jpeg'}])
    right_imgs = sorted([p for p in right_dir.glob('*') if p.suffix.lower() in {'.png', '.jpg', '.jpeg'}])
    right_map = {p.name: p for p in right_imgs}

    count = 0
    for lp in left_imgs:
        name = lp.name
        if name not in right_map:
            print(f'[WARN] 无匹配右图: {name}')
            continue
        rp = right_map[name]
        img_l = cv2.imread(str(lp), cv2.IMREAD_GRAYSCALE)
        img_r = cv2.imread(str(rp), cv2.IMREAD_GRAYSCALE)
        if img_l is None or img_r is None:
            print(f'[WARN] 读取失败: {name}')
            continue
        if args.crop_m16:
            h, w = img_l.shape
            h16 = (h // 16) * 16
            w16 = (w // 16) * 16
            img_l = img_l[:h16, :w16]
            img_r = img_r[:h16, :w16]

        dL, dR = compute_disparities(img_l, img_r, num_disparities, args.block_size, min_disp_left, min_disp_right)

        out_l_path = (out_left / name).with_suffix('.pfm')
        out_r_path = (out_right / name).with_suffix('.pfm')
        write_pfm(out_l_path, dL)
        write_pfm(out_r_path, dR)

        if args.export_npy:
            np.save((out_left_npy / name).with_suffix('.npy'), dL.astype(np.float32))
            np.save((out_right_npy / name).with_suffix('.npy'), dR.astype(np.float32))

        if args.vis:
            # 基础范围：若 split 且未显式提供，使用 [0,N] / [-N,0]；否则落回到手动范围
            no_manual_vis = (
                args.vis_left_vmin is None and args.vis_left_vmax is None and
                args.vis_right_vmin is None and args.vis_right_vmax is None
            )
            if args.split_signed_range and no_manual_vis:
                base_lvmin, base_lvmax = 0.0, float(num_disparities)
                base_rvmin, base_rvmax = -float(num_disparities), 0.0
            else:
                base_lvmin = args.vis_left_vmin if args.vis_left_vmin is not None else args.vis_vmin
                base_lvmax = args.vis_left_vmax if args.vis_left_vmax is not None else args.vis_vmax
                base_rvmin = args.vis_right_vmin if args.vis_right_vmin is not None else -float(args.vis_vmax)
                base_rvmax = args.vis_right_vmax if args.vis_right_vmax is not None else 0.0

            # 是否启用自适应可视化范围：
            auto_vis = args.vis_auto_range or (args.split_signed_range and no_manual_vis)
            lvmin, lvmax = _robust_range_for_vis(
                dL, base_lvmin, base_lvmax, auto_vis,
                args.vis_percentile_low, args.vis_percentile_high,
                search_min=float(min_disp_left),
                search_max=float(min_disp_left + num_disparities),
                ignore_zero=True,
                ignore_le0=(args.vis_ignore_nonpositive or min_disp_left >= 0)
            )

            # 右目可视化是否取绝对值
            dR_vis = np.abs(dR) if args.vis_right_abs else dR
            # 计算右目范围（若 vis-right-abs 且未手动范围，则与左目范围对齐以保证观感相近）
            if args.vis_right_abs and no_manual_vis:
                rvmin, rvmax = lvmin, lvmax
            else:
                if args.vis_right_abs:
                    r_search_min, r_search_max = 0.0, float(num_disparities)
                else:
                    r_search_min = float(min_disp_right)
                    r_search_max = float(min_disp_right + num_disparities)
                rvmin, rvmax = _robust_range_for_vis(
                    dR_vis, base_rvmin, base_rvmax, auto_vis,
                    args.vis_percentile_low, args.vis_percentile_high,
                    search_min=r_search_min,
                    search_max=r_search_max,
                    ignore_zero=True,
                    ignore_le0=False
                )

            # 左目可视化可选跳过
            if not args.vis_right_only:
                color_l = disp_to_color(dL, lvmin, lvmax, args.vis_ignore_nonpositive)
                cv2.imwrite(str((vis_left / name).with_suffix('.png')), color_l)
                gray_l = disp_to_gray(dL, lvmin, lvmax, args.vis_ignore_nonpositive)
                cv2.imwrite(str((vis_left_gray / name).with_suffix('.png')), gray_l)

            # 右目不忽略 <=0，因为负值是有效范围
            color_r = disp_to_color(dR_vis, rvmin, rvmax, False)
            cv2.imwrite(str((vis_right / name).with_suffix('.png')), color_r)
            gray_r = disp_to_gray(dR_vis, rvmin, rvmax, False)
            cv2.imwrite(str((vis_right_gray / name).with_suffix('.png')), gray_r)

        count += 1
        if count % 10 == 0:
            print(f'[INFO] 已处理 {count} 张...', end='\r')

    print(f'\n[DONE] 共处理 {count} 张。输出: {out_left}, {out_right}')


if __name__ == '__main__':
    main()

"""
示例（PFM + 同步导出 NPY）：
python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/pfm/sgm_pred_create_pfm.py \
    --left   /root/autodl-tmp/Sceneflow/driving_frames_finalpass/frames_finalpass/15mm_focallength/scene_backwards/fast/left \
    --right  /root/autodl-tmp/Sceneflow/driving_frames_finalpass/frames_finalpass/15mm_focallength/scene_backwards/fast/right \
    --output /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/driving_111_lr/driving_111_lr_256_pfm \
    --num-disparities 256 \
    --block-size 7 \
    --split-signed-range \
    --vis --vis-right-abs \
    --export-npy

python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/pfm/sgm_pred_create_pfm.py \
    --left   /root/autodl-tmp/给文浩用于跑mask/1.chairloopeuroc/cam0/data \
    --right  /root/autodl-tmp/给文浩用于跑mask/1.chairloopeuroc/cam1/data \
    --output /root/autodl-tmp/给文浩用于跑mask/1.chairloopeuroc/disp_pfm \
    --num-disparities 256 \
    --block-size 7 \
    --split-signed-range \
    --vis --vis-right-abs \
    --export-npy

python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/pfm/sgm_pred_create_pfm.py \
    --left   /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/flyingthings_train_A_0049_left_0006 \
    --right  /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/flyingthings_train_A_0049_right_0006 \
    --output /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/flyingthings_0049_0006_features/pfm \
    --num-disparities 256 \
    --block-size 7 \
    --split-signed-range \
    --vis --vis-right-abs \
    --export-npy

python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/pfm/sgm_pred_create_pfm.py \
    --left   /root/autodl-tmp/给文浩用于跑mask/3.bike/mav0/cam0/data \
    --right  /root/autodl-tmp/给文浩用于跑mask/3.bike/mav0/cam1/data \
    --output /root/autodl-tmp/给文浩用于跑mask/3.bike/pfm \
    --num-disparities 256 \
    --block-size 7 \
    --split-signed-range \
    --vis --vis-right-abs \
    --export-npy

python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/pfm/sgm_pred_create_pfm.py \
  --left   /root/autodl-tmp/给文浩用于跑mask/3.bike/mav0/cam0/data \
  --right  /root/autodl-tmp/给文浩用于跑mask/3.bike/mav0/cam1/data \
  --output /root/autodl-tmp/给文浩用于跑mask/3.bike/pfm \
  --num-disparities 256 \
  --block-size 7 \
  --split-signed-range \
  --vis --vis-right-abs \
  --vis-right-only

python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/pfm/sgm_pred_create_pfm.py \
  --left   /root/autodl-tmp/给文浩用于跑mask/3.bike/mav0/cam0/data \
  --right  /root/autodl-tmp/给文浩用于跑mask/3.bike/mav0/cam1/data \
  --output /root/autodl-tmp/给文浩用于跑mask/3.bike/pfm \
  --num-disparities 256 \
  --block-size 7 \
  --num-disparities 256 \
  --block-size 7 \
  --split-signed-range \
  --vis \
  --vis-auto-range

python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/pfm/sgm_pred_create_pfm.py \
  --left   /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/flyingthings_train_A_0049_left_0006 \
  --right  /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/flyingthings_train_A_0049_right_0006 \
  --output /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/flyingthings_train_A_0049_right_0006/pfm \
  --num-disparities 256 \
  --block-size 7 \
  --split-signed-range \
  --vis \
  --vis-auto-range

python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/pfm/sgm_pred_create_pfm.py \
  --left  /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/tools/left \
  --right  /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/tools/right \
  --output /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/tools/right/pfm \
  --num-disparities 256 \
  --block-size 7 \
  --split-signed-range \
  --vis --vis-right-abs 

python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/pfm/sgm_pred_create_pfm.py \
  --left  /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/tools/left \
  --right /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/tools/right \
  --output /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/tools/right/pfm \
  --num-disparities 256 \
  --block-size 7 \
  --split-signed-range \
  --vis --vis-right-abs \
  --vis-left-vmin 0 --vis-left-vmax 256

python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/pfm/sgm_pred_create_pfm.py \
  --left  /root/autodl-tmp/1731829163106537216/left \
  --right /root/autodl-tmp/1731829163106537216/right \
  --output /root/autodl-tmp/1731829163106537216/pfm \
  --num-disparities 256 \
  --block-size 7 \
  --split-signed-range \
  --vis --vis-right-abs \
  --export-npy

python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/pfm/sgm_pred_create_pfm.py \
  --left  /root/autodl-tmp/EUROC用于跑最新的随机森林用于做视频/MH_01_easy/rect_cam0 \
  --right /root/autodl-tmp/EUROC用于跑最新的随机森林用于做视频/MH_01_easy/rect_cam1 \
  --output /root/autodl-tmp/EUROC用于跑最新的随机森林用于做视频/MH_01_easy/pfm \
  --num-disparities 256 \
  --block-size 7 \
  --split-signed-range \
  --vis --vis-right-abs \
  --export-npy

python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/pfm/sgm_pred_create_pfm.py \
  --left  /root/autodl-tmp/EUROC用于跑最新的随机森林用于做视频/MH_03_medium/mav0/cam0/data \
  --right /root/autodl-tmp/EUROC用于跑最新的随机森林用于做视频/MH_03_medium/mav0/cam1/data \
  --output /root/autodl-tmp/EUROC用于跑最新的随机森林用于做视频/MH_03_medium/pfm \
  --num-disparities 256 \
  --block-size 7 \
  --split-signed-range \
  --vis --vis-right-abs \
  --export-npy

python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/pfm/sgm_pred_create_pfm.py \
  --left  /root/autodl-tmp/EUROC用于跑最新的随机森林用于做视频/MH_05_difficult/mav0/cam0/data \
  --right /root/autodl-tmp/EUROC用于跑最新的随机森林用于做视频/MH_05_difficult/mav0/cam1/data \
  --output /root/autodl-tmp/EUROC用于跑最新的随机森林用于做视频/MH_05_difficult/pfm \
  --num-disparities 256 \
  --block-size 7 \
  --split-signed-range \
  --vis --vis-right-abs \
  --export-npy

python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/pfm/sgm_pred_create_pfm.py \
  --left  /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/tools/left \
  --right /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/tools/right \
  --output /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/tools/pfm \
  --num-disparities 256 \
  --block-size 7 \
  --split-signed-range \
  --vis --vis-right-abs 

python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/pfm/sgm_pred_create_pfm.py \
  --left  /root/autodl-tmp/给文浩用于跑mask/1.chairloopeuroc/cam0/data \
  --right /root/autodl-tmp/给文浩用于跑mask/1.chairloopeuroc/cam1/data \
  --output /root/autodl-tmp/给文浩用于跑mask/1.chairloopeuroc/disp_pfm \
  --num-disparities 256 \
  --block-size 7 \
  --split-signed-range \
  --vis --vis-right-abs 

python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/pfm/sgm_pred_create_pfm.py \
  --left  /root/autodl-tmp/给文浩用于跑mask/2.2black_blackeuroc/mav0/cam0/data \
  --right /root/autodl-tmp/给文浩用于跑mask/2.2black_blackeuroc/mav0/cam1/data \
  --output /root/autodl-tmp/给文浩用于跑mask/2.2black_blackeuroc/disp_pfm \
  --num-disparities 256 \
  --block-size 7 \
  --split-signed-range \
  --vis --vis-right-abs 

python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/pfm/sgm_pred_create_pfm.py \
  --left  /root/autodl-tmp/给文浩用于跑mask/3.bike/mav0/cam0/data \
  --right /root/autodl-tmp/给文浩用于跑mask/3.bike/mav0/cam1/data \
  --output /root/autodl-tmp/给文浩用于跑mask/3.bike/disp_pfm \
  --num-disparities 256 \
  --block-size 7 \
  --split-signed-range \
  --vis --vis-right-abs 

python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/pfm/sgm_pred_create_pfm.py \
  --left  /root/autodl-tmp/给文浩用于跑mask/5.long_underground/mav0/cam0/data \
  --right /root/autodl-tmp/给文浩用于跑mask/5.long_underground/mav0/cam1/data \
  --output /root/autodl-tmp/给文浩用于跑mask/5.long_underground/disp_pfm \
  --num-disparities 256 \
  --block-size 7 \
  --split-signed-range \
  --vis --vis-right-abs 

python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/pfm/sgm_pred_create_pfm.py \
  --left  /root/autodl-tmp/给文浩用于跑mask/6.centralbuilding/mav0/cam0/data \
  --right /root/autodl-tmp/给文浩用于跑mask/6.centralbuilding/mav0/cam1/data \
  --output /root/autodl-tmp/给文浩用于跑mask/6.centralbuilding/disp_pfm \
  --num-disparities 256 \
  --block-size 7 \
  --split-signed-range \
  --vis --vis-right-abs 

python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/pfm/sgm_pred_create_pfm.py \
  --left  /root/autodl-tmp/给文浩用于跑mask/7.carpark/mav0/cam0/data \
  --right /root/autodl-tmp/给文浩用于跑mask/7.carpark/mav0/cam1/data \
  --output /root/autodl-tmp/给文浩用于跑mask/7.carpark/disp_pfm \
  --num-disparities 256 \
  --block-size 7 \
  --split-signed-range \
  --vis --vis-right-abs 

python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/pfm/sgm_pred_create_pfm.py \
  --left  /root/autodl-tmp/EUROC用于跑最新的随机森林用于做视频/MH_01_easy/mav0/rectified/cam0/data \
  --right /root/autodl-tmp/EUROC用于跑最新的随机森林用于做视频/MH_01_easy/mav0/rectified/cam1/data \
  --output /root/autodl-tmp/EUROC用于跑最新的随机森林用于做视频/MH_01_easy/disp_pfm \
  --num-disparities 256 \
  --block-size 7 \
  --split-signed-range \
  --vis --vis-right-abs \
  --export-npy

python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/pfm/sgm_pred_create_pfm.py \
  --left  /root/autodl-tmp/EUROC用于跑最新的随机森林用于做视频/MH_03_medium/mav0/rectified/cam0/data \
  --right /root/autodl-tmp/EUROC用于跑最新的随机森林用于做视频/MH_03_medium/mav0/rectified/cam1/data \
  --output /root/autodl-tmp/EUROC用于跑最新的随机森林用于做视频/MH_03_medium/disp_pfm \
  --num-disparities 256 \
  --block-size 7 \
  --split-signed-range \
  --vis --vis-right-abs \
  --export-npy

python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/pfm/sgm_pred_create_pfm.py \
  --left  /root/autodl-tmp/EUROC用于跑最新的随机森林用于做视频/MH_05_difficult/mav0/rectified/cam0/data \
  --right /root/autodl-tmp/EUROC用于跑最新的随机森林用于做视频/MH_05_difficult/mav0/rectified/cam1/data \
  --output /root/autodl-tmp/EUROC用于跑最新的随机森林用于做视频/MH_05_difficult/disp_pfm \
  --num-disparities 256 \
  --block-size 7 \
  --split-signed-range \
  --vis --vis-right-abs \
  --export-npy

python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/pfm/sgm_pred_create_pfm.py \
  --left  /root/autodl-tmp/test/left \
  --right /root/autodl-tmp/test/right \
  --output /root/autodl-tmp/disp_pfm \
  --num-disparities 256 \
  --block-size 7 \
  --split-signed-range \
  --vis --vis-right-abs \
  --export-npy
"""