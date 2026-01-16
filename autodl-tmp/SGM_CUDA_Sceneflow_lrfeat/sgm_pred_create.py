#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sgm_folder_process.py (LR 版)
=============================

批量使用 CUDA SGM 计算双目视差，同时生成左视差与右视差，并以 KITTI 格式保存 (uint16: disp*256)。
新增特征需求背景：后续训练/推理将使用跨视差特征 `-abs(d_L - d_R(x - d_L, y))` 取代原始 d。
因此这里需要同时得到与左图文件名一致的左、右视差图。

输出结构示例：
  --output <root>
      disp_left/   (与左图同名, uint16, value = d_L * 256)
      disp_right/  (与左图同名, uint16, value = d_R * 256)

注意：
  - 右视差计算：将左右图对调输入 StereoAlgorithm (或提供一个 algo='cuda-sgm-right' 封装)。
    若当前 StereoAlgorithm 不支持直接右视差，可再次创建实例并交换左右图片调用。
  - 左右 disparity 定义：d_L = x_left - x_right, d_R = x_right - x_left。
    在特征计算阶段根据左视差像素 (x,y) 用 d_L 得到右图对应像素 x_r = x - d_L，再采样右视差 d_R(x_r,y)。
  - 若 x_r 越界或对应 d_R 无效则特征置 0。

命令示例：
python sgm_folder_process.py \
  --left /data/KITTI2015/training/image_2 \
  --right /data/KITTI2015/training/image_3 \
  --output /data/sgm_lr_out \
  --num-disparities 128 --block-size 7
"""
import argparse
import os
import sys
from pathlib import Path
import cv2
import numpy as np

_ROOT_PARENT = Path(__file__).resolve().parent.parent
if str(_ROOT_PARENT) not in sys.path:
    sys.path.insert(0, str(_ROOT_PARENT))
try:
    from stereo_algorithm import StereoAlgorithm
except ModuleNotFoundError as e:
    raise ModuleNotFoundError(f"无法导入 StereoAlgorithm 模块: {e}. 请确认 stereo_algorithm.py 位于 {_ROOT_PARENT}")


def compute_disparities(left: np.ndarray, right: np.ndarray, num_disp: int, block_size: int):
    # 计算左右视差，返回 (d_left, d_right)，以 float32 像素单位（可含亚像素）
    """
    返回 (d_left, d_right)，均为 float32，单位为像素（可包含亚像素小数部分）。

    语义说明：
      - d_left[y, x]  = x_left - x_right
        （在左图像像素坐标 (x, y) 处，右图对应像素的列坐标为 x_right = x - d_left）
      - d_right[y, x] = x_right - x_left
        （在右图像像素坐标 (x, y) 处，左图对应像素的列坐标为 x_left = x - d_right）

    备注：训练/特征计算中使用的 cross 特征以左视差为基础，示例：
      x_r = x - d_left[y,x]  # 在右图上采样 dR(x_r, y)

    StereoAlgorithm.compute 返回以像素为单位的视差（可能为浮点，表示亚像素精度），
    这里将其显式转换为 `np.float32` 以便后续数值处理与保存。
    """

    # 左视差（d_left）: 调用 CUDA SGM 算法，传入左/右图像
    algo_l = StereoAlgorithm(
        algo='cuda-sgm', num_disparities=num_disp, block_size=block_size, cuda_available=True
    )
    d_left = algo_l.compute(left, right).astype(np.float32)

    # 右视差：交换输入
    algo_r = StereoAlgorithm(
        algo='cuda-sgm', num_disparities=num_disp, block_size=block_size, cuda_available=True
    )
    d_right = algo_r.compute(right, left).astype(np.float32)

    # 注意：有些实现会把无效视差设为 0 或负值，请在后续处理时注意判断（例如在特征中将无效位置掩码掉）。
    return d_left, d_right


def main():
    # 批处理入口：遍历左右图，计算视差，保存 KITTI 风格 uint16 (disp*256)
    ap = argparse.ArgumentParser(description="Batch SGM (left+right) disparity generation")
    ap.add_argument('--left', required=True, help='左图文件夹')
    ap.add_argument('--right', required=True, help='右图文件夹')
    ap.add_argument('--output', required=True, help='输出根目录')
    ap.add_argument('--num-disparities', type=int, default=128)
    ap.add_argument('--block-size', type=int, default=7)
    ap.add_argument('--crop-m16', action='store_true', help='裁剪到 16 倍数尺寸(左右同步)')
    args = ap.parse_args()

    # 校验并规范化 num_disparities：CUDA SGM 仅支持 16 的倍数，且最大一般为 256
    nd_in = int(args.num_disparities)
    nd_norm = int(np.ceil(max(16, nd_in) / 16.0) * 16)
    if nd_norm > 256:
        print(f"[WARN] CUDA SGM 不支持 num-disparities={nd_in}，上限为 256。已自动设为 256。")
        nd_norm = 256
    elif nd_norm != nd_in:
        print(f"[INFO] 将 num-disparities 从 {nd_in} 规范为 {nd_norm} (16 的倍数)")

    num_disparities = nd_norm

    left_dir = Path(args.left)
    right_dir = Path(args.right)
    out_root = Path(args.output)
    out_left = out_root / 'disp_left'
    out_right = out_root / 'disp_right'
    out_left.mkdir(parents=True, exist_ok=True)
    out_right.mkdir(parents=True, exist_ok=True)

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
        dL, dR = compute_disparities(img_l, img_r, num_disparities, args.block_size)
        # 为了与 KITTI 等常见格式兼容，这里将浮点视差以定点格式保存到 uint16：
        #   保存值 = disparity_in_pixels * 256
        # 乘以 256 的含义：把视差放大到 "以 1/256 像素 为单位" 的整数表示（相当于 8-bit 小数位），
        # 这样可以保留亚像素精度（步长约 0.0039 像素），同时使用 16-bit 存储。
        # 读取时要记得除以 256.0 恢复为像素单位（参见 extract_feature.read_disp_u16）。
        cv2.imwrite(str(out_left / name), (dL * 256.0).astype(np.uint16))
        cv2.imwrite(str(out_right / name), (dR * 256.0).astype(np.uint16))
        count += 1
        if count % 10 == 0:
            print(f'[INFO] 已处理 {count} 张...', end='\r')
    print(f'\n[DONE] 共处理 {count} 张。输出: {out_left}, {out_right}')

if __name__ == '__main__':
    main()

"""
python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/sgm_pred_create.py \
  --left /root/autodl-tmp/Sceneflow/driving_frames_finalpass/frames_finalpass/15mm_focallength/scene_backwards/fast/left \
  --right /root/autodl-tmp/Sceneflow/driving_frames_finalpass/frames_finalpass/15mm_focallength/scene_backwards/fast/right \
  --output /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/drving_111_lr \
  --num-disparities 128 \
  --block-size 7 

  python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/sgm_pred_create.py \
  --left /root/autodl-tmp/2.1black_bright/left \
  --right /root/autodl-tmp/2.1black_bright/right \
  --output /root/autodl-tmp/2.1black_bright/black_bright_lr_disp \
  --num-disparities 128 \
  --block-size 7 

    python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/sgm_pred_create.py \
  --left /root/autodl-tmp/4.short_underground/left \
  --right /root/autodl-tmp/4.short_underground/right \
  --output /root/autodl-tmp/4.short_underground/pred_disp \
  --num-disparities 128 \
  --block-size 7 

      python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/sgm_pred_create.py \
  --left /root/autodl-tmp/3.bike/left \
  --right /root/autodl-tmp/3.bike/right \
  --output /root/autodl-tmp/3.bike/pred_disp \
  --num-disparities 128 \
  --block-size 7

  python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/sgm_pred_create.py \
  --left /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/66_left \
  --right /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/66_right \
  --output /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/driving_122_66/disp \
  --num-disparities 128 \
  --block-size 7

  python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/sgm_pred_create.py \
  --left /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/flyingthings_train_A_0049_left_0006 \
  --right /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/flyingthings_train_A_0049_right_0006 \
  --output /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/flyingthings_0049_0006_features/disp \
  --num-disparities 128 \
  --block-size 7

  python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/sgm_pred_create.py \
  --left /root/autodl-tmp/给文浩用于跑mask/1.chairloopeuroc/cam0/data \
  --right /root/autodl-tmp/给文浩用于跑mask/1.chairloopeuroc/cam1/data \
  --output /root/autodl-tmp/给文浩用于跑mask/1.chairloopeuroc/disp \
  --num-disparities 128 \
  --block-size 7

  python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/sgm_pred_create.py \
  --left /root/autodl-tmp/给文浩用于跑mask/2.2black_blackeuroc/mav0/cam0/data \
  --right /root/autodl-tmp/给文浩用于跑mask/2.2black_blackeuroc/mav0/cam1/data \
  --output /root/autodl-tmp/给文浩用于跑mask/2.2black_blackeuroc/disp \
  --num-disparities 128 \
  --block-size 7
  
  python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/sgm_pred_create.py \
  --left /root/autodl-tmp/给文浩用于跑mask/3.bike/mav0/cam0/data \
  --right /root/autodl-tmp/给文浩用于跑mask/3.bike/mav0/cam1/data \
  --output /root/autodl-tmp/给文浩用于跑mask/3.bike/disp \
  --num-disparities 128 \
  --block-size 7

  python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/sgm_pred_create.py \
  --left /root/autodl-tmp/给文浩用于跑mask/5.long_underground/mav0/cam0/data \
  --right /root/autodl-tmp/给文浩用于跑mask/5.long_underground/mav0/cam1/data \
  --output /root/autodl-tmp/给文浩用于跑mask/5.long_underground/disp \
  --num-disparities 128 \
  --block-size 7

    python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/sgm_pred_create.py \
  --left /root/autodl-tmp/给文浩用于跑mask/6.centralbuilding/mav0/cam0/data \
  --right /root/autodl-tmp/给文浩用于跑mask/6.centralbuilding/mav0/cam1/data \
  --output /root/autodl-tmp/给文浩用于跑mask/6.centralbuilding/disp \
  --num-disparities 128 \
  --block-size 7

  python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/sgm_pred_create.py \
  --left /root/autodl-tmp/给文浩用于跑mask/7.carpark/mav0/cam0/data \
  --right /root/autodl-tmp/给文浩用于跑mask/7.carpark/mav0/cam1/data \
  --output /root/autodl-tmp/给文浩用于跑mask/7.carpark/disp \
  --num-disparities 128 \
  --block-size 7

python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/sgm_pred_create.py \
  --left /root/autodl-tmp/Sceneflow/driving_frames_finalpass/frames_finalpass/15mm_focallength/scene_backwards/fast/left \
  --right /root/autodl-tmp/Sceneflow/driving_frames_finalpass/frames_finalpass/15mm_focallength/scene_backwards/fast/right \
  --output /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/driving_111_lr/driving_111_lr_256 \
  --num-disparities 256 \
  --block-size 7 

python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/sgm_pred_create.py \
  --left /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/flyingthings_train_A_0049_left_0006 \
  --right /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/flyingthings_train_A_0049_right_0006 \
  --output /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/flyingthings_0049_0006_features/disp_256 \
  --num-disparities 256 \
  --block-size 7 

python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/sgm_pred_create.py \
  --left /root/autodl-tmp/给文浩用于跑mask/3.bike/mav0/cam0/data \
  --right /root/autodl-tmp/给文浩用于跑mask/3.bike/mav0/cam1/data \
  --output /root/autodl-tmp/给文浩用于跑mask/3.bike/pfm \
  --num-disparities 256 \
  --block-size 7 

python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/sgm_pred_create.py \
  --left /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/tools/left \
  --right /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/tools/right \
  --output /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/tools/disp\
  --num-disparities 256 \
  --block-size 7 
"""