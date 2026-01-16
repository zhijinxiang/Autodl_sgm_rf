import cv2
import os
import numpy as np
from glob import glob
import argparse

def create_video_without_display(left_dir, right_dir, confidence_dir, output_video='output_side_by_side.mp4', fps=20, max_images=0):
    """
    将左目、右目和置信度图像并排显示并保存为视频（不显示）
    """
    
    # 获取图像文件
    left_images = sorted(glob(os.path.join(left_dir, '*')))
    right_images = sorted(glob(os.path.join(right_dir, '*')))
    confidence_images = sorted(glob(os.path.join(confidence_dir, '*')))
    
    # 过滤出图像文件
    img_extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff'}
    left_images = [f for f in left_images if os.path.splitext(f)[1].lower() in img_extensions]
    right_images = [f for f in right_images if os.path.splitext(f)[1].lower() in img_extensions]
    confidence_images = [f for f in confidence_images if os.path.splitext(f)[1].lower() in img_extensions]
    
    # 取最短的长度，并可选限制数量
    min_length = min(len(left_images), len(right_images), len(confidence_images))
    if max_images and max_images > 0:
        min_length = min(min_length, max_images)
    left_images = left_images[:min_length]
    right_images = right_images[:min_length]
    confidence_images = confidence_images[:min_length]
    
    print(f"找到 {min_length} 组对应图像")
    
    if min_length == 0:
        print("错误: 没有找到图像文件!")
        return
    
    # 读取第一张图像获取尺寸
    first_left = cv2.imread(left_images[0])
    first_confidence = cv2.imread(confidence_images[0], cv2.IMREAD_GRAYSCALE)
    
    h, w = first_left.shape[:2]
    total_width = w * 3
    
    # 创建视频写入对象
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(output_video, fourcc, fps, (total_width, h))
    
    print(f"开始处理...")
    print(f"输出尺寸: {total_width}x{h}, 帧率: {fps}fps")
    
    for i in range(min_length):
        # 读取图像
        left_img = cv2.imread(left_images[i])
        right_img = cv2.imread(right_images[i])
        confidence_img = cv2.imread(confidence_images[i], cv2.IMREAD_GRAYSCALE)
        
        if left_img is None or right_img is None or confidence_img is None:
            continue
        
        # 调整尺寸
        left_img = cv2.resize(left_img, (w, h))
        right_img = cv2.resize(right_img, (w, h))
        confidence_img = cv2.resize(confidence_img, (w, h))
        
        # 转换置信度图像
        confidence_3ch = cv2.cvtColor(confidence_img, cv2.COLOR_GRAY2BGR)
        
        # 拼接
        combined = np.hstack((left_img, right_img, confidence_3ch))
        
        # 写入视频
        video_writer.write(combined)
        
        # 进度显示
        if (i + 1) % 100 == 0 or i + 1 == min_length:
            print(f"进度: {i+1}/{min_length} ({((i+1)/min_length*100):.1f}%)")
    
    video_writer.release()
    print(f"\n完成! 视频已保存到: {output_video}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--left', required=True, help='左目图像文件夹')
    parser.add_argument('--right', required=True, help='右目图像文件夹')
    parser.add_argument('--confidence', required=True, help='置信度图像文件夹')
    parser.add_argument('--output', default='output.mp4', help='输出视频文件名')
    parser.add_argument('--fps', type=int, default=20, help='帧率')
    parser.add_argument('--max-images', type=int, default=0, help='仅处理前 N 张 (0 表示全部)')
    
    args = parser.parse_args()
    
    create_video_without_display(
        left_dir=args.left,
        right_dir=args.right,
        confidence_dir=args.confidence,
        output_video=args.output,
        fps=args.fps,
        max_images=args.max_images
    )
"""
python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/left_right_conf.py --left /root/autodl-tmp/2.1black_bright/left --right /root/autodl-tmp/2.1black_bright/right --confidence /root/autodl-tmp/2.1black_bright/black_bright_lr_conf_predict_grad_tau5/confidence_pred --output /root/autodl-tmp/2.1black_bright/left_right_conf.mp4 --fps 20

python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/left_right_conf.py --left /root/autodl-tmp/3.bike/left --right /root/autodl-tmp/3.bike/right --confidence /root/autodl-tmp/3.bike/bike_lr_conf_predict_grad/confidence_pred --output /root/autodl-tmp/3.bike/left_right_conf.mp4 --fps 20

python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/left_right_conf.py \
  --left /root/autodl-tmp/给文浩用于跑mask/1.chairloopeuroc/cam0/data \
  --right /root/autodl-tmp/给文浩用于跑mask/1.chairloopeuroc/cam1/data \
  --confidence /root/autodl-tmp/给文浩用于跑mask/1.chairloopeuroc/disp_pfm_8feat_conf/confidence_pred \
  --output /root/autodl-tmp/给文浩用于跑mask/1.chairloopeuroc/disp_pfm_8feat_conf/left_right_conf.mp4 \
  --fps 20 \
  --max-images 100
"""