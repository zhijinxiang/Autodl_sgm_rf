import argparse
import cv2
import numpy as np
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description="图片伪彩色上色并按百分比置黑")
    parser.add_argument('--img', help='输入图片路径')
    parser.add_argument('--out', help='输出图片路径')
    parser.add_argument('--img-dir', help='输入图片文件夹')
    parser.add_argument('--out-dir', help='输出图片文件夹')
    parser.add_argument('--low-percent', type=float, default=2.0, help='低百分比阈值（默认2）')
    parser.add_argument('--high-percent', type=float, default=98.0, help='高百分比阈值（默认98）')
    args = parser.parse_args()

    def process_one(img_path, out_path):
        img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
        if img is None:
            print(f'[WARN] 未找到图片: {img_path}')
            return
        if img.ndim == 3:
            img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            img_gray = img.astype(np.float32)
        valid = np.isfinite(img_gray)
        vals = img_gray[valid]
        if vals.size == 0:
            print(f'[WARN] 图片无有效像素: {img_path}')
            return
        low = np.percentile(vals, args.low_percent)
        high = np.percentile(vals, args.high_percent)
        norm = (img_gray - low) / (high - low)
        norm = np.clip(norm, 0, 1)
        u8 = (norm * 255).astype(np.uint8)
        color = cv2.applyColorMap(u8, cv2.COLORMAP_INFERNO)
        mask = (img_gray < low) | (img_gray > high) | (~valid)
        color[mask] = (0, 0, 0)
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), color)
        print(f'[OK] {img_path} -> {out_path}')

    if args.img_dir and args.out_dir:
        img_dir = Path(args.img_dir)
        out_dir = Path(args.out_dir)
        exts = ['.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff']
        img_files = [p for p in img_dir.rglob('*') if p.suffix.lower() in exts]
        if not img_files:
            print(f'[WARN] 文件夹中未找到图片: {img_dir}')
            return
        for img_path in img_files:
            rel_path = img_path.relative_to(img_dir)
            out_path = out_dir / rel_path
            process_one(img_path, out_path)
    elif args.img and args.out:
        process_one(args.img, args.out)
    else:
        print('请指定 --img 和 --out，或 --img-dir 和 --out-dir')
        return

if __name__ == '__main__':
    main()

"""
python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/tools/picture_vis.py --img /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/tools/disp/disp_left/1.png --out /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/tools/disp/disp_left_inferno/1.png --low-percent 2 --high-percent 83

python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/tools/picture_vis.py --img-dir /root/autodl-tmp/给文浩用于跑mask/1.chairloopeuroc/disp/disp_left --out-dir /root/autodl-tmp/给文浩用于跑mask/1.chairloopeuroc/disp/disp_left_color --low-percent 2 --high-percent 98
"""