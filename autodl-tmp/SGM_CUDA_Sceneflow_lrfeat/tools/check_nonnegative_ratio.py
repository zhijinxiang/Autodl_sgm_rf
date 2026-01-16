#!/usr/bin/env python3
import argparse
from pathlib import Path
import numpy as np


def iter_files(root: Path, ext: str):
    if root.is_file():
        if root.suffix.lower() == ext:
            yield root
        return
    # Walk recursively for matching suffix
    for p in root.rglob(f"*{ext}"):
        if p.is_file():
            yield p


def load_pfm(path: Path) -> np.ndarray:
    """读取单通道 PFM (Pf)。"""
    with open(path, 'rb') as f:
        header = f.readline().decode('ascii').strip()
        if header != 'Pf':
            raise ValueError(f"仅支持灰度 PFM (Pf), 文件头为 {header}")
        dims = f.readline().decode('ascii').strip()
        while dims.startswith('#') or len(dims) == 0:
            dims = f.readline().decode('ascii').strip()
        try:
            width, height = map(int, dims.split())
        except Exception as e:
            raise ValueError(f"无法解析尺寸行: '{dims}' ({e})")
        scale_line = f.readline().decode('ascii').strip()
        while scale_line.startswith('#') or len(scale_line) == 0:
            scale_line = f.readline().decode('ascii').strip()
        try:
            scale = float(scale_line)
        except Exception as e:
            raise ValueError(f"无法解析 scale: '{scale_line}' ({e})")
        endian = '<' if scale < 0 else '>'
        data = np.fromfile(f, endian + 'f4', count=width * height)
        if data.size != width * height:
            raise ValueError(f"数据长度不足: 期望 {width*height}, 实际 {data.size}")
        img = np.flipud(data.reshape((height, width)))  # 写入时上下翻转过，这里翻回
        return img


def load_any(path: Path) -> np.ndarray:
    ext = path.suffix.lower()
    if ext == '.npy':
        return np.load(path, mmap_mode='r')
    if ext == '.pfm':
        return load_pfm(path)
    raise ValueError(f"不支持的扩展名: {ext}")


def summarize_file(path: Path, threshold: float) -> tuple[float, int, float, float, float]:
    arr = load_any(path)
    total = arr.size
    if total == 0:
        return 0.0, 0, float('nan'), float('nan'), float('nan')
    nonneg = np.count_nonzero(arr >= threshold)
    ratio = nonneg / float(total)
    # Basic stats for context
    arr_min = float(np.nanmin(arr))
    arr_max = float(np.nanmax(arr))
    arr_mean = float(np.nanmean(arr))
    return ratio, total, arr_min, arr_max, arr_mean


def main():
    ap = argparse.ArgumentParser(description="统计视差/深度文件中像素值 >=T 的比例")
    ap.add_argument('path', type=str, help='文件或目录（递归扫描）')
    ap.add_argument('--ext', type=str, default='.npy', help='文件扩展名，默认 .npy；支持 .npy 或 .pfm')
    ap.add_argument('--threshold', type=float, default=0.0, help='阈值 T（默认 0.0），统计像素 >=T 的比例')
    args = ap.parse_args()

    root = Path(args.path).expanduser()
    if not root.exists():
        raise SystemExit(f"路径不存在: {root}")
    ext = args.ext.lower()

    files = list(iter_files(root, ext))
    if not files:
        raise SystemExit(f"未找到扩展名为 {ext} 的文件")

    print(f"找到 {len(files)} 个文件，扩展名 {ext}；阈值 T={args.threshold:g}\n")
    for p in sorted(files):
        ratio, total, vmin, vmax, vmean = summarize_file(p, args.threshold)
        print(f"{p}: >={args.threshold:g} 占比 {ratio:.4f} ({ratio*100:.2f}%), 总像素 {total}, min {vmin:.3f}, max {vmax:.3f}, mean {vmean:.3f}")


if __name__ == '__main__':
    main()

"""
python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/tools/check_nonnegative_ratio.py \
  /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/1731744245.305037_pic/pfm/disp_right_pfm \
  --ext .pfm \
  --threshold -2.0
"""