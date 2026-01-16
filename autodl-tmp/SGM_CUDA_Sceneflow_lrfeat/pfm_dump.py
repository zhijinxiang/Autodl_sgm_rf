#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
读取 PFM 文件并打印所有数值与基本统计信息。

用法示例：
  python pfm_dump.py --pfm /path/to/foo.pfm
  python pfm_dump.py --pfm /path/to/foo.pfm --limit 100   # 仅显示前 100 个数值
  python pfm_dump.py --pfm /path/to/foo.pfm --save npy /tmp/foo.npy  # 保存为 .npy
  python pfm_dump.py --pfm /path/to/foo.pfm --save txt /tmp/foo.txt  # 保存为文本（行列）
"""
import argparse
from pathlib import Path
import numpy as np


def read_pfm(pfm_path: Path) -> np.ndarray:
    """读取灰度 PFM，返回 float32 数组（H,W），并进行 flipud 以匹配常规坐标系。"""
    with open(pfm_path, 'rb') as f:
        header = f.readline().decode('ascii').strip()
        if header != 'Pf':
            raise ValueError('仅支持灰度 Pf')
        w_s, h_s = f.readline().decode('ascii').strip().split()
        w, h = int(w_s), int(h_s)
        scale = float(f.readline().decode('ascii').strip())
        endian = '<' if scale < 0 else '>'
        data = f.read(w * h * 4)
        arr = np.frombuffer(data, dtype=endian + 'f4').reshape(h, w)
        return np.flipud(arr).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description='Dump values from a PFM file')
    ap.add_argument('--pfm', required=True, help='PFM 文件路径 (Pf)')
    ap.add_argument('--limit', type=int, default=0, help='打印前 N 个数值，0 表示全部')
    ap.add_argument('--save', nargs=2, metavar=('fmt', 'out'), default=None,
                    help='保存数组到文件：fmt=npy|txt，out=输出路径')
    args = ap.parse_args()

    pfm_path = Path(args.pfm)
    if not pfm_path.exists():
        raise FileNotFoundError(f'not found: {pfm_path}')

    arr = read_pfm(pfm_path)
    h, w = arr.shape
    finite_mask = np.isfinite(arr)
    valid_mask = (arr > 0) & finite_mask

    print(f'PFM: {pfm_path}')
    print(f'  shape: {h}x{w}')
    print(f'  dtype: {arr.dtype}')
    print(f'  finite ratio: {float(finite_mask.mean()):.6f}')
    print(f'  valid (>0 & finite) ratio: {float(valid_mask.mean()):.6f}')
    if valid_mask.any():
        vals = arr[valid_mask]
        print('  stats (valid pixels):')
        print(f'    min={float(vals.min()):.6f} max={float(vals.max()):.6f} mean={float(vals.mean()):.6f} std={float(vals.std()):.6f}')
    else:
        print('  stats (valid pixels): none')

    flat = arr.ravel()
    n = flat.size
    if args.limit and args.limit > 0:
        k = min(args.limit, n)
        print(f'  first {k} values:')
        print(flat[:k])
    else:
        print('  all values:')
        print(flat)

    if args.save:
        fmt, out = args.save
        out_path = Path(out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if fmt.lower() == 'npy':
            np.save(out_path, arr)
            print(f'[DONE] saved array to {out_path} (npy)')
        elif fmt.lower() == 'txt':
            np.savetxt(out_path, arr, fmt='%.6f')
            print(f'[DONE] saved array to {out_path} (txt)')
        else:
            raise ValueError("--save fmt must be 'npy' or 'txt'")


if __name__ == '__main__':
    main()

"""
python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/pfm_dump.py \
  --pfm /root/autodl-tmp/Sceneflow/driving_disparity/disparity/15mm_focallength/scene_backwards/fast/left/0001.pfm
"""