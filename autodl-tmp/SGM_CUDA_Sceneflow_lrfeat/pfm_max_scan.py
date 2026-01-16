#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
遍历目录中的 PFM 文件，读取并找出全局最大数值（可选忽略非正/无效）。

用法示例：
  python pfm_max_scan.py --root /path/to/Sceneflow/driving_disparity/disparity \
    --pattern "**/*.pfm" --ignore-nonpositive
"""
import argparse
from pathlib import Path
import numpy as np


def read_pfm(pfm_path: Path) -> np.ndarray:
    with open(pfm_path, 'rb') as f:
        header = f.readline().decode('ascii').strip()
        if header != 'Pf':
            raise ValueError(f'{pfm_path} 不是灰度 Pf')
        w_s, h_s = f.readline().decode('ascii').strip().split()
        w, h = int(w_s), int(h_s)
        scale = float(f.readline().decode('ascii').strip())
        endian = '<' if scale < 0 else '>'
        data = f.read(w * h * 4)
        arr = np.frombuffer(data, dtype=endian + 'f4').reshape(h, w)
        return np.flipud(arr).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description='Scan PFM files and report global max')
    ap.add_argument('--root', required=True, help='根目录，递归搜索 PFM')
    ap.add_argument('--pattern', default='**/*.pfm', help='glob 搜索模式，默认 **/*.pfm')
    ap.add_argument('--ignore-nonpositive', action='store_true', help='忽略 <=0 与非有限值')
    args = ap.parse_args()

    root = Path(args.root)
    if not root.exists():
        raise FileNotFoundError(f'not found: {root}')

    files = sorted([p for p in root.glob(args.pattern) if p.is_file()])
    if not files:
        print('[WARN] 未找到 PFM 文件')
        return

    global_max = None
    global_path = None

    for p in files:
        try:
            arr = read_pfm(p)
        except Exception as e:
            print(f'[WARN] 读取失败: {p} err={e}')
            continue
        if args.ignore_nonpositive:
            arr = arr.copy()
            arr[~np.isfinite(arr)] = np.nan
            arr[arr <= 0] = np.nan
            cur_max = np.nanmax(arr)
        else:
            cur_max = np.max(arr)
        if global_max is None or cur_max > global_max:
            global_max = float(cur_max)
            global_path = p

    if global_path is None:
        print('[WARN] 未得到有效最大值（可能全是非正/无效）')
        return

    print('[RESULT]')
    print(f'  max value = {global_max:.6f}')
    print(f'  file      = {global_path}')


if __name__ == '__main__':
    main()

"""
python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/pfm_max_scan.py \
  --root /root/autodl-tmp/Sceneflow/driving_disparity/disparity \
  --pattern "**/*.pfm" \
  --ignore-nonpositive

python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/pfm_max_scan.py \
  --root /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/flyingthings_0049_0006_features/gt \
  --pattern "**/*.pfm" \
  --ignore-nonpositive
"""