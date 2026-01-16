#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Convert a PFM (Pf) disparity/depth map to an 8-bit grayscale PNG.

- Normalizes float32 values to [0, 255] using vmin/vmax (default vmin=0, vmax from percentile).
- By default ignores nonpositive/invalid values when estimating vmax; those pixels become black.
"""
from __future__ import annotations
from pathlib import Path
import argparse
import numpy as np
import cv2
from pfm_vis import read_pfm


def to_gray(
    arr: np.ndarray,
    vmin: float | None = None,
    vmax: float | None = None,
    vmax_percentile: float | None = 99.0,
    ignore_nonpositive: bool = True,
) -> np.ndarray:
    assert arr.dtype == np.float32
    finite = np.isfinite(arr)
    valid = finite.copy()
    if ignore_nonpositive:
        valid &= arr > 0

    if vmin is None:
        vmin = 0.0
    if vmax is None:
        if vmax_percentile is not None and np.any(valid):
            vmax = float(np.percentile(arr[valid], vmax_percentile))
        else:
            vmax = float(np.nanmax(arr if np.any(valid) else np.where(finite, arr, np.nan)))
    if vmax <= vmin:
        vmax = vmin + 1e-6

    norm = (arr - vmin) / (vmax - vmin)
    norm = np.clip(norm, 0.0, 1.0)
    gray = (norm * 255.0 + 0.5).astype(np.uint8)

    # invalid pixels to black
    if ignore_nonpositive:
        mask = ~valid
    else:
        mask = ~finite
    gray[mask] = 0
    return gray


def main() -> None:
    ap = argparse.ArgumentParser(description='Convert PFM (Pf) to 8-bit grayscale PNG')
    ap.add_argument('--pfm', required=True, help='输入 PFM 文件路径 (Pf)')
    ap.add_argument('--out', default=None, help='输出 PNG 路径，默认与 PFM 同名加 _gray.png')
    ap.add_argument('--vmin', type=float, default=None, help='最小显示值，默认 0')
    ap.add_argument('--vmax', type=float, default=None, help='最大显示值，如未给则按百分位估计')
    ap.add_argument('--vmax-percentile', type=float, default=99.0, help='估计 vmax 的百分位，默认 99.0；设 None 可禁用')
    ap.add_argument('--no-ignore-nonpositive', action='store_true', help='不忽略非正/无效像素参与范围估计且保留灰度')
    args = ap.parse_args()

    pfm_path = Path(args.pfm)
    if not pfm_path.exists():
        raise FileNotFoundError(f'not found: {pfm_path}')

    if args.out:
        out_raw = Path(args.out)
        if out_raw.exists() and out_raw.is_dir():
            out_path = out_raw / (pfm_path.stem + '_gray.png')
        elif out_raw.suffix == '':
            out_path = out_raw.with_suffix('.png')
        else:
            out_path = out_raw
    else:
        out_path = pfm_path.with_name(pfm_path.stem + '_gray.png')
    out_path.parent.mkdir(parents=True, exist_ok=True)

    arr = read_pfm(pfm_path)
    gray = to_gray(
        arr,
        vmin=args.vmin,
        vmax=args.vmax,
        vmax_percentile=args.vmax_percentile,
        ignore_nonpositive=not args.no_ignore_nonpositive,
    )
    cv2.imwrite(str(out_path), gray)
    print(f'[DONE] saved: {out_path}')


if __name__ == '__main__':
    main()
