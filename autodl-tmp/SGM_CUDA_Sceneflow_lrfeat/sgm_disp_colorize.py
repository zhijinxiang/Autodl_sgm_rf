#!/usr/bin/env python3
"""
Colorize disparity maps using the INFERNO colormap.

Typical usage (input are uint16 disparity * 256 from sgm_pred_create.py):
  python sgm_disp_colorize.py \
    --input /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/tools/right/pfm/disp_left \
    --output /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/tools/right/pfm/disp_left_inferno

By default the script divides uint16 disparities by 256 to get pixel units
before normalization, because sgm_pred_create.py saves disp*256.
"""
import argparse
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import matplotlib


SUPPORTED_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def load_disparity(path: Path, divide_by_256: bool = True) -> np.ndarray:
    """Load disparity as float32. If divide_by_256, convert from fixed-point uint16."""
    disp = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if disp is None:
        raise ValueError(f"Failed to read {path}")
    disp = disp.astype(np.float32)
    # sgm_pred_create.py writes disparity*256 as uint16; divide back to pixel units
    if divide_by_256:
        disp /= 256.0
    return disp


def normalize_disp(disp: np.ndarray, max_disp: Optional[float]) -> tuple[np.ndarray, float]:
    """Normalize disparity to [0,1]; auto-derives max_disp if not provided."""
    valid_mask = disp > 0
    if max_disp is None:
        if not valid_mask.any():
            return np.zeros_like(disp, dtype=np.float32), 1.0
        max_disp = float(disp[valid_mask].max())
        if max_disp <= 0:
            max_disp = 1.0
    # Clip to avoid overshoot when disparity exceeds max_disp
    norm = np.clip(disp / max_disp, 0.0, 1.0).astype(np.float32)
    return norm, max_disp


def apply_inferno(norm: np.ndarray) -> np.ndarray:
    """Map normalized disparity to inferno RGB uint8, then BGR for OpenCV saving."""
    # Use modern Matplotlib colormap API to avoid deprecation warnings
    cmap = matplotlib.colormaps.get_cmap("inferno")
    rgb = cmap(norm)[..., :3]  # float in [0,1]
    rgb_uint8 = (rgb * 255.0 + 0.5).astype(np.uint8)
    bgr_uint8 = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2BGR)
    return bgr_uint8


def process_dir(in_dir: Path, out_dir: Path, max_disp: Optional[float], divide_by_256: bool):
    out_dir.mkdir(parents=True, exist_ok=True)
    imgs = sorted(p for p in in_dir.iterdir() if p.suffix.lower() in SUPPORTED_EXTS)
    if not imgs:
        raise ValueError(f"No disparity images found in {in_dir}")

    for idx, path in enumerate(imgs, 1):
        # Per-image pipeline: load -> normalize -> colorize -> save
        disp = load_disparity(path, divide_by_256=divide_by_256)
        norm, used_max = normalize_disp(disp, max_disp)
        colored = apply_inferno(norm)
        out_path = out_dir / f"{path.stem}_inferno.png"
        cv2.imwrite(str(out_path), colored)
        if idx % 20 == 0:
            print(f"[INFO] processed {idx}/{len(imgs)} (max_disp={used_max:.3f})", end="\r")
    print(f"\n[DONE] saved {len(imgs)} colored maps to {out_dir}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Colorize disparity maps with inferno colormap")
    ap.add_argument("--input", required=True, help="Input disparity directory")
    ap.add_argument("--output", required=True, help="Output directory for colored PNGs")
    ap.add_argument("--max-disp", type=float, default=None, help="Max disparity for normalization; auto if omitted")
    ap.add_argument("--no-divide-256", action="store_true", help="Skip dividing by 256 (use if input already in pixels)")
    return ap.parse_args()


def main():
    args = parse_args()
    in_dir = Path(args.input)
    out_dir = Path(args.output)
    divide_by_256 = not args.no_divide_256
    process_dir(in_dir, out_dir, args.max_disp, divide_by_256)


if __name__ == "__main__":
    main()

# #!/usr/bin/env python3
# """
# Colorize disparity maps using the INFERNO colormap.

# Typical usage:
#   python sgm_disp_colorize.py \
#     --input ./disp_pfm \
#     --output ./disp_color \
#     --max-disp 192
# """
# import argparse
# from pathlib import Path
# from typing import Optional

# import cv2
# import numpy as np
# from matplotlib import cm

# SUPPORTED_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".pfm"} # 增加了 .pfm 支持

# def load_disparity(path: Path, divide_by_256: bool = True) -> np.ndarray:
#     """Load disparity as float32. Handles PNG (uint16) and PFM."""
#     if path.suffix.lower() == '.pfm':
#         # PFM 读取逻辑简写
#         with open(path, 'rb') as f:
#             header = f.readline().decode().strip()
#             dim_match = f.readline().decode().strip()
#             width, height = map(int, dim_match.split())
#             scale = float(f.readline().decode().strip())
#             data = np.fromfile(f, '<f4' if scale < 0 else '>f4')
#         return np.flipud(data.reshape((height, width)))
    
#     # 普通图片读取
#     disp = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
#     if disp is None:
#         raise ValueError(f"Failed to read {path}")
#     disp = disp.astype(np.float32)
#     if divide_by_256:
#         disp /= 256.0
#     return disp


# def normalize_disp(disp: np.ndarray, max_disp: Optional[float]) -> tuple[np.ndarray, float]:
#     """Normalize disparity to [0,1]."""
#     # 过滤掉无效值（<=0）
#     valid_mask = disp > 0
    
#     if max_disp is None:
#         # 自动模式：使用当前图片的最大值
#         if not valid_mask.any():
#             return np.zeros_like(disp, dtype=np.float32), 1.0
#         used_max = float(disp[valid_mask].max())
#     else:
#         # 手动模式：使用用户指定的值
#         used_max = max_disp

#     # 防止除以 0 或负数
#     if used_max <= 0:
#         used_max = 1.0

#     # 归一化并截断到 [0, 1]
#     # 这样大于 max_disp 的值会变成 1 (最亮色)，而不是报错
#     norm = np.clip(disp / used_max, 0.0, 1.0).astype(np.float32)
    
#     # 将原本 <= 0 的背景部分强制设为 0 (黑色)
#     # 虽然 clip 0.0 已经处理了负数，但这里确保背景纯黑
#     norm[~valid_mask] = 0.0
    
#     return norm, used_max


# def apply_inferno(norm: np.ndarray) -> np.ndarray:
#     """Map normalized disparity to inferno RGB uint8."""
#     # cm.inferno 接受 [0,1]，返回 RGBA
#     rgb = cm.get_cmap("inferno")(norm)[..., :3] 
    
#     # 转换为 BGR (OpenCV 格式) 并转 uint8
#     bgr = (rgb[..., ::-1] * 255.0 + 0.5).astype(np.uint8)
#     return bgr


# def process_dir(in_dir: Path, out_dir: Path, max_disp: Optional[float], divide_by_256: bool):
#     out_dir.mkdir(parents=True, exist_ok=True)
    
#     # 搜索图片
#     imgs = sorted(p for p in in_dir.iterdir() if p.suffix.lower() in SUPPORTED_EXTS)
#     if not imgs:
#         print(f"[WARN] No disparity images found in {in_dir}")
#         return

#     print(f"[INFO] Processing {len(imgs)} images...")
#     print(f"[INFO] Mode: {'Manual Max Disp = ' + str(max_disp) if max_disp else 'Auto Max Disp (Per Image)'}")

#     for idx, path in enumerate(imgs, 1):
#         # 1. 读取
#         # 如果是 PFM，不需要除以 256；如果是 PNG且没关除法，则除以 256
#         is_pfm = path.suffix.lower() == '.pfm'
#         should_divide = False if is_pfm else divide_by_256
        
#         disp = load_disparity(path, divide_by_256=should_divide)
        
#         # 2. 归一化
#         norm, used_max = normalize_disp(disp, max_disp)
        
#         # 3. 上色
#         colored = apply_inferno(norm)
        
#         # 4. 保存
#         out_path = out_dir / f"{path.stem}_inferno.png"
#         cv2.imwrite(str(out_path), colored)
        
#         if idx % 10 == 0:
#             print(f"  Processed {idx}/{len(imgs)} | Last Max: {used_max:.1f}", end="\r")

#     print(f"\n[DONE] Saved to {out_dir}")


# def parse_args() -> argparse.Namespace:
#     ap = argparse.ArgumentParser(description="Colorize disparity maps (Inferno)")
#     ap.add_argument("--input", required=True, help="Input directory")
#     ap.add_argument("--output", required=True, help="Output directory")
    
#     # 这里就是你要的功能，已经存在了
#     ap.add_argument("--max-disp", type=float, default=None, 
#                     help="Fix max disparity for consistent visualization (e.g. 192). If omitted, auto-scales per image.")
    
#     ap.add_argument("--no-divide-256", action="store_true", 
#                     help="Use this if input PNG is ALREADY in pixels (not uint16 fixed-point).")
#     return ap.parse_args()


# def main():
#     args = parse_args()
#     process_dir(
#         Path(args.input), 
#         Path(args.output), 
#         args.max_disp, 
#         not args.no_divide_256
#     )


# if __name__ == "__main__":
#     main()

"""
python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/sgm_disp_colorize.py \
  --input /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/tools/disp/disp_left \
  --output /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/tools/disp/disp_left_inferno \
  --max-disp 256
"""