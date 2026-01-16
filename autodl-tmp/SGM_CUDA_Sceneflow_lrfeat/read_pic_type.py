import cv2, numpy as np, sys
path = "/root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/tools/disp/disp_left/1.png"  # 换成你的文件
img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
print("dtype:", img.dtype)
print("shape:", img.shape)
print("min/max:", float(img.min()), float(img.max()))
# 如果是 disp*256 的 uint16，dtype 会是 uint16，数值通常在 0~(max_disp*256)