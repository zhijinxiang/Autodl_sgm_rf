#!/usr/bin/env python3
"""
stereo_algorithm.py (精简版: 仅保留 CUDA SGM)
=============================================

目的:
  简化为只支持 CUDA SGM 立体匹配，移除原先的 cuda-bm 与 cpu-sgbm 回退逻辑，确保所有调用
  环境必须具备 OpenCV CUDA StereoSGM Python 绑定 (通常来自 opencv_contrib)。

特性:
  - algo 仅支持 "auto" 与 "cuda-sgm"；其中 "auto" 只尝试创建 CUDA SGM，不再回退。
  - num_disparities 补齐到 16 的倍数；block_size 强制为奇数且 ≥5。
  - 统一输出真实像素视差 float32 (若底层返回固定点 int16/int32 则除以 scale=16)。
  - 输入可为灰度或 BGR；若已是灰度不重复转换。

不再支持:
  - CUDA BM (块匹配)
  - CPU SGBM 回退

使用示例:
    algo = StereoAlgorithm(algo="auto", num_disparities=192, block_size=7,
                           cuda_available=hasattr(cv2,'cuda'))
    disp = algo.compute(left_img, right_img)

若 CUDA SGM 不可用:
    将抛出 RuntimeError，调用方需自行处理 (例如安装正确的 OpenCV 版本或降级管线)。

扩展留白:
    - 可根据需要重新引入 CPU 备份实现。
    - 增加更多 SGM 参数 (P1/P2/mode) 外部可配置化。
"""
from __future__ import annotations

import cv2
import numpy as np


class StereoAlgorithm:
    def __init__(self,
                 algo: str,
                 num_disparities: int,
                 block_size: int,
                 min_disp: int = 0,
                 cuda_available: bool = False):
        """构造仅支持 CUDA SGM 的立体匹配算法。

        参数:
          algo: "auto" 或 "cuda-sgm"；二者效果等价，"auto" 仅尝试创建 CUDA SGM。
          num_disparities: 最大视差搜索范围 (自动补齐 16 的倍数)。
          block_size: 匹配窗口大小 (奇数且 ≥5)。
          min_disp: 最小视差 (默认 0)。
          cuda_available: 外部检测 CUDA 可用性传入，若 False 直接报错。
        """
        if algo not in ("auto", "cuda-sgm"):
            raise ValueError(f"只支持 'auto' 与 'cuda-sgm'，收到: {algo}")
        if not cuda_available:
            raise RuntimeError("CUDA 不可用或缺少 cudastereo 绑定，无法创建 CUDA SGM。")

        self.algo_name = "cuda-sgm"
        self.impl = None
        self.gpu = True
        self.scale_disp = 16.0
        self.min_disp = min_disp
        self.num_disp = int(np.ceil(num_disparities / 16) * 16)
        self.block_size = max(5, block_size | 1)

        if not self._try_cuda_sgm():
            raise RuntimeError("创建 CUDA SGM 失败：请确认已安装带 cudastereo 的 OpenCV (opencv_contrib)。")

    def _try_cuda_sgm(self) -> bool:
        """尝试创建 CUDA SGM 实例。

        兼容不同 OpenCV 构建下的函数/类入口名称，按顺序尝试第一个可用的创建函数。
        返回 True 表示创建成功并设置相关属性；否则返回 False。
        """
        cuda_ns = getattr(cv2, 'cuda', None)
        candidates = []
        if cuda_ns is not None:
            candidates.extend([
                getattr(cuda_ns, 'StereoSGM_create', None),
                getattr(cuda_ns, 'createStereoSGM', None),
            ])
        candidates.extend([
            getattr(cv2, 'cuda_StereoSGM_create', None),
            getattr(cv2, 'cuda_createStereoSGM', None),
            getattr(cv2, 'cuda_StereoSGM', None),  # might be a class; call .create if present
        ])
        create_fn = None  # 实际选择的创建函数（可能是函数或类工厂）
        for c in candidates:
            if c is not None:
                create_fn = c
                break
        if create_fn is None:
            return False
        try:
            mode = None  # 部分版本支持 StereoSGM_MODE_HH4 等模式选择
            try:
                mode = getattr(cuda_ns, 'StereoSGM_MODE_HH4') if cuda_ns is not None else None
            except Exception:
                mode = None
            created = None
            try:
                # 新版可能只需要 (minDisp, numDisp)
                created = create_fn(self.min_disp, self.num_disp)
            except TypeError:
                # 老版本或不同签名需要 P1/P2 + 可选模式
                P1 = 8 * 1 * self.block_size * self.block_size
                P2 = 32 * 1 * self.block_size * self.block_size
                if mode is not None:
                    created = create_fn(self.min_disp, self.num_disp, P1, P2, mode)
                else:
                    created = create_fn(self.min_disp, self.num_disp, P1, P2)
            if created is None and hasattr(create_fn, 'create'):
                # 如果返回的是类，可能需调用其 create 方法
                created = create_fn.create(self.min_disp, self.num_disp)
            self.impl = created
            self.algo_name = "cuda-sgm"
            self.gpu = True
            return True
        except Exception:
            self.impl = None
            return False

    # 已移除 _try_cuda_bm 与 _try_cpu_sgbm，仅保留 SGM 创建逻辑。

    def compute(self, left_bgr: np.ndarray, right_bgr: np.ndarray) -> np.ndarray:
        """执行视差计算。

        输入:
          left_bgr/right_bgr: 左右图像 (可为 BGR 3 通道或已经是灰度 2D/单通道)。
        输出:
          disp_f: float32 真实视差 (像素单位)，已根据内部 fixed-point scale 做转换。

        流程:
          1. 转灰度 (若已是灰度直接复用)。
          2. GPU: 上传到 GpuMat, 调用 impl.compute, 下载结果。
             CPU: 直接 impl.compute。
          3. 若返回整数类型 (int16/int32) 说明是固定点格式 -> 除以 scale_disp=16。
          4. 返回 float32 视差图。
        """
        if self.impl is None:
            raise RuntimeError("StereoAlgorithm not initialized")
        # 1) 灰度处理: 支持已经是灰度的输入（单通道）避免重复 cvtColor 报错
        if left_bgr.ndim == 2 or (left_bgr.ndim == 3 and left_bgr.shape[2] == 1):
            left_gray = left_bgr if left_bgr.ndim == 2 else left_bgr[:, :, 0]
        else:
            left_gray = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2GRAY)
        if right_bgr.ndim == 2 or (right_bgr.ndim == 3 and right_bgr.shape[2] == 1):
            right_gray = right_bgr if right_bgr.ndim == 2 else right_bgr[:, :, 0]
        else:
            right_gray = cv2.cvtColor(right_bgr, cv2.COLOR_BGR2GRAY)

        # 2) GPU / CPU 分支执行匹配
        if self.gpu:
            g_left = cv2.cuda_GpuMat()
            g_right = cv2.cuda_GpuMat()
            g_left.upload(left_gray)
            g_right.upload(right_gray)
            g_disp = self.impl.compute(g_left, g_right)
            disp = g_disp.download() if hasattr(g_disp, 'download') else g_disp
        else:
            disp = self.impl.compute(left_gray, right_gray)
        # 3) 固定点格式转换: int16/int32 -> float / scale_disp
        if disp.dtype in (np.int16, np.int32):
            disp_f = disp.astype(np.float32) / self.scale_disp
        else:
            disp_f = disp.astype(np.float32)
        # 4) 返回 float32 真实视差图
        return disp_f
