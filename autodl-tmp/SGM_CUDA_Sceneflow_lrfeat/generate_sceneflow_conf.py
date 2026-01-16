#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LR 特征管线版 generate_sceneflow_confidence.py
=============================================

说明：本脚本与原版相同，只需要左视差生成置信度 (GT PFM)。右视差仅用于后续训练特征，不参与置信度计算。
保持接口一致，输出仍为 conf_u8 与 conf_vis 以及统计 JSON。
"""
from pathlib import Path
import argparse
import json
import numpy as np
import cv2
from tqdm import tqdm

# ---- PFM 读取 ----
def read_pfm(pfm_path: Path) -> np.ndarray:
    # 读取灰度 PFM，返回 float32 数组（H,W）
    with open(pfm_path, 'rb') as f:
        header = f.readline().decode('ascii').rstrip()
        if header != 'Pf':
            raise ValueError('仅支持灰度 Pf')
        w_s, h_s = f.readline().decode('ascii').strip().split()
        w, h = int(w_s), int(h_s)
        scale = float(f.readline().decode('ascii').strip())
        endian = '<' if scale < 0 else '>'
        data = f.read(w*h*4)
        arr = np.frombuffer(data, dtype=endian+'f4').reshape(h, w)
        return np.flipud(arr).astype(np.float32)

# ---- 路径映射 ----

def guess_pfm_path(pred_path: Path, pred_root: Path, pfm_root: Path) -> Path | None:
    # 根据预测路径推测对应 GT PFM 位置，支持多种常见目录/命名映射
    try:
        rel = pred_path.relative_to(pred_root)
    except Exception:
        rel = Path(pred_path.name)
    parts = list(rel.parts)
    stem = pred_path.stem
    # disp_pred -> disparity
    if 'disp_pred' in parts:
        parts1 = [p if p != 'disp_pred' else 'disparity' for p in parts]
        parts1[-1] = stem + '.pfm'
        cand = pfm_root.joinpath(*parts1)
        if cand.exists():
            return cand
    # frames_*pass -> disparity
    for i,p in enumerate(parts):
        if p.startswith('frames_') and p.endswith('pass'):
            parts2 = parts.copy(); parts2[i] = 'disparity'; parts2[-1] = stem + '.pfm'
            cand = pfm_root.joinpath(*parts2)
            if cand.exists():
                return cand
    # same relative
    parts3 = parts.copy(); parts3[-1] = stem + '.pfm'
    cand = pfm_root.joinpath(*parts3)
    if cand.exists():
        return cand
    # filename search
    for c in pfm_root.rglob(stem + '.pfm'):
        return c
    return None

# ---- 置信度 ----

def compute_confidence(pred_f: np.ndarray, gt_f: np.ndarray, tau: float) -> np.ndarray:
    # 置信度 = exp(-|pred-gt|/tau)，无效 gt 置 0
    invalid = (gt_f <= 0) | ~np.isfinite(gt_f)
    err = np.abs(pred_f - gt_f)
    conf = np.zeros_like(pred_f, dtype=np.float32)
    mask = ~invalid
    conf[mask] = np.exp(-err[mask] / tau)
    return conf


def save_conf(conf_f: np.ndarray, out_u8: Path, out_vis: Path | None, overwrite: bool):
    # 保存置信度为 u8 图，并可选保存伪彩可视化
    if out_u8.exists() and not overwrite:
        return
    out_u8.parent.mkdir(parents=True, exist_ok=True)
    u8 = np.uint8(np.clip(conf_f * 255.0, 0, 255))
    cv2.imwrite(str(out_u8), u8)
    if out_vis is not None:
        if overwrite or (not out_vis.exists()):
            out_vis.parent.mkdir(parents=True, exist_ok=True)
            vis = cv2.applyColorMap(u8, cv2.COLORMAP_INFERNO)
            cv2.imwrite(str(out_vis), vis)

# ---- 主入口 ----

def main():
    # 遍历预测视差，匹配 GT PFM，计算置信度并保存统计
    ap = argparse.ArgumentParser(description='SceneFlow confidence generation (left disp only)')
    ap.add_argument('--pred-root', required=True)
    ap.add_argument('--pfm-root', required=True)
    ap.add_argument('--pred-pattern', default='**/*.png')
    ap.add_argument('--out-root', required=True)
    ap.add_argument('--tau', type=float, default=3.0)
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--stats-json', default=None)
    args = ap.parse_args()

    pred_root = Path(args.pred_root)
    pfm_root = Path(args.pfm_root)
    out_root = Path(args.out_root)
    out_u8_root = out_root / 'conf_u8'
    out_vis_root = out_root / 'conf_vis'
    out_u8_root.mkdir(parents=True, exist_ok=True)
    out_vis_root.mkdir(parents=True, exist_ok=True)

    preds = sorted([p for p in pred_root.glob(args.pred_pattern) if p.is_file()])
    if not preds:
        print('[WARN] 未找到预测视差 PNG')
        return

    processed = missing = mismatch = 0
    err_vals = []; conf_vals = []; miss_files = []; mismatch_files = []; errors = []

    for p in tqdm(preds, desc='Conf'):
        pfm = guess_pfm_path(p, pred_root, pfm_root)
        if pfm is None or not pfm.exists():
            missing += 1; miss_files.append(p.name); continue
        img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if img is None:
            errors.append({'file':str(p),'err':'read_failed'}); continue
        pred_f = img.astype(np.float32)/256.0
        try:
            gt_f = read_pfm(pfm)
        except Exception as e:
            errors.append({'file':str(pfm),'err':f'pfm_read_failed:{e}'}); continue
        if pred_f.shape != gt_f.shape:
            mismatch += 1; mismatch_files.append(p.name); continue
        conf_f = compute_confidence(pred_f, gt_f, args.tau)
        valid = (gt_f>0)&np.isfinite(gt_f)
        if np.any(valid):
            err_vals.append(np.abs(pred_f[valid]-gt_f[valid]))
            conf_vals.append(conf_f[valid])
        out_u8 = out_u8_root / p.name
        out_vis = out_vis_root / (p.stem + '_vis.png')
        save_conf(conf_f, out_u8, out_vis, args.overwrite)
        processed += 1

    if err_vals and conf_vals:
        all_err = np.concatenate(err_vals); all_conf = np.concatenate(conf_vals)
        stats = {
            'files_total': len(preds), 'files_processed': processed,
            'missing_gt': missing, 'size_mismatch': mismatch,
            'tau': args.tau,
            'error_mean': float(all_err.mean()), 'error_std': float(all_err.std()),
            'conf_mean': float(all_conf.mean()), 'conf_std': float(all_conf.std())
        }
    else:
        stats = {
            'files_total': len(preds), 'files_processed': processed,
            'missing_gt': missing, 'size_mismatch': mismatch,
            'tau': args.tau,
            'error_mean': None, 'error_std': None,
            'conf_mean': None, 'conf_std': None
        }
    stats_path = Path(args.stats_json) if args.stats_json else (out_root / 'stats.json')
    with open(stats_path,'w',encoding='utf-8') as f: json.dump(stats,f,ensure_ascii=False,indent=2)

    if miss_files:
        with open(out_root/'missing_gt.txt','w',encoding='utf-8') as f: f.write('\n'.join(miss_files))
    if mismatch_files:
        with open(out_root/'size_mismatch.txt','w',encoding='utf-8') as f: f.write('\n'.join(mismatch_files))
    if errors:
        with open(out_root/'errors.json','w',encoding='utf-8') as f: json.dump(errors,f,ensure_ascii=False,indent=2)
    print(f"[DONE] processed={processed}/{len(preds)} missing={missing} mismatch={mismatch}")

if __name__ == '__main__':
    main()

"""
python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/generate_sceneflow_conf.py \
  --pred-root /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/drving_111_lr/disp_left \
  --pfm-root  /root/autodl-tmp/Sceneflow/driving_disparity/disparity/15mm_focallength/scene_backwards/fast/left \
  --pred-pattern "**/*.png" \
  --out-root /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/drving_111_lr/conf_results \
  --tau 3.0 \
  --overwrite
# 输出: /path/to/conf_out/conf_u8 与 conf_vis

python /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/generate_sceneflow_conf.py \
  --pred-root /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/flyingthings_0049_0006_features/disp/disp_left \
  --pfm-root  /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/flyingthings_0049_0006_features/gt \
  --pred-pattern "**/*.png" \
  --out-root /root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/flyingthings_0049_0006_features/conf\
  --tau 5.0 \
  --overwrite
"""