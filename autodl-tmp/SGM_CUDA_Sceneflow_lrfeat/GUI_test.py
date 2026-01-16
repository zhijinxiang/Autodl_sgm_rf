#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import cv2

def main():
    img_path = "/root/autodl-tmp/SGBM_Python/yojuh-wewwn-004.jpg"
    img = cv2.imread(img_path)
    if img is None:
        print(f"[ERR] 无法读取图片: {img_path}")
        return
    try:
        cv2.namedWindow("image", cv2.WINDOW_NORMAL)
        cv2.imshow("image", img)
        print("按任意键关闭窗口...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    except cv2.error as e:
        # 无 GUI 环境，改为保存到文件并提示路径
        out_path = "/root/autodl-tmp/SGM_CUDA_Sceneflow_lrfeat/test_view.png"
        ok = cv2.imwrite(out_path, img)
        if ok:
            print(f"[INFO] 环境无 GUI，已将图片保存为: {out_path}")
        else:
            print(f"[ERR] 保存失败: {out_path}")

if __name__ == "__main__":
    main()
