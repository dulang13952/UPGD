"""Full-reference metrics (PSNR / SSIM) between a result folder and a reference folder.

Usage:
    python tools/metrics.py --pred results/puie_ppm/mc --ref data/PUIE_self/test/label/O
"""
import argparse
import os

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr_fn
from skimage.metrics import structural_similarity as ssim_fn


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pred", required=True)
    p.add_argument("--ref", required=True)
    p.add_argument("--resize-to-ref", type=int, default=1)
    args = p.parse_args()

    names = sorted(f for f in os.listdir(args.pred) if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")))
    psnrs, ssims = [], []
    for name in names:
        ref_path = os.path.join(args.ref, name)
        if not os.path.exists(ref_path):
            print(f"  [skip] no reference for {name}")
            continue
        pred = cv2.imread(os.path.join(args.pred, name))
        ref = cv2.imread(ref_path)
        if args.resize_to_ref and pred.shape != ref.shape:
            pred = cv2.resize(pred, (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_CUBIC)
        psnrs.append(psnr_fn(ref, pred, data_range=255))
        ssims.append(ssim_fn(ref, pred, data_range=255, channel_axis=2))

    if not psnrs:
        raise SystemExit("no images compared")
    print(f"images: {len(psnrs)}")
    print(f"PSNR: {np.mean(psnrs):.4f} dB  (+/- {np.std(psnrs):.4f})")
    print(f"SSIM: {np.mean(ssims):.4f}       (+/- {np.std(ssims):.4f})")


if __name__ == "__main__":
    main()
