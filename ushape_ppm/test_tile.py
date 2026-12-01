# -*- coding: utf-8 -*-
"""
分块(tile)推理脚本：不重训，把大图切成 256x256 小块，逐块用原生 256 网络推理后拼回原尺寸。

原理：
    预训练 Generator 只在 256x256（bottleneck 16x16）下训练过，因此每块都用 256x256 输入，
    模型处于“见过的分布”内，整张大图每处都能保持模型原生清晰度。

用法：
    1. 把下面的 CONFIG 路径改成你机器上的实际路径；
    2. 在项目根目录运行：  python test_tile.py
"""
import os

import cv2
import numpy as np
import torch

from net.Ushape_Trans import Generator
from net.utils import batch_PSNR
import pytorch_ssim


# ====================== 请修改这里 ======================
CONFIG = {
    # 三通道 RGB 输入目录
    "rgb_dir": r"/home/zhang/downloads/ushape_ppm/Processed_TestSet/4.6ml/test_rgb",
    # AOP 目录（与 RGB 同名，如 1.png）
    "aop_dir": r"/home/zhang/downloads/ushape_ppm/Processed_TestSet/4.6ml/AOP",
    # DOP 目录
    "dop_dir": r"/home/zhang/downloads/ushape_ppm/Processed_TestSet/4.6ml/DOP",
    # 可选：GT 目录，用于算 PSNR/SSIM；没有就填 None
    "gt_dir": r"/home/zhang/downloads/ushape_ppm/Processed_TestSet/4.6ml/test_gt",
    # 生成器权重 .pth
    "weight_path": r"/home/zhang/downloads/ushape_ppm/save_models/ushape_ppm/generator_20.pth",
    # 输出目录
    "out_dir": r"./output_results/tile/4.6ml",
    # 每块尺寸（保持 256，别改）
    "tile": 256,
    # 相邻块重叠像素（越大拼缝越淡，越慢；建议 64 或 128）
    "overlap": 64,
    # 设备，无 GPU 时自动退回 CPU
    "device": "cuda:0" if torch.cuda.is_available() else "cpu",
}
# ======================================================


def read_rgb(path):
    """读取彩色图 -> RGB float32, 值域 [0,1], 形状 (H, W, 3)。"""
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    assert img is not None, f"无法读取: {path}"
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img.astype(np.float32) / 255.0


def sorted_files(d):
    """按文件名里的数字排序，返回完整路径列表。"""
    if not d:
        return []
    names = sorted(os.listdir(d), key=lambda x: int(os.path.splitext(x)[0]))
    return [os.path.join(d, n) for n in names]


def reflect_pad(img, margin):
    """四周镜像填充 margin 像素，避免边界拼缝。"""
    return cv2.copyMakeBorder(
        img, margin, margin, margin, margin, cv2.BORDER_REFLECT_101
    )


def feather_mask(tile, overlap):
    """生成 (tile, tile) 的羽化权重：中间为 1，四周在 overlap 范围内渐变为 0。"""
    m = np.ones((tile, tile), dtype=np.float32)
    ramp = np.linspace(0.0, 1.0, overlap, dtype=np.float32)
    m[:overlap, :] *= ramp[:, None]
    m[-overlap:, :] *= ramp[::-1][:, None]
    m[:, :overlap] *= ramp[None, :]
    m[:, -overlap:] *= ramp[::-1][None, :]
    return m


def grid_steps(size, tile, stride):
    """返回能覆盖 size 的块起点列表。"""
    if size <= tile:
        return [0]
    starts = list(range(0, size - tile + 1, stride))
    # 保证最后一块贴住右/下边界，不留空隙
    if starts[-1] + tile < size:
        starts.append(size - tile)
    return starts


def tile_infer(generator, rgb, polar, device, tile, overlap):
    """
    rgb:  (H, W, 3) float32 [0,1]
    polar:(H, W, 6) float32 [0,1]，前 3 通道 AOP、后 3 通道 DOP
    返回: (H, W, 3) float32 [0,1]
    """
    stride = tile - overlap
    H, W = rgb.shape[:2]
    if H < tile or W < tile:
        raise ValueError(
            f"图像尺寸 {W}x{H} 小于 tile={tile}，本脚本面向大图分块推理；"
            f"请先用 cv2.resize 放大到至少 {tile}x{tile}"
        )

    # 四周多 pad 一块，保证边缘权重完整；min(..., H-1, W-1) 保证 reflect 合法
    margin = min(tile, H - 1, W - 1)

    rgb_p = reflect_pad(rgb, margin)
    polar_p = reflect_pad(polar, margin)
    H_p, W_p = rgb_p.shape[:2]

    # 转成 (1, C, H, W) 张量放到设备上
    rgb_t = torch.from_numpy(rgb_p.transpose(2, 0, 1))[None].to(device)
    polar_t = torch.from_numpy(polar_p.transpose(2, 0, 1))[None].to(device)

    mask = torch.from_numpy(feather_mask(tile, overlap))[None, None].to(device)

    acc = torch.zeros((1, 3, H_p, W_p), device=device)
    wsum = torch.zeros((1, 1, H_p, W_p), device=device)

    ys = grid_steps(H_p, tile, stride)
    xs = grid_steps(W_p, tile, stride)

    with torch.no_grad():
        for y in ys:
            for x in xs:
                rgb_tile = rgb_t[:, :, y:y + tile, x:x + tile]
                polar_tile = polar_t[:, :, y:y + tile, x:x + tile]
                fake, _ = generator(rgb_tile, polar_tile, device)
                out = torch.clamp(fake[3], 0.0, 1.0)

                acc[:, :, y:y + tile, x:x + tile] += out * mask
                wsum[:, :, y:y + tile, x:x + tile] += mask

    full = (acc / wsum.clamp_min(1e-6)).clamp(0.0, 1.0)
    full = full[0].permute(1, 2, 0).cpu().numpy()  # (H_p, W_p, 3)
    # 去掉四周 pad，回到原尺寸
    full = full[margin:margin + rgb.shape[0], margin:margin + rgb.shape[1]]
    return full.astype(np.float32)


def save_rgb(img, path):
    """img: (H, W, 3) float32 [0,1] -> 保存 PNG。"""
    u8 = (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    u8 = cv2.cvtColor(u8, cv2.COLOR_RGB2BGR)
    cv2.imwrite(path, u8)


def main():
    cfg = CONFIG
    device = torch.device(cfg["device"])
    os.makedirs(cfg["out_dir"], exist_ok=True)

    generator = Generator().to(device)
    state = torch.load(cfg["weight_path"], map_location=device)
    missing, unexpected = generator.load_state_dict(state, strict=False)
    if missing:
        print("missing keys:", missing)
    if unexpected:
        print("unexpected keys:", unexpected)
    generator.eval()

    rgb_files = sorted_files(cfg["rgb_dir"])
    aop_files = sorted_files(cfg["aop_dir"])
    dop_files = sorted_files(cfg["dop_dir"])
    gt_files = sorted_files(cfg["gt_dir"])
    assert len(rgb_files) == len(aop_files) == len(dop_files), "RGB/AOP/DOP 数量不一致"

    ssim = pytorch_ssim.SSIM()
    psnr_list, ssim_list = [], []

    for i, (rgb_path, aop_path, dop_path) in enumerate(zip(rgb_files, aop_files, dop_files)):
        name = os.path.splitext(os.path.basename(rgb_path))[0]

        rgb = read_rgb(rgb_path)
        aop = read_rgb(aop_path)
        dop = read_rgb(dop_path)
        assert rgb.shape[:2] == aop.shape[:2] == dop.shape[:2], f"{name}: RGB/AOP/DOP 尺寸不一致"

        # 前 3 通道 AOP，后 3 通道 DOP，与 Generator.forward 的切分方式一致
        polar = np.concatenate([aop, dop], axis=-1)

        out = tile_infer(generator, rgb, polar, device, cfg["tile"], cfg["overlap"])
        save_rgb(out, os.path.join(cfg["out_dir"], f"{name}.png"))
        print(f"[{i + 1}/{len(rgb_files)}] saved {name}.png  size={out.shape[:2][::-1]}")

        if gt_files:
            gt = read_rgb(gt_files[i])
            if gt.shape[:2] == out.shape[:2]:
                out_t = torch.from_numpy(out.transpose(2, 0, 1))[None].to(device)
                gt_t = torch.from_numpy(gt.transpose(2, 0, 1))[None].to(device)
                psnr_list.append(batch_PSNR(out_t, gt_t, 1.0))
                ssim_list.append(ssim(out_t, gt_t).item())

    if psnr_list:
        print(f"\navg PSNR: {np.mean(psnr_list):.4f}, avg SSIM: {np.mean(ssim_list):.4f}")


if __name__ == "__main__":
    main()
