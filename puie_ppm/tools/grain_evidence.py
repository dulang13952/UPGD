"""量化"插件引入颗粒噪声"的证据，输出 markdown 表格。

指标：高频分量强度 = std(灰度 - 高斯模糊(灰度, sigma=2))，单位是 0-255 灰度级。
值越大说明图像里"像素级抖动/颗粒"越强。同一条件的图放在一起比较才有意义。

用法：
  python tools/grain_evidence.py --data data/PUIE_test3/test \
      --base results/test3_mc/base \
      --groups "合成集=results/test3_mc/synth_full,results/test3_mc/synth_nopepm" \
               "Tank2=results/test3_mc/tank_full,results/test3_mc/tank_nopepm" \
               "实拍=results/test3_mc/real_full,results/test3_mc/real_nopepm" \
      --ckpt weights/synth_full/model_best.pth --out results/grain_evidence.md
"""
import argparse
import os
import sys
import types

import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from PUIENet_MC import mynet  # noqa: E402


def hf(img_bgr):
    """高频分量强度（0-255 灰度级）"""
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return float((g - cv2.GaussianBlur(g, (0, 0), 2)).std())


def to_t(img_bgr, device):
    x = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None]
    return torch.from_numpy(x).float().to(device) / 255.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="weights/synth_full/model_best.pth")
    ap.add_argument("--data", default="data/PUIE_test3/test", help="实拍测试集目录")
    ap.add_argument("--base", default="results/test3_mc/base", help="原始 PUIE 输出目录")
    ap.add_argument("--groups", nargs="+",
                    default=["合成集=results/test3_mc/synth_full,results/test3_mc/synth_nopepm",
                             "Tank2=results/test3_mc/tank_full,results/test3_mc/tank_nopepm",
                             "实拍=results/test3_mc/real_full,results/test3_mc/real_nopepm"],
                    help='"名称=带插件目录,关插件目录"')
    ap.add_argument("--synth-image", default="data/PUIE_synth/test/image/synth_50_0000_wType0.png")
    ap.add_argument("--out", default="results/grain_evidence.md")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    lines = []
    add = lines.append
    groups = []
    for g in args.groups:
        name, dirs = g.split("=", 1)
        on, off = dirs.split(",")
        groups.append((name, on, off))

    names = sorted(os.listdir(os.path.join(args.data, "image")))

    def m(path, n):
        p = os.path.join(path, n)
        return hf(cv2.imread(p)) if os.path.exists(p) else float("nan")

    # ---------- 表 1：各组均值 ----------
    add("### 表 1  高频分量强度均值（11 张实拍物体，0–255 灰度级，越大越颗粒）\n")
    cols = ["输入", "原始PUIE（无插件）"]
    for name, on, off in groups:
        cols += [f"{name}·关插件", f"{name}·**+插件**"]
    cols.append("GT")
    add("| 配置 | " + " | ".join(cols) + " |")
    add("|---" * (len(cols) + 1) + "|")
    vals_in = np.array([hf(cv2.imread(os.path.join(args.data, "image", n))) for n in names])
    vals_gt = np.array([hf(cv2.imread(os.path.join(args.data, "label", "O", n))) for n in names])
    vals_base = np.array([m(args.base, n) for n in names])
    cells = [f"{vals_in.mean():.2f}", f"{vals_base.mean():.2f}"]
    for name, on, off in groups:
        v_on = np.array([m(on, n) for n in names])
        v_off = np.array([m(off, n) for n in names])
        cells += [f"{v_off.mean():.2f}", f"**{v_on.mean():.2f}** ({v_on.mean()/v_off.mean():.2f}x)"]
    cells.append(f"{vals_gt.mean():.2f}")
    add("| 均值 | " + " | ".join(cells) + " |")
    add("")

    # ---------- 表 2：逐图明细 ----------
    add("### 表 2  逐图明细（高频分量强度）\n")
    hdr = ["输入", "原始PUIE"]
    for name, on, off in groups:
        hdr += [f"{name}·关插件", f"{name}·+插件"]
    hdr.append("GT")
    add("| 样本 | " + " | ".join(hdr) + " |")
    add("|---" * (len(hdr) + 1) + "|")
    for n in names:
        row = [f"{hf(cv2.imread(os.path.join(args.data, 'image', n))):.2f}", f"{m(args.base, n):.2f}"]
        for name, on, off in groups:
            row += [f"{m(off, n):.2f}", f"**{m(on, n):.2f}**"]
        row.append(f"{hf(cv2.imread(os.path.join(args.data, 'label', 'O', n))):.2f}")
        add("| " + n.replace(".png", "") + " | " + " | ".join(row) + " |")
    add("")

    # ---------- 表 3：暗背景局部区域 ----------
    y, x0, s = 60, 380, 260
    add(f"### 表 3  暗背景局部区域（大红门_3.8ml，裁剪 y={y},x={x0},尺寸 {s}）\n")
    add("| 配置 | 均值 | 标准差 | 高频分量强度 |")
    add("|---|---|---|---|")
    crops = [("输入", os.path.join(args.data, "image", "大红门_3.8ml.png"))]
    crops.append(("原始PUIE", os.path.join(args.base, "大红门_3.8ml.png")))
    for name, on, off in groups:
        crops.append((f"{name}·关插件", os.path.join(off, "大红门_3.8ml.png")))
        crops.append((f"{name}·+插件", os.path.join(on, "大红门_3.8ml.png")))
    crops.append(("GT", os.path.join(args.data, "label", "O", "大红门_3.8ml.png")))
    for tag, p in crops:
        c = cv2.imread(p)[y:y + s, x0:x0 + s] if os.path.exists(p) else None
        if c is None:
            continue
        g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY).astype(np.float32)
        add(f"| {tag} | {g.mean():.1f} | {g.std():.1f} | {hf(c):.2f} |")
    add("")

    # ---------- 表 4：训练路径 vs 推理路径 ----------
    device = torch.device(args.device)
    opt = types.SimpleNamespace(device=args.device, use_ppm=True, sample_mode="mp")
    model = mynet(opt)
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu", weights_only=True))
    model.eval()

    base = os.path.splitext(args.synth_image)[0]
    img = cv2.imread(args.synth_image)
    aop = cv2.imread(base.replace("/image/", "/polar/AOP/") + ".png")
    dop = cv2.imread(base.replace("/image/", "/polar/DOP/") + ".png")
    gt = cv2.imread(base.replace("/image/", "/label/O/") + ".png")
    x, a, p, y = (to_t(v, device) for v in (img, aop, dop, gt))

    def run(training, use_ppm):
        model.decoder.use_ppm = use_ppm
        with torch.no_grad():
            if training:
                torch.manual_seed(0)
                out, *_ = model.decoder.forward(x, y, a, p, training=True)
            else:
                out = model.decoder.forward(x, x, a, p, training=False)
        model.decoder.use_ppm = True
        return (out.clamp(0, 1).cpu().numpy()[0].transpose(1, 2, 0) * 255).astype(np.uint8)

    rows = [("作者原始训练分支（带插件）", hf(run(True, True))),
            ("推理分支（带插件）", hf(run(False, True))),
            ("推理分支（关插件）", hf(run(False, False))),
            ("GT", hf(gt)),
            ("输入", hf(img))]
    add("### 表 4  同一张图、同一份权重：训练分支 vs 推理分支（合成图 "
        + os.path.basename(args.synth_image) + "）\n")
    add("| 路径 | 高频分量强度 |")
    add("|---|---|")
    for k, v in rows:
        add(f"| {k} | {v:.2f} |")
    add("")

    # ---------- 表 5：不同输入分辨率 ----------
    add("### 表 5  不同输入分辨率下（实拍 大红门_3.8ml，合成集微调+插件）\n")
    add("| 输入尺寸 | 高频分量强度 | 已饱和/全黑像素占比 |")
    add("|---|---|---|")
    n0 = names[0]
    i0 = cv2.imread(os.path.join(args.data, "image", n0))
    a0 = cv2.imread(os.path.join(args.data, "polar", "AOP", n0))
    p0 = cv2.imread(os.path.join(args.data, "polar", "DOP", n0))
    for size in [None, 512, 256]:
        if size:
            ims = [cv2.resize(v, (size, size)) for v in (i0, a0, p0)]
        else:
            ims = [i0, a0, p0]
        x2, a2, p2 = (to_t(v, device) for v in ims)
        with torch.no_grad():
            out = model.decoder.forward(x2, x2, a2, p2, training=False)
        o8 = (out.clamp(0, 1).cpu().numpy()[0].transpose(1, 2, 0) * 255).astype(np.uint8)
        g = cv2.cvtColor(o8, cv2.COLOR_RGB2GRAY)
        sat = float(((g < 3) | (g > 252)).mean()) * 100
        tag = "原始 " + "x".join(map(str, i0.shape[:2])) if not size else f"{size}x{size}"
        add(f"| {tag} | {hf(o8):.2f} | {sat:.2f}% |")
    add("")

    # ---------- 表 6：三个训练集本身的颗粒程度 ----------
    add("### 表 6  三个训练集自身的颗粒程度（各随机抽 25 张，训练集 train 划分）\n")
    add("| 训练集 | 输入高频 | GT高频 | GT−输入 |")
    add("|---|---|---|---|")
    rng = np.random.RandomState(0)
    for name, d in [("合成集", "data/PUIE_synth/train"),
                    ("Tank2", "data/PUIE_tank/train"),
                    ("实拍", "data/PUIE_real/train")]:
        if not os.path.isdir(d):
            add(f"| {name} | - | - | - |")
            continue
        nn = sorted(os.listdir(os.path.join(d, "image")))
        sub = [nn[i] for i in rng.choice(len(nn), min(25, len(nn)), replace=False)]
        a = np.mean([hf(cv2.imread(os.path.join(d, "image", n))) for n in sub])
        b = np.mean([hf(cv2.imread(os.path.join(d, "label", "O", n))) for n in sub])
        add(f"| {name} | {a:.2f} | {b:.2f} | {b-a:.2f} |")
    add("")

    text = "\n".join(lines)
    print(text)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(f"\n[已保存] {args.out}")


if __name__ == "__main__":
    main()
