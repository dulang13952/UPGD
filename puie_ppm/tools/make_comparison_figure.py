"""拼带文字标注的对比图：输入 / 各个模型输出 / GT。

用法示例：
  python tools/make_comparison_figure.py \
     --data data/PUIE_test3/test \
     --runs "原始PUIE=results/test3_mp/base" \
            "微调主干=results/test3_mp/ft_nopepm" \
            "微调+插件=results/test3_mp/synthfull" \
     --out results/compare_test3_labeled.png
"""
import argparse
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_CANDIDATES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc",
    "/usr/share/fonts/truetype/arphic/uming.ttc",
]


def load_font(size):
    for p in FONT_CANDIDATES:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                continue
    return ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="测试集目录（含 image/ 与 label/O/）")
    ap.add_argument("--runs", nargs="+", required=True, help='"标题=结果目录" 列表，按列序给出')
    ap.add_argument("--samples", default="", help="逗号分隔的文件名；默认取前 4 张")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cell", type=int, nargs=2, default=[280, 234])
    ap.add_argument("--title", default="")
    args = ap.parse_args()

    runs = []
    for spec in args.runs:
        title, d = spec.split("=", 1)
        runs.append((title, d))

    names = [n for n in sorted(os.listdir(os.path.join(args.data, "image")))]
    if args.samples:
        names = [n.strip() for n in args.samples.split(",") if n.strip()]

    cw, ch = args.cell
    pad, header, label_w, font_sz = 10, 38, 170, 24
    font, font_b = load_font(font_sz), load_font(font_sz + 2)
    cols = ["输入"] + [t for t, _ in runs] + ["GT"]

    title_h = 40 if args.title else 0
    W = label_w + len(cols) * (cw + pad) + pad
    H = title_h + header + len(names) * (ch + pad) + pad
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    if args.title:
        draw.text((pad, 10), args.title, fill=(0, 0, 0), font=font_b)
    for i, c in enumerate(cols):
        x = label_w + i * (cw + pad) + pad
        tw = draw.textlength(c, font=font_b)
        draw.text((x + (cw - tw) / 2, title_h + 8), c, fill=(0, 0, 0), font=font_b)

    for r, name in enumerate(names):
        y = title_h + header + r * (ch + pad) + pad
        rn = os.path.splitext(name)[0]
        while draw.textlength(rn, font=font) > label_w - 12 and len(rn) > 4:
            rn = rn[:-1]
        draw.text((8, y + ch / 2 - font_sz / 2), rn, fill=(0, 0, 0), font=font)

        paths = [os.path.join(args.data, "image", name)]
        paths += [os.path.join(d, name) for _, d in runs]
        paths += [os.path.join(args.data, "label", "O", name)]
        for i, p in enumerate(paths):
            x = label_w + i * (cw + pad) + pad
            if not os.path.exists(p):
                draw.rectangle([x, y, x + cw, y + ch], outline=(200, 0, 0))
                draw.text((x + 6, y + ch / 2), "缺失", fill=(200, 0, 0), font=font)
                continue
            im = Image.open(p).convert("RGB").resize((cw, ch))
            canvas.paste(im, (x, y))

    canvas.save(args.out)
    print(f"已保存 {args.out}（列：{' | '.join(cols)}；行数 {len(names)}）")


if __name__ == "__main__":
    main()
