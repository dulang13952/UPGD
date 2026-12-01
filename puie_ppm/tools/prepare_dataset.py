"""Build a PUIE-format dataset from polarization captures.

Output layout (what Train.py / dataset.py expect):

    <out>/train|test/
        image/<name>.png            degraded RGB (intensity image, network input)
        label/O/<name>.png          reference (ground truth)
        label/S/<name>.png          saturation-adjusted reference
        label/C/<name>.png          contrast-adjusted reference
        label/G/<name>.png          gamma-corrected reference
        polar/AOP/<name>.png        angle of linear polarization  (0..255)
        polar/DOP/<name>.png        degree of linear polarization (0..255)

Supported sources
-----------------
tank    <root>/<scene>/<level>/<id>_<angle>.jpg     (level "0" == clear reference)
        used by /home/zhang/下载/Water Tank2
mosaic  <root>/<scene>/有偏/<level>/<id>.tiff        (2x2 quadrant mosaic of the
        four polarization angles) + <scene>/有偏/gt/<id>.tiff as reference
        used by /home/zhang/下载/彩色数据集

Example
-------
python tools/prepare_dataset.py \
    --tank "/home/zhang/下载/Water Tank2" --tank-test-scenes 1,2,3 \
    --mosaic "/home/zhang/下载/彩色数据集" --mosaic-split test \
    --out data/PUIE_self
"""
import argparse
import os
import re
import shutil

import cv2
import numpy as np


ANGLES = ("0", "45", "90", "135")

# 2x2 quadrant mosaic -> angle mapping (same convention as
# SLURPP-main_polar/slurpp_polar/preprocess_real.py)
QUADRANT = {
    "0": ("tl",),
    "45": ("tr",),
    "90": ("bl",),
    "135": ("br",),
}


def imread(path, flags=cv2.IMREAD_COLOR):
    img = cv2.imread(str(path), flags)
    if img is None:
        raise FileNotFoundError(f"cannot read {path}")
    return img


def to_uint8(img):
    if img.dtype == np.uint8:
        return img
    if img.dtype == np.uint16:
        return (img.astype(np.float32) / 65535.0 * 255.0).astype(np.uint8)
    return np.clip(img * 255.0, 0, 255).astype(np.uint8)


def split_mosaic(path):
    """Split a 2x2 quadrant tiff into the four polarization images (BGR)."""
    img = to_uint8(imread(path, cv2.IMREAD_UNCHANGED))
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[..., :3]  # drop the (constant) alpha channel
    h, w = img.shape[:2]
    hh, hw = h // 2, w // 2
    quads = {
        "tl": img[:hh, :hw],
        "tr": img[:hh, hw:],
        "bl": img[hh:, :hw],
        "br": img[hh:, hw:],
    }
    return {a: quads[QUADRANT[a][0]].copy() for a in ANGLES}


def polarization_maps(imgs):
    """imgs: dict angle -> BGR uint8. Returns (AOP, DOP) as uint8 images."""
    f = {a: imgs[a].astype(np.float32) for a in ANGLES}
    s0 = f["0"] + f["90"]
    s1 = f["0"] - f["90"]
    s2 = f["45"] - f["135"]
    dolp = np.sqrt(s1 ** 2 + s2 ** 2) / (s0 + 1e-8)
    aolp = 0.5 * np.arctan2(s2, s1)
    dop = np.clip(dolp * 255.0, 0, 255).astype(np.uint8)
    aop = np.clip((aolp + np.pi / 2) / np.pi * 255.0, 0, 255).astype(np.uint8)
    return aop, dop


def intensity_from_angles(imgs):
    """Mean of the four polarization images -> intensity RGB (BGR order)."""
    stack = np.stack([imgs[a].astype(np.float32) for a in ANGLES], axis=0)
    return np.clip(stack.mean(axis=0), 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------
# label variants (PUIE, ECCV'22 sec. 3.4)
# --------------------------------------------------------------------------
def contrast_variant(img, alpha=0.12):
    x = img.astype(np.float32)
    m = x.reshape(-1, 3).mean(axis=0)
    y = (x - m) * alpha + x
    return np.clip(y, 0, 255).astype(np.uint8)


def saturation_variant(img, beta=1.15):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * beta, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def gamma_variant(img, gamma=1.08):
    inv = 1.0 / gamma
    table = (np.power(np.arange(256) / 255.0, inv) * 255.0).astype(np.uint8)
    return cv2.LUT(img, table)


def write_sample(root, split, name, rgb, ref, angles, variants):
    base = os.path.join(root, split)
    for sub in ("image", "label/O", "label/S", "label/C", "label/G",
                "polar/AOP", "polar/DOP"):
        os.makedirs(os.path.join(base, sub), exist_ok=True)

    aop, dop = polarization_maps(angles)
    cv2.imwrite(os.path.join(base, "image", name + ".png"), rgb)
    cv2.imwrite(os.path.join(base, "label", "O", name + ".png"), ref)
    if variants == "none":
        for k in ("S", "C", "G"):
            cv2.imwrite(os.path.join(base, "label", k, name + ".png"), ref)
    else:
        cv2.imwrite(os.path.join(base, "label", "S", name + ".png"),
                    saturation_variant(ref))
        cv2.imwrite(os.path.join(base, "label", "C", name + ".png"),
                    contrast_variant(ref))
        cv2.imwrite(os.path.join(base, "label", "G", name + ".png"),
                    gamma_variant(ref))
    cv2.imwrite(os.path.join(base, "polar", "AOP", name + ".png"), aop)
    cv2.imwrite(os.path.join(base, "polar", "DOP", name + ".png"), dop)


# --------------------------------------------------------------------------
# sources
# --------------------------------------------------------------------------
def find_angle_file(files, angle):
    for f in files:
        if re.search(rf"[_\-]{angle}(°)?\.(jpg|jpeg|png|tif|tiff|bmp)$", f, re.I):
            return f
    return None


def collect_tank(root, test_scenes, out, split_key="tank"):
    def scene_key(x):
        return (0, int(x)) if x.isdigit() else (1, x)

    def level_key(x):
        m = re.search(r"\d+", x)
        return (int(m.group()), x) if m else (1 << 30, x)

    def read_angles(level_dir):
        """Return {angle: img} if all four angle files exist, else None."""
        files = os.listdir(level_dir)
        imgs = {}
        for a in ANGLES:
            f = find_angle_file(files, a)
            if f is None:
                return None
            imgs[a] = imread(os.path.join(level_dir, f))
        return imgs

    scenes = sorted((s for s in os.listdir(root) if os.path.isdir(os.path.join(root, s))),
                    key=scene_key)
    added = 0
    for scene in scenes:
        scene_dir = os.path.join(root, scene)
        levels = sorted((l for l in os.listdir(scene_dir)
                         if os.path.isdir(os.path.join(scene_dir, l))), key=level_key)
        if not levels:
            continue

        ref_angles = read_angles(os.path.join(scene_dir, levels[0]))
        ref_level = levels[0]
        if ref_angles is None:
            print(f"  [skip] scene {scene}: reference level '{ref_level}' lacks 4 angles")
            continue
        ref = intensity_from_angles(ref_angles)

        split = "test" if scene in test_scenes else "train"
        for level in levels[1:]:
            level_dir = os.path.join(scene_dir, level)
            angles = read_angles(level_dir)
            if angles is None:
                print(f"  [skip] {scene}/{level}: missing angles")
                continue
            for a in ANGLES:
                if angles[a].shape != ref.shape:
                    angles[a] = cv2.resize(angles[a], (ref.shape[1], ref.shape[0]),
                                           interpolation=cv2.INTER_AREA)
            name = f"{split_key}_{scene}_L{level}"
            rgb = intensity_from_angles(angles)
            write_sample(out, split, name, rgb, ref, angles, VARIANTS)
            added += 1
    return added


def _mosaic_scenes(root):
    """Return [(scene_name, scene_dir)] for a mosaic-style root.

    Supports both layouts:
        <root>/<scene>/有偏/...   (e.g. 彩色数据集)
        <root>/有偏/...           (root is a single scene, e.g. 下载/大红门)
    """
    scenes = []
    if os.path.isdir(os.path.join(root, "有偏")):
        scenes.append((os.path.basename(os.path.normpath(root)), root))
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        if os.path.isdir(os.path.join(d, "有偏")):
            scenes.append((name, d))
    return scenes


def collect_mosaic(root, out, split, holdout=()):
    added = 0
    for scene, scene_dir in _mosaic_scenes(root):
        base = os.path.join(scene_dir, "有偏")
        gt_dir = os.path.join(base, "gt")
        if not os.path.isdir(gt_dir):
            print(f"  [skip] scene {scene}: no gt/")
            continue
        gt_files = [f for f in sorted(os.listdir(gt_dir))
                    if f.lower().endswith((".tif", ".tiff"))]
        if not gt_files:
            print(f"  [skip] scene {scene}: no tiff in gt/")
            continue
        gt_file = gt_files[0]
        gt_angles = split_mosaic(os.path.join(gt_dir, gt_file))
        ref = intensity_from_angles(gt_angles)
        for level in sorted(os.listdir(base)):
            level_dir = os.path.join(base, level)
            if level == "gt" or not os.path.isdir(level_dir):
                continue
            files = [f for f in sorted(os.listdir(level_dir))
                     if f.lower().endswith((".tif", ".tiff"))]
            if not files:
                continue
            this_split = "test" if scene in holdout else split
            angles = split_mosaic(os.path.join(level_dir, files[0]))
            rgb = intensity_from_angles(angles)
            name = f"color_{scene}_L{level}"
            write_sample(out, this_split, name, rgb, ref, angles, VARIANTS)
            added += 1
    return added


def _presplit_scenes(root):
    """递归查找所有 有偏 目录（支持 <root>/<scene>/有偏 以及更深的嵌套），
    返回 [(scene_tag, scene_dir)]，scene_tag 是相对路径（用于命名样本）。"""
    scenes = []
    for cur, dirs, files in os.walk(root):
        if os.path.basename(cur) == "有偏":
            scene_dir = os.path.dirname(cur)
            scenes.append((os.path.relpath(scene_dir, root), scene_dir))
    return sorted(scenes)


def _sanitize(tag):
    return tag.replace(os.sep, "-").replace("/", "-").replace(" ", "")


def collect_presplit(root, out, split, holdout=()):
    """已拆好的 PNG 结构：
       <scene>/有偏/<level>/image_1.png + image_1_{0,45,90,135}.png
       <scene>/有偏/gt/image_1.png
    """
    added = 0
    for scene, scene_dir in _presplit_scenes(root):
        base = os.path.join(scene_dir, "有偏")
        gt_path = os.path.join(base, "gt", "image_1.png")
        if not os.path.exists(gt_path):
            print(f"  [skip] {scene}: 没有 gt/image_1.png")
            continue
        ref = imread(gt_path)
        for level in sorted(os.listdir(base)):
            level_dir = os.path.join(base, level)
            if level == "gt" or not os.path.isdir(level_dir):
                continue
            rgb_path = os.path.join(level_dir, "image_1.png")
            # 优先用原始 tiff 拆分（角度约定与训练数据一致）；
            # 没有 tiff 时退回使用已经拆好的 PNG。
            tiff = [f for f in sorted(os.listdir(level_dir))
                    if f.lower().endswith((".tif", ".tiff"))]
            if tiff:
                angles = split_mosaic(os.path.join(level_dir, tiff[0]))
                src_note = "tiff"
            else:
                angles = {}
                for a in ANGLES:
                    p = os.path.join(level_dir, f"image_1_{a}.png")
                    if os.path.exists(p):
                        angles[a] = imread(p)
                src_note = "png"
            if not os.path.exists(rgb_path) or len(angles) != 4:
                print(f"  [skip] {scene}/{level}: 缺少 image_1.png 或四角度图")
                continue
            if src_note == "png" and len(angles) == 4:
                # 一致性检查：AOP 图内标准差过大说明角度命名错位
                aop, _ = polarization_maps(angles)
                if float(aop.std()) > 20:
                    print(f"  [warn] {scene}/{level}: AOP 图内 std={aop.std():.1f}（角度命名可能错位）")
            name = f"{_sanitize(scene)}_{level}"
            this_split = "test" if scene in holdout else split
            write_sample(out, this_split, name, imread(rgb_path), ref, angles, VARIANTS)
            added += 1
    return added


VARIANTS = "puie"


def main():
    global VARIANTS
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tank", help="tank-style source root (Water Tank2)")
    p.add_argument("--tank-test-scenes", default="",
                   help="comma separated scene ids held out for testing, e.g. 1,5,9")
    p.add_argument("--mosaic", help="mosaic-style source root (彩色数据集)")
    p.add_argument("--mosaic-split", default="test", choices=["train", "test"])
    p.add_argument("--mosaic-holdout", default="",
                   help="comma separated scene names that go to the test split")
    p.add_argument("--presplit", help="已经是 PNG 的结构：<scene>/有偏/<level>/image_1*.png")
    p.add_argument("--presplit-split", default="test", choices=["train", "test"])
    p.add_argument("--presplit-holdout", default="",
                   help="逗号分隔的场景名，这些场景进 test 划分")
    p.add_argument("--out", required=True, help="output dataset directory")
    p.add_argument("--label-variants", default="puie", choices=["puie", "none"],
                   help="generate PUIE-style S/C/G reference variants or copy O")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    VARIANTS = args.label_variants
    if os.path.isdir(args.out):
        if args.overwrite:
            shutil.rmtree(args.out)
        else:
            print(f"{args.out} exists -> appending new samples (use --overwrite to rebuild)")
    os.makedirs(args.out, exist_ok=True)

    test_scenes = set(s.strip() for s in args.tank_test_scenes.split(",") if s.strip())

    if args.tank:
        n = collect_tank(args.tank, test_scenes, args.out)
        print(f"tank source: wrote {n} samples")
    if args.mosaic:
        holdout = set(s.strip() for s in args.mosaic_holdout.split(",") if s.strip())
        n = collect_mosaic(args.mosaic, args.out, args.mosaic_split, holdout)
        print(f"mosaic source: wrote {n} samples (split={args.mosaic_split})")
    if args.presplit:
        holdout = set(s.strip() for s in args.presplit_holdout.split(",") if s.strip())
        n = collect_presplit(args.presplit, args.out, args.presplit_split, holdout)
        print(f"presplit source: wrote {n} samples (split={args.presplit_split})")

    for split in ("train", "test"):
        d = os.path.join(args.out, split, "image")
        if os.path.isdir(d):
            print(f"  {split}: {len(os.listdir(d))} images")


if __name__ == "__main__":
    main()
