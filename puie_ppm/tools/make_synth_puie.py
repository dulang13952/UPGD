"""用 SLURPP 的 generate_tank.py（不做任何修改）合成数据，并转成 PUIE 微调格式。

流程：
  1. 从源数据目录里挑 N 张源图，用软链接拼出一个子集目录；
  2. 调用原始合成脚本 generate_tank.py（子进程，脚本本身不改）；
  3. 把合成结果（I0/I45/I90/I135 + composite + clear/output_gc.png）
     转成 PUIE 需要的 image / label{O,S,C,G} / polar{AOP,DOP} 结构。

用法：
  python tools/make_synth_puie.py                 # 完整跑：挑图 -> 合成 -> 转换
  python tools/make_synth_puie.py --stage subset  # 只挑源图
  python tools/make_synth_puie.py --stage synth   # 只跑合成
  python tools/make_synth_puie.py --stage convert # 只做格式转换
"""
import argparse
import os
import subprocess
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prepare_dataset as pd  # noqa: E402

GEN_SCRIPT = "/home/zhang/downloads/SLURPP-main_polar/slurpp_polar/slurpp/generate_tank.py"
SYNTH_ROOT = "/home/zhang/downloads/SLURPP-main_polar/slurpp_polar/train"
SUFFIXES = ("000", "045", "090", "135")


def list_source_images(scene_dir):
    files = sorted(f for f in os.listdir(scene_dir)
                   if f.endswith(("_000.png", "_000.jpg")))
    return files


def stage_subset(args):
    """挑源图并用软链接拼出子集目录（保持 <scene>/<name>_*.png 的名字结构）。"""
    root = args.src_root
    scenes = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    per_scene = {s: list_source_images(os.path.join(root, s)) for s in scenes}

    # 轮转挑选：先每个场景一张，再补第二张……直到凑够 n_images
    picked = []   # (scene, filename)
    i = 0
    while len(picked) < args.n_images:
        added = False
        for s in scenes:
            if len(per_scene[s]) > i:
                picked.append((s, per_scene[s][i]))
                added = True
                if len(picked) >= args.n_images:
                    break
        if not added:
            break
        i += 1

    if os.path.isdir(args.src_subset):
        import shutil
        shutil.rmtree(args.src_subset)
    n_files = 0
    for scene, fname in picked:
        dst_dir = os.path.join(args.src_subset, scene)
        os.makedirs(dst_dir, exist_ok=True)
        stem = fname.rsplit("_000", 1)[0]
        for suf in SUFFIXES:
            for ext in (".png", ".jpg"):
                src = os.path.join(root, scene, f"{stem}_{suf}{ext}")
                if os.path.exists(src):
                    link = os.path.join(dst_dir, f"{stem}_{suf}{ext}")
                    if not os.path.exists(link):
                        os.symlink(os.path.abspath(src), link)
                    n_files += 1
                    break
        depth = os.path.join(root, scene, f"{stem}_rgb_depth.npz")
        if os.path.exists(depth):
            link = os.path.join(dst_dir, f"{stem}_rgb_depth.npz")
            if not os.path.exists(link):
                os.symlink(os.path.abspath(depth), link)
            n_files += 1
        else:
            print(f"  [warn] {scene}/{stem} 没有 depth npz")

    print(f"[subset] 选中 {len(picked)} 张源图（{len(set(s for s, _ in picked))} 个场景），"
          f"软链接 {n_files} 个文件 -> {args.src_subset}")
    print(f"[subset] 预计合成样本数 = {len(picked)} x {len(args.wtypes)} = "
          f"{len(picked) * len(args.wtypes)}")


def stage_synth(args):
    cmd = [sys.executable, args.generator,
           "--src", args.src_subset,
           "--dst", args.raw_dir,
           "--field", "clear",
           "--gt_mode", "same_illum",
           "--wtypes", *[str(w) for w in args.wtypes]]
    if args.seed is not None:
        cmd += ["--seed", str(args.seed)]
    if args.resize:
        cmd += ["--resize", str(args.resize)]
    print("[synth] 执行:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def stage_convert(args):
    pd.VARIANTS = args.label_variants
    test_scenes = set(s.strip() for s in args.test_scenes.split(",") if s.strip())
    if os.path.isdir(args.out) and args.overwrite:
        import shutil
        shutil.rmtree(args.out)

    n_all = n_train = n_test = 0
    for scene in sorted(os.listdir(args.raw_dir)):
        scene_dir = os.path.join(args.raw_dir, scene)
        if not os.path.isdir(scene_dir) or scene.endswith(".json"):
            continue
        for sample in sorted(os.listdir(scene_dir)):
            sdir = os.path.join(scene_dir, sample)
            if not os.path.isdir(sdir):
                continue
            gt_path = os.path.join(sdir, "clear", "output_gc.png")
            need = [os.path.join(sdir, f"I{a}.png") for a in pd.ANGLES]
            comp = os.path.join(sdir, "composite_img.png")
            if not (os.path.exists(gt_path) and all(os.path.exists(p) for p in need)):
                print(f"  [skip] {scene}/{sample} 文件不全")
                continue
            angles = {a: cv2.imread(p) for a, p in zip(pd.ANGLES, need)}
            rgb = cv2.imread(comp)
            ref = cv2.imread(gt_path)
            split = "test" if scene in test_scenes else "train"
            name = f"synth_{scene}_{sample}"
            pd.write_sample(args.out, split, name, rgb, ref, angles, args.label_variants)
            n_all += 1
            n_train += split == "train"
            n_test += split == "test"
    print(f"[convert] 共 {n_all} 张：train {n_train} / test {n_test} -> {args.out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", default="all",
                   choices=["all", "subset", "synth", "convert"])
    p.add_argument("--src-root", default=SYNTH_ROOT)
    p.add_argument("--generator", default=GEN_SCRIPT)
    p.add_argument("--src-subset", default="data/_synth_src")
    p.add_argument("--raw-dir", default="data/_synth_raw")
    p.add_argument("--out", default="data/PUIE_synth")
    p.add_argument("--n-images", type=int, default=76, help="挑选的源图数量")
    p.add_argument("--wtypes", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    p.add_argument("--test-scenes", default="10,11,12,13,50,51,52,53,54,55")
    p.add_argument("--label-variants", default="puie", choices=["puie", "none"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resize", type=int, default=0)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    cwd = os.getcwd()
    for attr in ("src_subset", "raw_dir", "out"):
        setattr(args, attr, os.path.join(cwd, getattr(args, attr)))

    if args.stage in ("all", "subset"):
        stage_subset(args)
    if args.stage in ("all", "synth"):
        stage_synth(args)
    if args.stage in ("all", "convert"):
        stage_convert(args)


if __name__ == "__main__":
    main()
