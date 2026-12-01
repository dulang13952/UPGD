"""检查一个预训练权重文件能否加载到 PUIE/PUIE+PPM 网络中。

用途：拿到官方 PUIE 预训练权重（puie.pth）后先跑一下，
确认 key 能对上，再拿去 Train.py 做插件微调。

用法:
    python tools/check_checkpoint.py weights/puie.pth
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PUIENet_MC import mynet as MCNet  # noqa: E402
from PUIENet_MP import mynet as MPNet  # noqa: E402


class _Opt:
    device = "cpu"
    use_ppm = True
    sample_mode = "mp"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpt", help="path to a .pth checkpoint")
    args = p.parse_args()

    try:
        state = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    except Exception:
        state = torch.load(args.ckpt, map_location="cpu")

    if isinstance(state, dict) and "state_dict" in state and not any(
            k.startswith(("decoder.", "module.")) for k in state):
        state = state["state_dict"]

    print(f"文件: {args.ckpt}")
    print(f"类型: {type(state).__name__}, 张量数: {len(state)}")
    total = sum(v.numel() for v in state.values() if torch.is_tensor(v))
    print(f"参数量: {total/1e6:.3f} M")
    print("前 5 个 key:", list(state)[:5])

    for name, net_cls in (("PUIE 基线 (PUIENet_MP)", MPNet), ("PUIE+PPM (PUIENet_MC)", MCNet)):
        model = net_cls(_Opt())
        model_dict = model.state_dict()
        missing = [k for k in model_dict if k not in state]
        unexpected = [k for k in state if k not in model_dict]
        print(f"\n[{name}] 可直接加载 {len(model_dict) - len(missing)}/{len(model_dict)} 个参数")
        print(f"  缺失(missing) {len(missing)} 个"
              + (f"，例如 {missing[:3]}" if missing else ""))
        print(f"  多余(unexpected) {len(unexpected)} 个"
              + (f"，例如 {unexpected[:3]}" if unexpected else ""))
        if not missing and not unexpected:
            print("  -> 完全匹配，可以直接用")
        elif len(missing) <= 40 and not unexpected:
            print("  -> 结构兼容（缺失的就是新增的插件参数），Train.py 会用 strict 过滤方式加载")


if __name__ == "__main__":
    main()
