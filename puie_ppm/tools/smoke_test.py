"""Smoke test for PUIE + PPM (run inside the `puie_ppm` conda env).

Checks that:
  1. the network builds (both with and without PPM),
  2. the training forward/backward pass works,
  3. the inference path really uses the polarization branch
     (outputs differ when PPM is disabled).

Usage:
    python tools/smoke_test.py                 # CPU, tiny tensors
    python tools/smoke_test.py --device cuda:0
"""
import argparse
import os
import sys
import types

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PUIENet_MC import mynet  # noqa: E402


def make_opt(device, use_ppm):
    return types.SimpleNamespace(device=device, use_ppm=use_ppm)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--size", type=int, default=64)
    args = parser.parse_args()

    torch.manual_seed(0)
    size = args.size

    print(f"device={args.device}, input size={size}x{size}")
    model = mynet(make_opt(args.device, True))
    model.train()

    x = torch.rand(1, 3, size, size, device=args.device)
    y = torch.rand(1, 3, size, size, device=args.device)
    aop = torch.rand(1, 3, size, size, device=args.device)
    dop = torch.rand(1, 3, size, size, device=args.device)

    model.forward(x, y, aop, dop, training=True)
    loss = model.elbo(y)
    loss.backward()
    print(f"train forward/backward OK, loss={loss.item():.4f}")

    ppm_grads = [n for n, p in model.named_parameters()
                 if n.startswith("decoder.ppm_") and p.grad is not None]
    print(f"PPM params with grad: {len(ppm_grads)}")
    assert ppm_grads, "PPM parameters received no gradient!"

    outs = {}
    for use_ppm in (True, False):
        m = mynet(make_opt(args.device, use_ppm)).eval()
        m.decoder.load_state_dict(model.decoder.state_dict(), strict=False)
        with torch.no_grad():
            m.forward(x, y, aop, dop, training=False)
            torch.manual_seed(0)
            outs[use_ppm] = m.sample(testing=True).clone()

    diff = (outs[True] - outs[False]).abs().max().item()
    print(f"inference |ppm - no_ppm| max diff = {diff:.6f}")
    assert diff > 0, "PPM is not used at inference time!"

    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
