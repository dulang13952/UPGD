"""Train the plain PUIE baseline (PUIENet_MP, no polarization) on the same data.

This produces `weights/puie_base.pth`, which is then used as the frozen base
when training the PPM plug-in with Train.py.

Usage:
    python tools/train_puie_base.py --data_dir data/PUIE_self/train \
        --val_dir data/PUIE_self/test --nEpochs 100 --batchSize 8
"""
import argparse
import os
import socket
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.backends.cudnn as cudnn
import torch.optim as optim
import torch.optim.lr_scheduler as lrs
from torch.autograd import Variable
from torch.utils.data import DataLoader

from PUIENet_MP import mynet  # noqa: E402
from data import get_training_set  # noqa: E402


def build_parser():
    p = argparse.ArgumentParser(description="Train PUIE baseline (MP)")
    p.add_argument('--device', type=str, default='cuda:0')
    p.add_argument('--batchSize', type=int, default=8)
    p.add_argument('--nEpochs', type=int, default=100)
    p.add_argument('--start_iter', type=int, default=1)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--data_dir', type=str, default='data/PUIE_self/train')
    p.add_argument('--val_dir', type=str, default='data/PUIE_self/test')
    p.add_argument('--label_train_dataset', type=str, default='label')
    p.add_argument('--data_train_dataset', type=str, default='image')
    p.add_argument('--polar_train_dataset', type=str, default='polar')
    p.add_argument('--patch_size', type=int, default=256)
    p.add_argument('--save_folder', default='weights/base/')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--decay', type=int, default=100, help='halve lr every N epochs')
    p.add_argument('--gamma', type=float, default=0.5)
    p.add_argument('--seed', type=int, default=123)
    p.add_argument('--data_augmentation', type=int, default=1)
    p.add_argument('--val_interval', type=int, default=5)
    p.add_argument('--resume', type=str, default='', help='resume from a checkpoint')
    return p


def main():
    opt = build_parser().parse_args()
    os.makedirs(opt.save_folder, exist_ok=True)
    print(opt)
    device = torch.device(opt.device)
    cudnn.benchmark = True
    torch.manual_seed(opt.seed)

    print('===> Loading datasets')
    train_set = get_training_set(opt.data_dir, opt.label_train_dataset, opt.data_train_dataset,
                                 opt.polar_train_dataset, opt.patch_size, bool(opt.data_augmentation))
    training_data_loader = DataLoader(dataset=train_set, num_workers=opt.threads,
                                      batch_size=opt.batchSize, shuffle=True)
    val_set = get_training_set(opt.val_dir, opt.label_train_dataset, opt.data_train_dataset,
                               opt.polar_train_dataset, opt.patch_size, False)
    val_data_loader = DataLoader(dataset=val_set, batch_size=opt.batchSize, shuffle=False,
                                 num_workers=opt.threads)
    print(f'    train images: {len(train_set)}, val images: {len(val_set)}')

    model = mynet(opt)
    if opt.resume:
        state = torch.load(opt.resume, map_location='cpu', weights_only=True)
        model.load_state_dict(state, strict=False)
        print(f'===> resumed from {opt.resume}')

    optimizer = optim.Adam(model.parameters(), lr=opt.lr, betas=(0.9, 0.999), eps=1e-8)
    milestones = [i for i in range(1, opt.nEpochs + 1) if i % opt.decay == 0]
    scheduler = lrs.MultiStepLR(optimizer, milestones, opt.gamma)

    def validate():
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_data_loader:
                inp, tgt = Variable(batch[0]), Variable(batch[1])
                inp, tgt = inp.to(device), tgt.to(device)
                out = model.decoder(inp, tgt, training=False)
                val_loss += model.criterion(out, tgt).item()
        model.train()
        return val_loss / max(len(val_data_loader), 1)

    best = float('inf')
    for epoch in range(opt.start_iter, opt.nEpochs + 1):
        model.train()
        epoch_loss = 0.0
        t_epoch = time.time()
        for iteration, batch in enumerate(training_data_loader, 1):
            inp, tgt = Variable(batch[0]), Variable(batch[1])
            inp, tgt = inp.to(device), tgt.to(device)
            model.forward(inp, tgt, training=True)
            loss = model.elbo(tgt)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            if iteration % 10 == 0 or iteration == len(training_data_loader):
                print(f"===> Epoch[{epoch}]({iteration}/{len(training_data_loader)}): "
                      f"Loss: {loss.item():.4f} lr={optimizer.param_groups[0]['lr']}")
        scheduler.step()
        dt = time.time() - t_epoch
        print(f"===> Epoch {epoch} Complete: Avg. Loss: {epoch_loss / len(training_data_loader):.4f} ({dt:.1f}s)")

        if epoch % opt.val_interval == 0 or epoch == opt.nEpochs:
            v = validate()
            print(f"===> Validation Loss: {v:.4f}")
            if v < best:
                best = v
                torch.save(model.state_dict(), os.path.join(opt.save_folder, 'model_best.pth'))
                print(f"Checkpoint saved to {opt.save_folder}model_best.pth")
        if epoch % 10 == 0 or epoch == opt.nEpochs:
            torch.save(model.state_dict(), os.path.join(opt.save_folder, f'epoch_{epoch}.pth'))

    print('Training finished.')


if __name__ == '__main__':
    main()
