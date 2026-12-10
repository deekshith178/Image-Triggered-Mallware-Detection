"""
Measure SRNet / ZhuNet training throughput and peak VRAM at a given crop size.

Written because the choice of crop size for this project is a *measured* trade-off, not a
preference: the payload in this dataset sits in the top rows (see tools/payload_extent.py),
so a larger crop retains more evidence — but this is a 4 GB laptop GPU shared with the
desktop compositor, and a config that pages to host memory is slower than useless.

One config per process invocation, so a config that OOMs cannot poison the allocator state
of the next one.

Run:  python tools/bench_throughput.py --arch srnet --size 256 --batch 16
"""

import argparse
import os
import sys
import time

import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app.spatial_dl.model import SRNet, ZhuNet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arch', default='srnet', choices=['srnet', 'zhunet'])
    ap.add_argument('--size', type=int, default=256)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--steps', type=int, default=6)
    ap.add_argument('--warmup', type=int, default=3)
    ap.add_argument('--train-images', type=int, default=24000,
                    help='images per epoch (train+val) used for the epoch-time estimate')
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print('CUDA unavailable — nothing to measure.')
        return

    dev = torch.device('cuda')
    torch.cuda.reset_peak_memory_stats()
    free, total = torch.cuda.mem_get_info()
    print(f'GPU {torch.cuda.get_device_name(0)}: '
          f'{free / 1024**3:.2f} GB free of {total / 1024**3:.2f} GB '
          f'(the rest is other processes on this display GPU)')

    cls = ZhuNet if args.arch == 'zhunet' else SRNet
    model = cls(num_classes=2, in_channels=3).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler('cuda')
    crit = torch.nn.CrossEntropyLoss()

    x = torch.randn(args.batch, 3, args.size, args.size, device=dev)
    y = torch.randint(0, 2, (args.batch,), device=dev)

    def step():
        with torch.amp.autocast('cuda'):
            loss = crit(model(x), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

    try:
        for _ in range(args.warmup):
            step()
        torch.cuda.synchronize()

        t0 = time.time()
        for _ in range(args.steps):
            step()
        torch.cuda.synchronize()
        dt = (time.time() - t0) / args.steps
    except torch.cuda.OutOfMemoryError as e:
        print(f'{args.arch} {args.size}px bs={args.batch}: OUT OF MEMORY — {str(e)[:120]}')
        return

    ips = args.batch / dt
    peak = torch.cuda.max_memory_allocated() / 1024**3
    epoch_min = args.train_images / ips / 60.0

    print(f'{args.arch} {args.size}px bs={args.batch}: '
          f'{dt * 1000:.0f} ms/step, {ips:.1f} img/s, peak {peak:.2f} GB allocated')
    print(f'  => ~{epoch_min:.1f} min/epoch over {args.train_images} images '
          f'(forward+backward only; excludes PNG decode and host->device copy)')


if __name__ == '__main__':
    main()
