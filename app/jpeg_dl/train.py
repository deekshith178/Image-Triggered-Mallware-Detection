"""
Training Pipeline for JPEGNet JPEG Domain Steganalysis

Trains JPEGNet and saves weights to models/jpeg_dl.pt.

**Read this before running.** JPEGNet models quantised-DCT-coefficient embedding (JSteg, F5,
JMiPOD). The archive(1) dataset shipped with this project is 100% PNG — spatial-domain LSB
payloads only. Training this branch on that manifest yields a checkpoint that has nothing to
do with JPEG steganalysis, and any metric derived from it would be meaningless. The trainer
therefore refuses PNG-only manifests unless `--allow_non_jpeg` is passed explicitly.

Mirrors app/spatial_dl/train.py: class-weighted loss, majority-baseline reporting, early
stopping, best-checkpoint-only saving, AMP, and a persisted history JSON.
"""

import os
import sys
import json
import argparse
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import traceback

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from app.jpeg_dl.model import JPEGNet
from app.spatial_dl.dataset import SteganographyDataset
from app.spatial_dl.train import _run_epoch, _resolve
from data.split_dataset import check_dataset_size_sanity

JPEG_EXTS = ('.jpg', '.jpeg', '.jfif')


def _jpeg_fraction(ds: SteganographyDataset) -> float:
    """Fraction of manifest rows that are actually JPEG files."""
    if not ds.records:
        return 0.0
    n_jpeg = sum(1 for r in ds.records
                 if str(r.get('rel_path') or r.get('abs_path') or '').lower()
                 .endswith(JPEG_EXTS))
    return n_jpeg / len(ds.records)


def train_jpeg_model(
    train_manifest: str = "data/processed/manifest_train.csv",
    val_manifest: str = "data/processed/manifest_val.csv",
    model_save_path: str = "models/jpeg_dl.pt",
    epochs: int = 30,
    batch_size: int = 16,
    lr: float = 1e-3,
    img_size: int = 256,
    in_channels: int = 1,
    patience: int = 6,
    num_workers: int = 4,
    allow_non_jpeg: bool = False,
    max_train_batches: int = None,
    max_val_batches: int = None,
) -> dict:
    """
    Train the JPEGNet detector and save the best checkpoint by validation accuracy.

    in_channels defaults to 1: DCT coefficients are defined per-plane on luma.
    """
    # in_channels=1 — the JPEG branch works on the luma plane, unlike the spatial branch.
    train_ds = SteganographyDataset(train_manifest, img_size=img_size, augment=True,
                                    channels=in_channels)
    val_ds = SteganographyDataset(val_manifest, img_size=img_size, augment=False,
                                  channels=in_channels)

    if len(train_ds) == 0:
        print(f"Error: Train manifest '{train_manifest}' is empty or missing.", flush=True)
        return {}
    if len(val_ds) == 0:
        print(f"Error: Val manifest '{val_manifest}' is empty or missing.", flush=True)
        return {}

    jpeg_frac = _jpeg_fraction(train_ds)
    print(f"JPEG share of the training manifest: {jpeg_frac * 100:.1f}%", flush=True)
    if jpeg_frac < 0.5 and not allow_non_jpeg:
        print(
            "\nRefusing to train.\n"
            f"  Only {jpeg_frac * 100:.1f}% of '{train_manifest}' is JPEG. JPEGNet detects\n"
            "  quantised-DCT-coefficient embedding; training it on spatial-domain PNG\n"
            "  payloads produces a checkpoint whose metrics would not describe JPEG\n"
            "  steganalysis at all.\n\n"
            "  Either build a JPEG-domain manifest, or pass --allow_non_jpeg if you\n"
            "  understand the result is not a JPEG steganalysis model.\n", flush=True)
        return {
            'skipped': True,
            'reason': 'manifest is not JPEG-domain',
            'jpeg_fraction': jpeg_frac,
        }
    if jpeg_frac < 0.5:
        print("WARNING: --allow_non_jpeg set. This checkpoint is NOT a JPEG steganalysis "
              "model; do not report its metrics as such.", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Executing JPEG DL training on device: {device} "
          f"(arch=JPEGNET, in_channels={in_channels}, img_size={img_size})", flush=True)
    if device.type == 'cuda':
        print(f"  GPU: {torch.cuda.get_device_name(0)}", flush=True)

    unique_covers = {rec['cover_id'] for rec in train_ds.records if 'cover_id' in rec}
    check_dataset_size_sanity(len(unique_covers), split_name="JPEGNet Train")

    # --- Class balance -----------------------------------------------------------------
    train_clean, train_stego = train_ds.class_counts()
    val_clean, val_stego = val_ds.class_counts()
    val_baseline = max(val_clean, val_stego) / (val_clean + val_stego) * 100.0

    print(f"Train class balance: {train_clean} clean / {train_stego} stego", flush=True)
    print(f"Val class balance:   {val_clean} clean / {val_stego} stego", flush=True)
    print(f"Val majority-class baseline: {val_baseline:.2f}% "
          f"— validation accuracy must beat this to mean anything.", flush=True)

    total_train = train_clean + train_stego
    w_clean = total_train / (2.0 * train_clean) if train_clean else 1.0
    w_stego = total_train / (2.0 * train_stego) if train_stego else 1.0
    class_weights = torch.tensor([w_clean, w_stego], dtype=torch.float32, device=device)
    print(f"Class weights (clean, stego): ({w_clean:.4f}, {w_stego:.4f})", flush=True)

    pin = device.type == 'cuda'
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True,
                              num_workers=num_workers, pin_memory=pin,
                              persistent_workers=num_workers > 0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=pin,
                            persistent_workers=num_workers > 0)

    model = JPEGNet(num_classes=2, in_channels=in_channels).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}", flush=True)

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5,
                                                     patience=2)
    scaler = torch.amp.GradScaler('cuda') if device.type == 'cuda' else None

    save_path = _resolve(model_save_path)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    history_path = os.path.splitext(save_path)[0] + "_history.json"

    best_val_acc = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [], 'lr': []}
    start_time = time.time()
    stopped_early = False

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        label = f"Epoch [{epoch}/{epochs}]"

        try:
            train_loss, train_acc = _run_epoch(
                model, train_loader, criterion, device, optimizer=optimizer, scaler=scaler,
                max_batches=max_train_batches, epoch_label=label)
            val_loss, val_acc = _run_epoch(
                model, val_loader, criterion, device, max_batches=max_val_batches)
        except Exception as e:
            print(f"Error during epoch {epoch}: {e}")
            traceback.print_exc()
            break

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['lr'].append(optimizer.param_groups[0]['lr'])

        margin = val_acc - val_baseline
        print(f"{label} — Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | "
              f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}% "
              f"({margin:+.2f} pts vs baseline) | {time.time() - epoch_start:.1f}s",
              flush=True)

        scheduler.step(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_val_acc': best_val_acc,
                'arch': 'jpegnet',
                'in_channels': in_channels,
                'img_size': img_size,
                'val_majority_baseline': val_baseline,
                'class_weights': [w_clean, w_stego],
                'jpeg_fraction': jpeg_frac,
            }, save_path)
            print(f"  -> new best ({best_val_acc:.2f}%), checkpoint saved", flush=True)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"Early stopping: no validation improvement for {patience} epochs "
                      f"(best {best_val_acc:.2f}% at epoch {best_epoch}).", flush=True)
                stopped_early = True
                break

    elapsed = time.time() - start_time

    result = {
        'history': history,
        'best_val_acc': best_val_acc,
        'best_epoch': best_epoch,
        'epochs_run': len(history['val_acc']),
        'epochs_configured': epochs,
        'stopped_early': stopped_early,
        'model_path': model_save_path,
        'training_time_sec': elapsed,
        'arch': 'jpegnet',
        'in_channels': in_channels,
        'img_size': img_size,
        'batch_size': batch_size,
        'lr': lr,
        'device': str(device),
        'gpu_name': torch.cuda.get_device_name(0) if device.type == 'cuda' else None,
        'model_params': n_params,
        'train_clean': train_clean,
        'train_stego': train_stego,
        'val_clean': val_clean,
        'val_stego': val_stego,
        'val_majority_baseline': val_baseline,
        'beats_baseline': best_val_acc > val_baseline,
        'jpeg_fraction': jpeg_frac,
    }

    if history['val_acc']:
        with open(history_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2)
        print(f"Training history written to: {history_path}", flush=True)

    print(f"\nTraining finished in {elapsed / 60:.1f} min. "
          f"Best Val Acc {best_val_acc:.2f}% at epoch {best_epoch} "
          f"(baseline {val_baseline:.2f}%) -> {save_path}", flush=True)
    if best_val_acc <= val_baseline:
        print("WARNING: the model did not beat the majority-class baseline. Its accuracy "
              "carries no detection information — do not report it as a result.", flush=True)

    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="JPEGNet Training Pipeline")
    parser.add_argument("--train_manifest", type=str, default="data/processed/manifest_train.csv")
    parser.add_argument("--val_manifest", type=str, default="data/processed/manifest_val.csv")
    parser.add_argument("--model_out", type=str, default="models/jpeg_dl.pt")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--img_size", type=int, default=256)
    parser.add_argument("--in_channels", type=int, default=1, choices=[1, 3])
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--allow_non_jpeg", action="store_true",
                        help="Train even though the manifest is not JPEG-domain. The "
                             "resulting checkpoint is not a JPEG steganalysis model.")
    parser.add_argument("--max_train_batches", type=int, default=None)
    parser.add_argument("--max_val_batches", type=int, default=None)

    args = parser.parse_args()
    train_jpeg_model(
        train_manifest=args.train_manifest,
        val_manifest=args.val_manifest,
        model_save_path=args.model_out,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        img_size=args.img_size,
        in_channels=args.in_channels,
        patience=args.patience,
        num_workers=args.num_workers,
        allow_non_jpeg=args.allow_non_jpeg,
        max_train_batches=args.max_train_batches,
        max_val_batches=args.max_val_batches,
    )
