"""
Training pipeline for the spatial deep-learning steganalysis branch (SRNet / ZhuNet).

Three things here exist to stop the run producing a number that looks good and means
nothing:

* **Class-weighted loss.** The splits are roughly 1 clean : 3 stego. An unweighted model
  reaches ~75% accuracy by answering "stego" every time. Weights are derived from the
  measured counts, and the majority-class baseline is printed next to every epoch's
  accuracy so the two are never confused.
* **Early stopping on validation accuracy**, with the best checkpoint kept — not the
  most recent one.
* **A recorded history** (models/<name>_history.json) so the report's training curve comes
  from the run rather than from prose.
"""

import sys
import os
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

from app.spatial_dl.model import SRNet, ZhuNet
from app.spatial_dl.dataset import SteganographyDataset
from data.split_dataset import check_dataset_size_sanity


def _resolve(path: str) -> str:
    return path if os.path.isabs(path) else os.path.abspath(os.path.join(project_root, path))


def _run_epoch(model, loader, criterion, device, optimizer=None, scaler=None,
               max_batches=None, epoch_label=""):
    """Run one pass over `loader`. Trains when `optimizer` is given, else evaluates."""
    training = optimizer is not None
    model.train() if training else model.eval()

    running_loss = 0.0
    correct = 0
    total = 0
    use_amp = scaler is not None and device.type == 'cuda'
    n_batches = min(len(loader), max_batches) if max_batches else len(loader)

    for batch_idx, (images, labels, _) in enumerate(loader, 1):
        if max_batches and batch_idx > max_batches:
            break

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.set_grad_enabled(training):
            if use_amp:
                with torch.amp.autocast('cuda'):
                    outputs = model(images)
                    loss = criterion(outputs, labels)
            else:
                outputs = model(images)
                loss = criterion(outputs, labels)

        if training:
            optimizer.zero_grad(set_to_none=True)
            if use_amp:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        if training and (batch_idx == 1 or batch_idx % 50 == 0 or batch_idx == n_batches):
            print(f"{epoch_label} — Batch [{batch_idx}/{n_batches}] "
                  f"Loss: {loss.item():.4f}, Running Acc: {correct / total * 100:.2f}%",
                  flush=True)

    avg_loss = (running_loss / total) if total else 0.0
    accuracy = (correct / total * 100.0) if total else 0.0
    return avg_loss, accuracy


def train_spatial_model(
    train_manifest: str = "data/processed/manifest_train.csv",
    val_manifest: str = "data/processed/manifest_val.csv",
    model_save_path: str = "models/spatial_srnet.pt",
    arch: str = "srnet",
    epochs: int = 30,
    batch_size: int = 12,
    lr: float = 1e-3,
    img_size: int = 256,
    in_channels: int = 3,
    patience: int = 6,
    num_workers: int = 4,
    crop_mode: str = "topleft",
    max_train_batches: int = None,
    max_val_batches: int = None,
) -> dict:
    """
    Train the spatial deep learning detector and save the best checkpoint by validation
    accuracy. Returns a dict of history plus the measured baseline for the report.

    `crop_mode` defaults to 'topleft' because this dataset embeds from the top-left and a
    centre crop provably discards all evidence for the three smallest payload families
    (reports/payload_extent.md). The checkpoint records the mode so inference and
    evaluation can reproduce it — and so a checkpoint can never be silently evaluated
    under a different transform than it was trained with.
    """
    print(f"Loading train manifest '{train_manifest}'...", flush=True)
    train_ds = SteganographyDataset(train_manifest, img_size=img_size, augment=True,
                                    channels=in_channels, crop_mode=crop_mode)
    val_ds = SteganographyDataset(val_manifest, img_size=img_size, augment=False,
                                  channels=in_channels, crop_mode=crop_mode)

    if len(train_ds) == 0:
        print(f"Error: Train manifest '{train_manifest}' is empty or missing.", flush=True)
        return {}
    if len(val_ds) == 0:
        print(f"Error: Val manifest '{val_manifest}' is empty or missing.", flush=True)
        return {}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training spatial detector on device: {device} "
          f"(arch={arch.upper()}, in_channels={in_channels}, img_size={img_size}, "
          f"crop={crop_mode})", flush=True)
    if device.type == 'cuda':
        print(f"  GPU: {torch.cuda.get_device_name(0)}", flush=True)

    # Cover-level sanity check: enough distinct source images to learn from.
    unique_covers = {rec['cover_id'] for rec in train_ds.records if 'cover_id' in rec}
    check_dataset_size_sanity(len(unique_covers), split_name=f"{arch.upper()} Spatial Train")

    # --- Class balance -----------------------------------------------------------------
    train_clean, train_stego = train_ds.class_counts()
    val_clean, val_stego = val_ds.class_counts()
    val_baseline = max(val_clean, val_stego) / (val_clean + val_stego) * 100.0

    print(f"Train class balance: {train_clean} clean / {train_stego} stego", flush=True)
    print(f"Val class balance:   {val_clean} clean / {val_stego} stego", flush=True)
    print(f"Val majority-class baseline: {val_baseline:.2f}% "
          f"— validation accuracy must beat this to mean anything.", flush=True)

    # Inverse-frequency weights, normalised to mean 1 so the loss scale is unchanged.
    total_train = train_clean + train_stego
    w_clean = total_train / (2.0 * train_clean) if train_clean else 1.0
    w_stego = total_train / (2.0 * train_stego) if train_stego else 1.0
    class_weights = torch.tensor([w_clean, w_stego], dtype=torch.float32, device=device)
    print(f"Class weights (clean, stego): ({w_clean:.4f}, {w_stego:.4f})", flush=True)

    # The manifests are written clean-rows-first, and the val loader does not shuffle. A
    # truncated validation pass therefore sees only clean images, and its "accuracy" is just
    # 100 minus the false-positive rate — which is how a smoke run can print 0% and then
    # 100% on consecutive epochs and mean neither.
    if max_val_batches is not None and max_val_batches * batch_size < len(val_ds):
        print(f"WARNING: --max_val_batches caps validation at {max_val_batches * batch_size} "
              f"of {len(val_ds)} images. The manifest is ordered clean-first and the val "
              f"loader does not shuffle, so this subset is single-class: the reported "
              f"validation accuracy is NOT a detection result. Smoke tests only.", flush=True)

    pin = device.type == 'cuda'
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True,
                              num_workers=num_workers, pin_memory=pin,
                              persistent_workers=num_workers > 0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=pin,
                            persistent_workers=num_workers > 0)

    model_cls = ZhuNet if arch.lower() == "zhunet" else SRNet
    model = model_cls(num_classes=2, in_channels=in_channels).to(device)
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

        elapsed_epoch = time.time() - epoch_start
        margin = val_acc - val_baseline
        print(f"{label} — Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | "
              f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}% "
              f"({margin:+.2f} pts vs baseline) | {elapsed_epoch:.1f}s", flush=True)

        scheduler.step(val_acc)

        # Save only on genuine improvement — the previous version's `or epoch == 1`
        # clause let epoch 1 clobber a better checkpoint.
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_val_acc': best_val_acc,
                'arch': arch,
                'in_channels': in_channels,
                'img_size': img_size,
                'crop_mode': crop_mode,
                'val_majority_baseline': val_baseline,
                'class_weights': [w_clean, w_stego],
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
        'arch': arch,
        'in_channels': in_channels,
        'img_size': img_size,
        'crop_mode': crop_mode,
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
    parser = argparse.ArgumentParser(description="Spatial DL (SRNet/ZhuNet) training pipeline")
    parser.add_argument("--train_manifest", type=str, default="data/processed/manifest_train.csv")
    parser.add_argument("--val_manifest", type=str, default="data/processed/manifest_val.csv")
    parser.add_argument("--model_out", type=str, default="models/spatial_srnet.pt")
    parser.add_argument("--arch", type=str, default="srnet", choices=["srnet", "zhunet"])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=12,
                        help="12 is the largest batch that fits this project's 4 GB laptop "
                             "GPU without spilling to host memory — see "
                             "tools/bench_throughput.py")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--img_size", type=int, default=256)
    parser.add_argument("--in_channels", type=int, default=3, choices=[1, 3])
    parser.add_argument("--crop_mode", type=str, default="topleft",
                        choices=["topleft", "center", "random"],
                        help="Crop window. 'topleft' is the default because this dataset "
                             "embeds from the top-left; a centre crop contains no evidence "
                             "at all for the ethereum/url_ip/powershell families.")
    parser.add_argument("--patience", type=int, default=6,
                        help="Early stopping patience in epochs of no val improvement")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--max_train_batches", type=int, default=None,
                        help="Cap training batches per epoch (smoke tests only)")
    parser.add_argument("--max_val_batches", type=int, default=None,
                        help="Cap validation batches per epoch (smoke tests only)")

    args = parser.parse_args()
    train_spatial_model(
        train_manifest=args.train_manifest,
        val_manifest=args.val_manifest,
        model_save_path=args.model_out,
        arch=args.arch,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        img_size=args.img_size,
        in_channels=args.in_channels,
        patience=args.patience,
        num_workers=args.num_workers,
        crop_mode=args.crop_mode,
        max_train_batches=args.max_train_batches,
        max_val_batches=args.max_val_batches,
    )
