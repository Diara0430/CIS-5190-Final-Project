from pathlib import Path
import math
import time

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from preprocess import ImageGPSDataset
from model import ImageGPSModel


DATA_ROOT = Path(
    '/Users/laiwenhao/Library/CloudStorage/'
    'GoogleDrive-wenhao03@engineering.upenn.edu/'
    '.shortcut-targets-by-id/'
    '1yjOUhpOEeDQSUgpzgQ131ALs-CLDbvAw/'
    'Image2GPS'
)
CHECKPOINT = Path(__file__).resolve().parent / 'checkpoints' / 'resnet50_best.pth'

BATCH_SIZE = 16
SCALE_M = 100.0
METERS_PER_LAT = 111195.0
TRAIN_LOG_EVERY = 5
VAL_LOG_EVERY = 4


def gps_to_xy(gps, origin_lat, origin_lon):
    # Compute small coordinate differences in float64 on the CPU.
    lat = gps[:, 0].double()
    lon = gps[:, 1].double()
    east = (lon - origin_lon) * METERS_PER_LAT * math.cos(math.radians(origin_lat))
    north = (lat - origin_lat) * METERS_PER_LAT
    return torch.stack([east, north], dim=1).div(SCALE_M).float()


def xy_to_gps(xy, origin_lat, origin_lon):
    # Convert predictions to GPS using float64 for evaluation.
    xy = xy.detach().cpu().double()
    lat = origin_lat + xy[:, 1] * SCALE_M / METERS_PER_LAT
    lon = origin_lon + xy[:, 0] * SCALE_M / (
        METERS_PER_LAT * math.cos(math.radians(origin_lat))
    )
    return torch.stack([lat, lon], dim=1)


def haversine_m(pred, true):
    # Inputs: [latitude, longitude] in degrees.
    lat1, lon1 = torch.deg2rad(pred).unbind(dim=1)
    lat2, lon2 = torch.deg2rad(true).unbind(dim=1)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = (torch.sin(dlat / 2) ** 2
         + torch.cos(lat1) * torch.cos(lat2) * torch.sin(dlon / 2) ** 2)
    return 2 * 6371000.0 * torch.asin(torch.sqrt(a.clamp(0.0, 1.0)))


def train_one_epoch(model, loader, optimizer, criterion, device,
                    origin_lat, origin_lon, stage_name, epoch, epochs):
    model.train()
    # Keep pretrained BatchNorm statistics fixed in both training stages.
    model.backbone.eval()

    total_loss = 0.0
    processed = 0
    start = time.perf_counter()

    print(
        f'[{stage_name} {epoch}/{epochs}] Training started: '
        f'{len(loader)} batches. Loading the first batch...',
        flush=True
    )

    for batch_idx, (images, gps) in enumerate(loader, start=1):
        # Load images from Google Drive, then move them to the selected device.
        images = images.to(device)
        targets = gps_to_xy(gps, origin_lat, origin_lon).to(device)

        optimizer.zero_grad(set_to_none=True)
        predictions = model.forward_xy(images)
        loss = criterion(predictions, targets)
        loss.backward()
        optimizer.step()

        count = images.size(0)
        total_loss += loss.item() * count
        processed += count

        if (batch_idx == 1 or batch_idx % TRAIN_LOG_EVERY == 0
                or batch_idx == len(loader)):
            elapsed = time.perf_counter() - start
            print(
                f'[{stage_name} {epoch}/{epochs}] '
                f'Train batch {batch_idx}/{len(loader)} '
                f'({batch_idx / len(loader):.0%}) | '
                f'Avg loss={total_loss / processed:.4f} | '
                f'Elapsed={elapsed:.1f}s',
                flush=True
            )

    return total_loss / processed


@torch.inference_mode()
def validate(model, loader, device, origin_lat, origin_lon,
             stage_name, epoch, epochs):
    model.eval()
    errors = []
    start = time.perf_counter()

    print(
        f'[{stage_name} {epoch}/{epochs}] Validation started: '
        f'{len(loader)} batches.',
        flush=True
    )

    for batch_idx, (images, gps) in enumerate(loader, start=1):
        xy = model.forward_xy(images.to(device))
        pred_gps = xy_to_gps(xy, origin_lat, origin_lon)
        errors.append(haversine_m(pred_gps, gps.double().cpu()))

        if (batch_idx == 1 or batch_idx % VAL_LOG_EVERY == 0
                or batch_idx == len(loader)):
            print(
                f'[{stage_name} {epoch}/{epochs}] '
                f'Val batch {batch_idx}/{len(loader)} '
                f'({batch_idx / len(loader):.0%}) | '
                f'Elapsed={time.perf_counter() - start:.1f}s',
                flush=True
            )

    all_errors = torch.cat(errors)
    return all_errors.mean().item(), all_errors.median().item()


def run_stage(name, epochs, model, loader, val_loader, optimizer, criterion,
              device, origin_lat, origin_lon, best_error):
    no_improvement = 0

    print(f'\n========== {name}: {epochs} epochs ==========', flush=True)
    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()

        loss = train_one_epoch(
            model, loader, optimizer, criterion, device,
            origin_lat, origin_lon, name, epoch, epochs
        )
        mean_error, median_error = validate(
            model, val_loader, device, origin_lat, origin_lon,
            name, epoch, epochs
        )

        elapsed = time.perf_counter() - epoch_start
        print(
            f'{name} | Epoch {epoch}/{epochs} DONE | '
            f'Loss={loss:.4f} | Mean={mean_error:.2f}m | '
            f'Median={median_error:.2f}m | Time={elapsed:.1f}s',
            flush=True
        )

        if mean_error < best_error:
            best_error = mean_error
            no_improvement = 0
            torch.save({
                'model_state_dict': model.state_dict(),
                'origin_lat': origin_lat,
                'origin_lon': origin_lon,
                'val_mean_m': mean_error,
                'stage': name,
                'epoch': epoch,
            }, CHECKPOINT)
            print(f'  Saved best model: {CHECKPOINT}', flush=True)
        else:
            no_improvement += 1
            print(f'  No improvement: {no_improvement}/3', flush=True)
            if no_improvement >= 3:
                print(f'  Early stopping in {name}.', flush=True)
                break

    return best_error


def main():
    torch.manual_seed(42)
    start = time.perf_counter()

    train_csv = DATA_ROOT / 'train.csv'
    val_csv = DATA_ROOT / 'val.csv'

    print('Step 1: Checking training and validation CSV files...', flush=True)
    if not train_csv.is_file() or not val_csv.is_file():
        raise FileNotFoundError('Expected train.csv and val.csv inside Image2GPS')

    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)
    overlap = set(train_df['image_path']) & set(val_df['image_path'])
    if overlap:
        raise ValueError(f'Train/validation share {len(overlap)} image paths')
    if train_df.empty or val_df.empty:
        raise ValueError('Train or validation CSV is empty')

    origin_lat = float(train_df['Latitude'].median())
    origin_lon = float(train_df['Longitude'].median())
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f'Train={len(train_df)}, Val={len(val_df)}, Device={device}', flush=True)
    print(f'Origin=({origin_lat}, {origin_lon})', flush=True)

    print('Step 2: Creating datasets and DataLoaders...', flush=True)
    train_data = ImageGPSDataset(train_csv, data_root=DATA_ROOT, training=True)
    val_data = ImageGPSDataset(val_csv, data_root=DATA_ROOT, training=False)
    # Zero worker processes is safer for Google Drive streamed files on macOS.
    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    print('Step 3: Initializing pretrained ResNet-50...', flush=True)
    model = ImageGPSModel(origin_lat, origin_lon, pretrained=True).to(device)
    print('Model ready.', flush=True)
    criterion = nn.SmoothL1Loss(beta=0.25)
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    best_error = float('inf')

    # Stage 1: train only the new regression head.
    model.freeze_backbone()
    optimizer = torch.optim.AdamW(
        model.regression_head.parameters(), lr=3e-4, weight_decay=1e-4
    )
    best_error = run_stage(
        'Head', 5, model, train_loader, val_loader,
        optimizer, criterion, device, origin_lat, origin_lon, best_error
    )

    # Resume from the best Stage 1 checkpoint before fine-tuning.
    print('\nLoading the best Stage 1 checkpoint...', flush=True)
    checkpoint = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])

    # Stage 2: fine-tune layer4 and regression head.
    model.unfreeze_layer4()
    optimizer = torch.optim.AdamW([
        {'params': model.backbone.layer4.parameters(), 'lr': 1e-5},
        {'params': model.regression_head.parameters(), 'lr': 1e-4},
    ], weight_decay=1e-4)
    best_error = run_stage(
        'Fine-tune', 10, model, train_loader, val_loader,
        optimizer, criterion, device, origin_lat, origin_lon, best_error
    )

    print(f'\nBest mean validation error: {best_error:.2f} m', flush=True)
    print(f'Checkpoint: {CHECKPOINT}', flush=True)
    print(f'Total training time: {(time.perf_counter() - start) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
