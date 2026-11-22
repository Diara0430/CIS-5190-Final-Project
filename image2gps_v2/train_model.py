"""Train and select the Image2GPS regression checkpoint by Haversine error."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet18_Weights

from eval_project_a import compute_metrics
from model import Model, encode_coordinates
from preprocess import image_transform, load_image, read_rows


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class GPSDataset(Dataset):
    def __init__(self, csv_path, training=False):
        self.rows = read_rows(csv_path)
        self.transform = image_transform(training)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        path, target = self.rows[index]
        return load_image(path, self.transform), torch.tensor(target, dtype=torch.float64)


def initialize_backbone(backbone, init):
    if init == "random":
        return
    if init == "imagenet":
        weights = ResNet18_Weights.DEFAULT.get_state_dict(progress=True, check_hash=True)
    else:
        path = PROJECT_ROOT / "tested baseline" / "model.pth"
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        weights = {key.removeprefix("backbone.backbone."): value for key, value in checkpoint.items()}
    features = {key: value for key, value in weights.items() if not key.startswith("fc.")}
    missing, unexpected = backbone.load_state_dict(features, strict=False)
    if set(missing) != {"fc.weight", "fc.bias"} or unexpected:
        raise ValueError(f"Backbone weights do not match ResNet-18: {missing=}, {unexpected=}")


def train_epoch(model, loader, optimizer, device, freeze_backbone):
    model.train()
    if freeze_backbone:
        model.backbone.eval()
    criterion = nn.SmoothL1Loss(beta=0.2)
    total_loss = 0.0
    for images, degrees in loader:
        images, degrees = images.to(device), degrees.to(device)
        optimizer.zero_grad(set_to_none=True)
        predictions = model.backbone(images)
        loss = criterion(predictions, encode_coordinates(degrees).to(predictions.dtype))
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(images)
    return total_loss / len(loader.dataset)


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    predictions, actual = [], []
    for images, targets in loader:
        predictions.extend(model(images.to(device)).cpu().tolist())
        actual.extend(targets.tolist())
    return compute_metrics(predictions, actual)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", type=Path, default=PROJECT_ROOT / "data/processed/v1/train.csv")
    parser.add_argument("--val-csv", type=Path, default=PROJECT_ROOT / "data/processed/v1/val.csv")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "runs/resnet18/model.pth")
    parser.add_argument("--init", choices=("imagenet", "course", "random"), default="imagenet")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--freeze-backbone", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads) < 1 or args.lr <= 0:
        parser.error("Epochs, batch size, CPU threads and learning rate must be positive")
    if args.init == "random" and args.freeze_backbone:
        parser.error("Freezing the backbone requires pretrained features")

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    training_data = GPSDataset(args.train_csv, training=True)
    validation_data = GPSDataset(args.val_csv)
    if len(training_data) < 2:
        parser.error("At least two training images are required")
    batch_size = min(len(training_data), max(2, args.batch_size))
    train_loader = DataLoader(training_data, batch_size=batch_size, shuffle=True,
                              drop_last=len(training_data) % batch_size == 1)
    val_loader = DataLoader(validation_data, batch_size=args.batch_size)

    model = Model()
    initialize_backbone(model.backbone, args.init)
    if args.freeze_backbone:
        model.backbone.requires_grad_(False)
        model.backbone.fc.requires_grad_(True)
    model.to(device)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    log_path = args.output.with_suffix(".metrics.jsonl")
    best_distance = math.inf
    mean_training_gps = torch.tensor([target for _, target in training_data.rows], dtype=torch.float64).mean(dim=0).tolist()
    validation_gps = [target for _, target in validation_data.rows]
    constant = compute_metrics([mean_training_gps] * len(validation_data), validation_gps)
    print(f"{device=} train={len(training_data)} val={len(validation_data)} init={args.init}", flush=True)
    print(f"Training-mean GPS baseline: {constant['avg_distance_m']:.2f} m", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        for epoch in range(1, args.epochs + 1):
            loss = train_epoch(model, train_loader, optimizer, device, args.freeze_backbone)
            metrics = evaluate(model, val_loader, device)
            scheduler.step()
            improved = metrics["avg_distance_m"] < best_distance
            if improved:
                best_distance = metrics["avg_distance_m"]
                temporary = args.output.with_suffix(args.output.suffix + ".tmp")
                torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, temporary)
                temporary.replace(args.output)
            result = {"epoch": epoch, "train_loss": loss, "best": improved, **metrics}
            print(json.dumps(result), flush=True)
            log.write(json.dumps(result) + "\n")
            log.flush()
    print(f"Best validation mean Haversine: {best_distance:.2f} m. Saved {args.output}")


if __name__ == "__main__":
    main()
