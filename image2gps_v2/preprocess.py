"""Course-compatible preprocessing for Image2GPS."""

from __future__ import annotations

import csv
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torchvision import transforms


IMAGE_SIZE = (224, 224)
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)
PAD_COLOR = (124, 116, 104)


def read_rows(csv_path):
    csv_path = Path(csv_path)
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        image_col = next((key for key in ("image_path", "filepath", "image", "path", "file_name") if key in fields), None)
        lat_col = next((key for key in ("Latitude", "latitude", "lat") if key in fields), None)
        lon_col = next((key for key in ("Longitude", "longitude", "lon") if key in fields), None)
        if image_col is None or lat_col is None or lon_col is None:
            raise ValueError(f"Expected image, latitude and longitude columns in {csv_path}")
        rows = [(csv_path.parent / row[image_col], (float(row[lat_col]), float(row[lon_col]))) for row in reader]
    if not rows:
        raise ValueError(f"No image rows in {csv_path}")
    return rows


def image_transform(training=False):
    operations = []
    if training:
        operations.append(transforms.ColorJitter(brightness=0.16, contrast=0.16, saturation=0.12))
    operations.extend([transforms.ToTensor(), transforms.Normalize(IMAGE_MEAN, IMAGE_STD)])
    return transforms.Compose(operations)


def load_image(image_path, transform):
    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        image = ImageOps.pad(image, IMAGE_SIZE, method=Image.Resampling.BILINEAR, color=PAD_COLOR)
    return transform(image)


def prepare_data(csv_path):
    """Return one 224 × 224 input per CSV row, in order, and raw [lat, lon] labels."""
    rows = read_rows(csv_path)
    transform = image_transform()
    images = [load_image(path, transform) for path, _ in rows]
    labels = torch.tensor([target for _, target in rows], dtype=torch.float64)
    return images, labels
