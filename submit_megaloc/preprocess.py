from __future__ import annotations

import math
from pathlib import Path
from typing import List, Tuple

import pandas as pd
import torch
from PIL import Image, ImageOps
from torchvision import transforms

IMAGE_MEAN = [0.485, 0.456, 0.406]
IMAGE_STD = [0.229, 0.224, 0.225]
IMAGE_SIZE = (224, 224)

# ---------------------------------------------------------------------------
# Local metric coordinate system (meters) centered on the Penn test region.
# The model is trained to predict (x_east, y_north) / TARGET_SCALE_M.
# NOTE: these constants are duplicated in model.py. Keep them identical.
# ---------------------------------------------------------------------------
LAT0 = 39.951938629150390
LON0 = -75.19157409667969
EARTH_RADIUS_M = 6_371_000.0
M_PER_DEG_LAT = EARTH_RADIUS_M * math.pi / 180.0
M_PER_DEG_LON = M_PER_DEG_LAT * math.cos(math.radians(LAT0))
TARGET_SCALE_M = 100.0


def latlon_to_xy(lat, lon):
    """degrees -> meters (east, north). Works on floats, numpy arrays, tensors."""
    return (lon - LON0) * M_PER_DEG_LON, (lat - LAT0) * M_PER_DEG_LAT


def xy_to_latlon(x, y):
    """meters (east, north) -> degrees (lat, lon)."""
    return LAT0 + y / M_PER_DEG_LAT, LON0 + x / M_PER_DEG_LON


def get_inference_transform() -> transforms.Compose:
    """Deterministic preprocessing used at inference time (224x224, MegaLoc input)."""
    return transforms.Compose(
        [
            transforms.Resize(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGE_MEAN, std=IMAGE_STD),
        ]
    )


def load_image(path) -> Image.Image:
    """
    Open an image upright as RGB. Every training photo is portrait once its EXIF
    orientation is applied (1242 of 1244 are stored sideways with orientation 6).
    If a copy has lost its EXIF tag, it arrives as landscape; rotate it 90 degrees
    clockwise, which is what orientation 6 means, so the model sees it upright.
    """
    img = _open_rgb(path)
    if img.width > img.height:
        img = img.transpose(Image.Transpose.ROTATE_270)
    return img


def _open_rgb(path) -> Image.Image:
    """
    Open an image as RGB, applying the EXIF orientation tag.
    JPEG draft mode makes decoding of large phone photos much faster
    (decodes at reduced size, still >= 2x the target resolution).
    """
    try:
        with Image.open(path) as img:
            if img.format == "JPEG":
                img.draft("RGB", (IMAGE_SIZE[0] * 2, IMAGE_SIZE[1] * 2))
            img = ImageOps.exif_transpose(img)
            return img.convert("RGB")
    except Exception:
        import cv2  # fallback decoder (allowed library)
        arr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if arr is None:
            raise
        return Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))


def _locate_csv(path: Path) -> Path:
    if path.is_file():
        if path.suffix.lower() != ".csv":
            raise ValueError(f"Expected a CSV file, got {path}")
        return path

    candidates = sorted(path.glob("*.csv"))
    if not candidates:
        candidates = sorted(path.rglob("*.csv"))
    if not candidates:
        raise FileNotFoundError(f"No CSV file found under {path}")
    return candidates[0]


def _resolve_column(columns: List[str], aliases: List[str]) -> str:
    for alias in aliases:
        if alias in columns:
            return alias
    raise KeyError(f"Could not find any of the columns {aliases} in {columns}")


_NAME_INDEX: dict = {}


def _index_images(base: Path) -> dict:
    """basename (lower case) -> path, for every file under base (built once per folder)."""
    key = str(base)
    if key not in _NAME_INDEX:
        index = {}
        try:
            for p in base.rglob("*"):
                if p.is_file():
                    index.setdefault(p.name.lower(), p)
        except OSError:
            pass
        _NAME_INDEX[key] = index
    return _NAME_INDEX[key]


def _find_image(raw: str, root: Path) -> Path:
    """
    Resolve the CSV's image entry to a file on disk. Tries the path as given,
    relative to the CSV folder, relative to the working directory, then the bare
    file name anywhere under the CSV folder (and its parent). The hidden test CSV
    may list paths from another machine or only file names.
    """
    raw = raw.strip().replace("\\", "/")
    p = Path(raw)
    candidates = [p] if p.is_absolute() else [root / p, Path.cwd() / p]
    for c in candidates:
        if c.is_file():
            return c.resolve()
    name = p.name.lower()
    for base in (root, root.parent):
        hit = _index_images(base).get(name)
        if hit is not None:
            return hit.resolve()
    return candidates[0]


def read_records(path: str) -> List[Tuple[str, float, float]]:
    """
    Read a directory (or CSV file) and return one (abs_image_path, lat, lon)
    tuple per CSV row, in CSV order. No rows are filtered or reordered.
    """
    csv_path = _locate_csv(Path(path))
    df = pd.read_csv(csv_path)
    columns = df.columns.tolist()
    image_col = _resolve_column(columns, ["image_path", "filepath", "image", "path", "file_name"])
    lat_col = _resolve_column(columns, ["Latitude", "latitude", "lat"])
    lon_col = _resolve_column(columns, ["Longitude", "longitude", "lon"])

    root = csv_path.parent
    records: List[Tuple[str, float, float]] = []
    for _, row in df.iterrows():
        image_path = _find_image(str(row[image_col]), root)
        records.append((str(image_path), float(row[lat_col]), float(row[lon_col])))
    if not records:
        raise ValueError(f"No samples found in {csv_path}")
    return records


def prepare_data(csv_path: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Leaderboard entry point.

    Returns:
        X: float32 tensor (N, 3, 224, 224), one entry per CSV row, same order.
        y: float64 tensor (N, 2) with RAW [lat, lon] in degrees
           (all zeros on the hidden test set; never used by the model).
    """
    transform = get_inference_transform()
    inputs: List[torch.Tensor] = []
    targets: List[List[float]] = []

    failed = 0
    records = read_records(csv_path)
    for image_path, lat, lon in records:
        try:
            image = load_image(image_path)
        except Exception as exc:  # never drop a row: the backend expects N outputs
            failed += 1
            print(f"[prepare_data] WARNING: cannot read {image_path}: {exc}. Using a gray image.")
            image = Image.new("RGB", IMAGE_SIZE, (128, 128, 128))
        inputs.append(transform(image))
        targets.append([lat, lon])

    # If (almost) nothing could be read, every prediction would be the same point.
    # Fail loudly instead of returning a meaningless score.
    if failed > 0.5 * len(records):
        raise RuntimeError(f"prepare_data: could not read {failed}/{len(records)} images "
                           f"(e.g. {records[0][0]}); check image paths / formats")

    return torch.stack(inputs), torch.tensor(targets, dtype=torch.float64)
