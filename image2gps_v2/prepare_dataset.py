"""Build a labeled Image2GPS dataset from original photos with GPS EXIF."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from PIL import ExifTags, Image, ImageOps


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".heic", ".heif"}
PROJECT_ROOT = Path(__file__).resolve().parent.parent
METERS_PER_DEGREE = math.pi * 6_371_000 / 180
FIELDS = [
    "file_name", "Latitude", "Longitude", "collector", "source_file",
    "capture_time", "gps_accuracy_m", "block_id", "split",
]


def decimal_degrees(values, direction, positive, negative):
    if isinstance(direction, bytes):
        direction = direction.decode("ascii").rstrip("\x00")
    if direction not in {positive, negative}:
        raise ValueError("Invalid GPS direction")
    degrees, minutes, seconds = map(float, values)
    coordinate = degrees + minutes / 60 + seconds / 3600
    return -coordinate if direction == negative else coordinate


def build_images(raw_dir: Path, staging: Path):
    rows, rejected = [], []
    seen = set()
    for source in sorted(raw_dir.rglob("*")):
        if not source.is_file() or source.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        relative = source.relative_to(raw_dir)
        try:
            with Image.open(source) as original:
                exif = original.getexif()
                gps = exif.get_ifd(ExifTags.IFD.GPSInfo)
                if not {1, 2, 3, 4} <= gps.keys():
                    raise ValueError("GPS tags missing")
                latitude = decimal_degrees(gps[2], gps[1], "N", "S")
                longitude = decimal_degrees(gps[4], gps[3], "E", "W")
                if not (-90 <= latitude <= 90 and -180 <= longitude <= 180) or (latitude, longitude) == (0, 0):
                    raise ValueError("Invalid GPS coordinates")
                capture_time = exif.get_ifd(ExifTags.IFD.Exif).get(36867) or exif.get(306, "")
                accuracy = float(gps[31]) if gps.get(31) is not None else None
                original.draft("RGB", (512, 512))
                image = ImageOps.exif_transpose(original).convert("RGB")
                image.thumbnail((512, 512), Image.Resampling.LANCZOS)
        except (OSError, ValueError, TypeError, ArithmeticError, Image.DecompressionBombError) as exc:
            rejected.append({"source_file": relative.as_posix(), "reason": str(exc)})
            continue

        fingerprint = (image.size, hashlib.sha256(image.tobytes()).digest())
        if fingerprint in seen:
            rejected.append({"source_file": relative.as_posix(), "reason": "Duplicate image pixels"})
            continue
        seen.add(fingerprint)

        image_path = Path("images") / relative.with_name(relative.name + ".jpg")
        destination = staging / image_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        image.save(destination, quality=92)
        rows.append({
            "file_name": image_path.as_posix(),
            "Latitude": latitude,
            "Longitude": longitude,
            "collector": relative.parts[0] if len(relative.parts) > 1 else "unassigned",
            "source_file": relative.as_posix(),
            "capture_time": capture_time,
            "gps_accuracy_m": accuracy,
        })
    return rows, rejected


def assign_splits(rows, block_m, guard_m, val_fraction, seed):
    if len(rows) < 2:
        raise ValueError("At least two photos with usable GPS are required")
    origin_lat = min(row["Latitude"] for row in rows)
    origin_lon = min(row["Longitude"] for row in rows)
    longitude_scale = METERS_PER_DEGREE * math.cos(math.radians(origin_lat))
    points = [
        ((row["Longitude"] - origin_lon) * longitude_scale,
         (row["Latitude"] - origin_lat) * METERS_PER_DEGREE)
        for row in rows
    ]
    blocks = defaultdict(list)
    for i, (x, y) in enumerate(points):
        block = (math.floor(x / block_m), math.floor(y / block_m))
        blocks[block].append(i)
        rows[i]["block_id"] = f"{block[0]}_{block[1]}"
    if len(blocks) < 2:
        raise ValueError("Photos occupy one spatial block. Add more coverage or use smaller blocks.")

    candidates = sorted(blocks)
    random.Random(seed).shuffle(candidates)
    goal = max(1, round(len(rows) * val_fraction))
    validation = set()
    while candidates:
        block = min(candidates, key=lambda key: abs(goal - len(validation) - len(blocks[key])))
        total = len(validation) + len(blocks[block])
        if validation and abs(goal - total) >= abs(goal - len(validation)):
            break
        validation.update(blocks[block])
        candidates.remove(block)

    validation_points = [points[i] for i in validation]
    for i, (x, y) in enumerate(points):
        if i in validation:
            rows[i]["split"] = "val"
        elif any((x - vx) ** 2 + (y - vy) ** 2 < guard_m ** 2 for vx, vy in validation_points):
            rows[i]["split"] = "guard"
        else:
            rows[i]["split"] = "train"
    if not any(row["split"] == "train" for row in rows):
        raise ValueError("No training photos remain after the spatial buffer. Revisit coverage or split settings.")


def write_csv(path, fieldnames, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=PROJECT_ROOT / "data/raw")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "data/processed/v1")
    parser.add_argument("--block-m", type=float, default=30)
    parser.add_argument("--guard-m", type=float, default=8)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not args.raw.is_dir():
        parser.error(f"Raw image directory does not exist: {args.raw}")
    if not (args.block_m > 0 and args.guard_m >= 0 and 0 < args.val_fraction < 1):
        parser.error("Use a positive block size, a nonnegative guard, and a validation fraction between 0 and 1")
    if args.output.exists() or args.output.resolve().is_relative_to(args.raw.resolve()):
        parser.error("Choose a new output directory outside the raw image directory")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temporary:
        staging = Path(temporary) / "dataset"
        staging.mkdir()
        rows, rejected = build_images(args.raw, staging)
        assign_splits(rows, args.block_m, args.guard_m, args.val_fraction, args.seed)
        write_csv(staging / "manifest.csv", FIELDS, rows)
        for split in ("train", "val"):
            write_csv(staging / f"{split}.csv", FIELDS, [row for row in rows if row["split"] == split])
        write_csv(staging / "rejected.csv", ["source_file", "reason"], rejected)
        summary = {
            "accepted": len(rows),
            "by_split": dict(Counter(row["split"] for row in rows)),
            "by_collector": dict(Counter(row["collector"] for row in rows)),
            "gps_accuracy_over_30_m": sum((row["gps_accuracy_m"] or 0) > 30 for row in rows),
            "rejected": len(rejected),
            "seed": args.seed,
            "block_m": args.block_m,
            "guard_m": args.guard_m,
            "target_val_fraction": args.val_fraction,
        }
        (staging / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        staging.rename(args.output)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
