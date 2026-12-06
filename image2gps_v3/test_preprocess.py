import time

print("Step 1: Starting", flush=True)

start = time.perf_counter()

from pathlib import Path
from preprocess import ImageGPSDataset

print("Step 2: Imports completed", flush=True)

root = Path(
    "/Users/laiwenhao/Library/CloudStorage/"
    "GoogleDrive-wenhao03@engineering.upenn.edu/"
    ".shortcut-targets-by-id/"
    "1yjOUhpOEeDQSUgpzgQ131ALs-CLDbvAw/"
    "Image2GPS"
)

csv_path = root / "train.csv"

if not csv_path.exists():
    csv_path = root / "train.csv"

print("Step 3: CSV exists:", csv_path.exists(), flush=True)

dataset = ImageGPSDataset(
    csv_path=csv_path,
    data_root=root,
    training=False
)

print("Step 4: Dataset created", flush=True)
print("Dataset size:", len(dataset), flush=True)

image, gps = dataset[0]

print("Step 5: Image loaded!", flush=True)
print("Image shape:", image.shape)
print("GPS:", gps)
print("Total time:", time.perf_counter() - start)