
from pathlib import Path

import pandas as pd
import torch

from preprocess import ImageGPSDataset
from model import ImageGPSModel


# Google Drive dataset directory
root = Path(
    "/Users/laiwenhao/Library/CloudStorage/"
    "GoogleDrive-wenhao03@engineering.upenn.edu/"
    ".shortcut-targets-by-id/"
    "1yjOUhpOEeDQSUgpzgQ131ALs-CLDbvAw/"
    "Image2GPS"
)

train_csv = root / "train.csv"

# Calculate the reference point from training data only
df = pd.read_csv(train_csv)
origin_lat = float(df["Latitude"].median())
origin_lon = float(df["Longitude"].median())

print("Training images:", len(df))
print("Origin:", origin_lat, origin_lon)

# Select Apple GPU when available
device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

print("Device:", device)

# Create the dataset without training augmentation
dataset = ImageGPSDataset(
    csv_path=train_csv,
    data_root=root,
    training=False
)

image, true_gps = dataset[0]

# Create the pretrained model
model = ImageGPSModel(
    origin_lat=origin_lat,
    origin_lon=origin_lon,
    pretrained=True
).to(device)

model.eval()

# Add the batch dimension
image = image.unsqueeze(0).to(device)

# Test the forward pass
with torch.inference_mode():
    predicted_gps = model(image)

print("Input shape:", image.shape)
print("Output shape:", predicted_gps.shape)
print("True GPS:", true_gps)
print("Predicted GPS:", predicted_gps.cpu())
