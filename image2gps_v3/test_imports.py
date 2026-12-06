import time

start = time.perf_counter()

print("1. Testing pathlib...", flush=True)
from pathlib import Path
print("Pathlib OK", flush=True)

print("2. Testing pandas...", flush=True)
import pandas as pd
print("Pandas OK", flush=True)

print("3. Testing PIL...", flush=True)
from PIL import Image, ImageOps
print("PIL OK", flush=True)

print("4. Testing torch...", flush=True)
import torch
print("Torch OK:", torch.__version__, flush=True)

print("5. Testing torchvision...", flush=True)
from torchvision import transforms
print("Torchvision OK", flush=True)

print("6. Testing preprocess...", flush=True)
from preprocess import ImageGPSDataset
print("Preprocess OK", flush=True)

print("Total import time:", time.perf_counter() - start)