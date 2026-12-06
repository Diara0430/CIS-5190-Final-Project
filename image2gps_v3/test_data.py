from pathlib import Path
import pandas as pd
from PIL import Image

# Google Drive dataset location
DATA_ROOT = Path(
    "/Users/laiwenhao/Library/CloudStorage/"
    "GoogleDrive-wenhao03@engineering.upenn.edu/"
    ".shortcut-targets-by-id/"
    "1yjOUhpOEeDQSUgpzgQ131ALs-CLDbvAw/"
    "Image2GPS"
)

train_df = pd.read_csv(DATA_ROOT / "train.csv") #read training CSV

print("Training images:", len(train_df))

# Get the first image path
image_path = DATA_ROOT / train_df.iloc[0]["image_path"] #get the first image path from the training dataframe

print("Image path:", image_path)
print("Image exists:", image_path.exists()) #whether the image exists in the specified path

# Read image pixels
with Image.open(image_path) as image:
    rgb_image = image.convert("RGB")
    print("Image size:", rgb_image.size)
    print("Image mode:", rgb_image.mode)

# Read GPS label
print("Latitude:", train_df.iloc[0]["Latitude"]) #the data
print("Longitude:", train_df.iloc[0]["Longitude"])