
from pathlib import Path

import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms


IMAGE_SIZE = (224, 224) #required
IMAGE_MEAN = (0.485, 0.456, 0.406) #preset value, because use the pretrained model 
IMAGE_STD = (0.229, 0.224, 0.225)


def image_transform(training=False): #trasnform the image into a tensor and normalize it
    # Apply augmentation only during training
    operations = [] #store the a list of operations to be applied to the image

    if training:
        operations.append(
            transforms.ColorJitter( #adjust the brightness, contrast, and saturation of the image
                brightness=0.15,
                contrast=0.15,
                saturation=0.10
            )
        )

    # Convert image pixels into normalized tensors
    operations.extend([
        transforms.ToTensor(), #convert the image to a tensor, so the neural network can process it
        transforms.Normalize(IMAGE_MEAN, IMAGE_STD) #normalize the tensor, so data is in a similar range as the pretrained model, to improve convergence and performance
    ])

    return transforms.Compose(operations) #organize into a single operation, so it can be applied to the image in one step


class ImageGPSDataset(Dataset):
    def __init__(self, csv_path, data_root=None, training=False):
        self.csv_path = Path(csv_path)
        if data_root is not None:
            self.data_root = Path(data_root) #image data foler
        else:
            self.data_root = self.csv_path.parent

        self.df = pd.read_csv(self.csv_path) #read the CSV file into a pandas dataframe, which will store the image paths and GPS coordinates
        self.transform = image_transform(training) #transform the image into a tensor and normalize it, so it can be used as input to the neural network

    def __len__(self):
        # Return the number of images
        return len(self.df)

    def __getitem__(self, index):
        # Get image path and GPS label
        row = self.df.iloc[index]

        relative_path = Path(row["image_path"]) #the relative path

        # Resolve the original image location
        if relative_path.is_absolute(): #/Image2GPS/A/IMG_6954.JPG is absolute, but A/IMG_6954.JPG is relative
            image_path = relative_path
        else:
            candidates = [
                self.data_root / relative_path,
                self.csv_path.parent / relative_path,
                self.csv_path.parent.parent / relative_path
            ]
            image_path = candidates[0]

            for p in candidates:
                if p.is_file(): #
                    image_path = p
                    break

        # Read image and correct EXIF orientation
        with Image.open(image_path) as img:
            image = ImageOps.exif_transpose(img).convert("RGB") #correct the orientation of the image based on the EXIF data, and convert it to RGB format

            # Preserve aspect ratio using padding
            image = ImageOps.pad( #resize and pad the image to preserve the aspect ratio
                image,
                IMAGE_SIZE,
                method=Image.Resampling.BILINEAR #four neighbor interpolation, which is a good balance between speed and quality
            )

        image = self.transform(image) #convert image to a normalized tensor

        gps = torch.tensor( # Keep GPS labels in raw degrees
            [row["Latitude"], row["Longitude"]],
            dtype=torch.float64
        )

        return image, gps


def prepare_data(csv_path):
    # Course leaderboard interface
    dataset = ImageGPSDataset(csv_path, training=False)

    images = [] #store the images as normalized tensors
    labels = [] #gps labels

    for index in range(len(dataset)):
        image, gps = dataset[index] #when use [index], it will call the __getitem__ method of the dataset
        images.append(image)
        labels.append(gps)

    return images, torch.stack(labels) #use stack to make the labels into a singe tensor, which is easier  to use
