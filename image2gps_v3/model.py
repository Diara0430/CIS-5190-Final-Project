
import math

import torch
from torch import nn
from torchvision.models import resnet50, ResNet50_Weights


class ImageGPSModel(nn.Module): #create the neural network model, which is a subclass of nn.Module
    def __init__(self, origin_lat, origin_lon, pretrained=True):
        super().__init__() #set up the basic structure of the model, call the constructor of the parent class nn.Module

        # Load a pretrained ResNet-50 backbone
        if pretrained:
            weights = ResNet50_Weights.IMAGENET1K_V2 #the weight that has been trained on a large dataset, which is initialized here
        else:
            weights = None

        self.backbone = resnet50(weights=weights) #use the weights to be the backbone network to extract features

        # Replace the original classification layer
        feature_dim = self.backbone.fc.in_features #the number of the input to the last layer of the backbone, which is the number of features extracted by the backbone
        self.backbone.fc = nn.Identity() #same as the the number of the input to the last layer of the backbone

        # Predict normalized local XY coordinates
        self.regression_head = nn.Sequential( #combine several layers
            nn.Linear(feature_dim, 256),
            nn.ReLU(), #introduce non-linearity
            nn.Dropout(0.2), #randomly set 20% of the input units to 0 during training to prevent overfitting
            nn.Linear(256, 2) #finally to predict the local XY coordinates, which is a 2D vector
        )

        # Save the GPS reference point as model buffers
        self.register_buffer( #set the buffer, which is not used for training, but will be saved and loaded with the model
            "origin",
            torch.tensor(
                [origin_lat, origin_lon],
                dtype=torch.float32
            )
        )

        meters_per_lat = 111195.0
        meters_per_lon = (
            meters_per_lat * math.cos(math.radians(origin_lat))
        )

        self.register_buffer(  #set the buffer, which is not used for training, but will be saved and loaded with the model
            "meters_per_degree",
            torch.tensor(
                [meters_per_lat, meters_per_lon],
                dtype=torch.float32
            )
        )

    def forward_xy(self, images):
        # Extract visual features
        features = self.backbone(images) #extract the features from the images using the backbone network

        # Output: [east / 100m, north / 100m]
        xy = self.regression_head(features) #use the features to predict the local XY coordinates, which is a 2D vector

        return xy

    def decode_gps(self, xy):
        # Convert normalized XY coordinates back to GPS
        east_m = xy[:, 0] * 100.0 #convert east, west
        north_m = xy[:, 1] * 100.0 #convert north, south

        latitude = (
            self.origin[0]
            + north_m / self.meters_per_degree[0]
        )

        longitude = (
            self.origin[1]
            + east_m / self.meters_per_degree[1]
        )

        return torch.stack(
            [latitude, longitude],
            dim=1
        )

    def forward(self, images): #input is image, output is the predicted GPS coordinates, can receive multiple images
        xy = self.forward_xy(images)
        return self.decode_gps(xy)

    def freeze_backbone(self): #partial optimization
        # Train only the regression head
        for param in self.backbone.parameters():
            param.requires_grad = False

        for param in self.regression_head.parameters():
            param.requires_grad = True #feature extraction can be updated

    def unfreeze_layer4(self):
        for param in self.backbone.layer4.parameters(): #fine-tune the final residual stage
            param.requires_grad = True
