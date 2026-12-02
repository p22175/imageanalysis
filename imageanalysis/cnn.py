import torch 
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
import cv2
import numpy as np

class cnnFeatureExtractor:
    def __init__(self, device="cpu"):

        self.device = device 

        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

        #afairoume to teleutaio classification layer 
        self.feature_extractor = nn.Sequential(*list(model.children())[:-2])
        self.feature_extractor.to(self.device)
        self.feature_extractor.eval()

        #proetoimasia data
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def preprocess(self, region):
        tensor = self.transform(region)
        tensor = tensor.unsqueeze(0)
        return tensor.to(self.device)
    
    def feature_extraction(self, region):

        with torch.no_grad():
            x = self.preprocess(region)
            feature_map = self.feature_extractor(x)

            pooled = torch.mean(feature_map, dim=[2,3])

            vector = pooled.squeeze().cpu().numpy()

        return vector 