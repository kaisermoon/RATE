import os
import pandas as pd
import numpy as np
import torch
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from PIL import Image


# 自定义多模态数据集
class MultiModalDataset(Dataset):
    def __init__(self, df, image_dir, transform=None, is_test=False, scaler=None, Label_Name="DAS28-ESR", is_classification=False):
        self.df = df
        self.image_dir = image_dir
        self.transform = transform
        self.is_test = is_test
        self.is_classification = is_classification

        # 物理特征处理
        self.features = df.iloc[:, -56:].values
        
        self.scaler = scaler
        if not is_test:
            self.scaler = StandardScaler()
            self.features = self.scaler.fit_transform(self.features)
        else:
            # 使用训练集传入的scaler
            self.scaler = scaler
            self.features = self.scaler.transform(self.features)
        # 标签处理
        self.labels = df[Label_Name].values

        self.image_names = df["图片名称"].values

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_name = self.image_names[idx]
        # 尝试不同图片扩展名

        img_path = os.path.join(self.image_dir, img_name)
        if os.path.exists(img_path):
            pass
        else:
            # 如果找不到图片，使用占位符
            print(f"Image {img_name} not found, using placeholder.")
            img_path = os.path.join(self.image_dir, "placeholder.jpg")

        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        features = torch.tensor(self.features[idx], dtype=torch.float32)

        if self.is_test:
            if self.is_classification:
                label = torch.tensor(self.labels[idx], dtype=torch.long)
                return image, features, label, img_name
            else:

                return image, features, img_name

        else:
            if self.is_classification:
                label = torch.tensor(self.labels[idx], dtype=torch.long)
            else:
                label = torch.tensor(self.labels[idx], dtype=torch.float32)
            return image, features, label


