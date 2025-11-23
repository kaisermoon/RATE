import os
import pandas as pd
import numpy as np
import torch
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from PIL import Image


class PretrainedDataset(Dataset):
    def __init__(self, img_dir, split="train", test_size=0.2, random_state=42, transform=None):
        """
        初始化数据集

        :param img_dir: 图片目录

        :param split: 数据集类型 ('train'/'test')
        :param test_size: 测试集比例
        :param random_state: 随机种子
        :param transform: 图像预处理变换

        """

        self.img_dir = img_dir
        self.samples = []  # 存储所有样本
        # 把img_dir下的所有图片路径保存到samples列表中
        for file_name in os.listdir(img_dir):
            if file_name.endswith(".png") or file_name.endswith(".jpg"):
                file_path = os.path.join(img_dir, file_name)
                self.samples.append(file_path)

        self.transform = transform
        self.split = split

        train_samples, test_samples = train_test_split(self.samples, test_size=test_size, random_state=random_state)
        
        self.samples = train_samples if self.split == "train" else test_samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        img = Image.open(sample).convert("RGB")
        if self.transform:
            img = self.transform(img)

        return img
