import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from torchvision import transforms
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd
import os

from dataset.Pretrain_dataset import PretrainedDataset
from models.swin_transformer_v2 import SwinTransformerAutoEncoder
from models.resnet import ResNet50AutoEncoder

plt.rcParams["font.sans-serif"] = ["STSONG"]
plt.rcParams["axes.unicode_minus"] = False  # 解决负号显示问题


# 设置随机种子
def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# 混合损失函数（MSE + SSIM）
class ReconstructionLoss(nn.Module):
    def __init__(self, alpha=0.85):
        super().__init__()
        self.alpha = alpha
        self.mse = nn.L1Loss()

    def ssim(self, x, y, window_size=11, size_average=True):
        # 简化版SSIM实现
        C1 = (0.01 * 1) ** 2
        C2 = (0.03 * 1) ** 2

        mu_x = F.avg_pool2d(x, window_size, 1, window_size // 2, count_include_pad=False)
        mu_y = F.avg_pool2d(y, window_size, 1, window_size // 2, count_include_pad=False)

        sigma_x = F.avg_pool2d(x**2, window_size, 1, window_size // 2, count_include_pad=False) - mu_x**2
        sigma_y = F.avg_pool2d(y**2, window_size, 1, window_size // 2, count_include_pad=False) - mu_y**2
        sigma_xy = F.avg_pool2d(x * y, window_size, 1, window_size // 2, count_include_pad=False) - mu_x * mu_y

        ssim_map = ((2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)) / ((mu_x**2 + mu_y**2 + C1) * (sigma_x + sigma_y + C2))

        return 1 - ssim_map.mean() if size_average else 1 - ssim_map

    def forward(self, input, target):
        mse_loss = self.mse(input, target)
        ssim_loss = self.ssim(input, target)
        return self.alpha * ssim_loss + (1 - self.alpha) * mse_loss, mse_loss, ssim_loss


def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    running_mse = 0.0
    running_ssim = 0.0

    for images in dataloader:
        images = images.to(device)

        # 前向传播
        optimizer.zero_grad()
        reconstructions = model(images)

        # 计算损失
        loss, mse, ssim = criterion(reconstructions, images)

        # 反向传播
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        running_mse += mse.item() * images.size(0)
        running_ssim += ssim.item() * images.size(0)

    epoch_loss = running_loss / len(dataloader.dataset)
    epoch_mse = running_mse / len(dataloader.dataset)
    epoch_ssim = running_ssim / len(dataloader.dataset)

    return epoch_loss, epoch_mse, epoch_ssim


def evaluate(model, dataloader, criterion, device="cuda"):
    model.eval()
    running_loss = 0.0
    running_mse = 0.0
    running_ssim = 0.0

    with torch.no_grad():

        for images in dataloader:
            images = images.to(device)
            # 前向传播
            reconstructions = model(images)
            # 计算预测结果
            loss, mse, ssim = criterion(reconstructions, images)
            # 记录损失
            running_loss += loss.item() * images.size(0)
            running_mse += mse.item() * images.size(0)
            running_ssim += ssim.item() * images.size(0)

        epoch_loss = running_loss / len(dataloader.dataset)
        epoch_mse = running_mse / len(dataloader.dataset)
        epoch_ssim = running_ssim / len(dataloader.dataset)

    return epoch_loss, epoch_mse, epoch_ssim


if __name__ == "__main__":
    Image_Dir = "./data/images"  # 图片文件夹路径
    Epoches = 150
    Random_State = 42
    set_seed(Random_State)
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Output_Folder = "./Pretrain/vit_output_all_150_dim1024_384/"
    os.makedirs(Output_Folder, exist_ok=True)

    # 图像预处理 resnet->224, vit->192,384
    image_transform = transforms.Compose(
        [transforms.Resize((256, 256)), transforms.ToTensor(), transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])]
    )

    train_dataset = PretrainedDataset(
        img_dir=Image_Dir,
        split="train",
        transform=image_transform,
    )
    test_dataset = PretrainedDataset(
        img_dir=Image_Dir,
        split="test",
        transform=image_transform,
    )

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

    # 模型初始化
    # model = ResNet50AutoEncoder(img_size=224).to(device)
    model = SwinTransformerAutoEncoder().to(device)

    # 初始化损失函数
    criterion = ReconstructionLoss(alpha=0.75).to(device)

    # 优化器配置
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)

    # 学习率调度器
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=5,
    )

    # 训练循环
    # 训练日志
    history = {"train_loss": [], "train_mse": [], "train_ssim": [], "test_loss": [], "test_mse": [], "test_ssim": []}
    best_loss = float("inf")

    # 训练循环
    for epoch in range(Epoches):
        train_loss, train_mse, train_ssim = train_epoch(model, train_loader, criterion, optimizer, device)
        test_loss, test_mse, test_ssim = evaluate(model, test_loader, criterion, device)

        # 记录历史
        history["train_loss"].append(train_loss)
        history["train_mse"].append(train_mse)
        history["train_ssim"].append(train_ssim)
        history["test_loss"].append(test_loss)
        history["test_mse"].append(test_mse)
        history["test_ssim"].append(test_ssim)

        print(
            f"Epoch {epoch+1}: Train Loss={train_loss:.4f}, Train MSE={train_mse:.4f}, Train SSIM={train_ssim:.4f}, Test Loss={test_loss:.4f}, Test MSE={test_mse:.4f}, Test SSIM={test_ssim:.4f}"
        )

        # 保存最佳模型
        if test_loss < best_loss:
            best_loss = test_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "encoder_state_dict": model.encoder.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_loss": best_loss,
                    "epoch": epoch,
                },
                os.path.join(Output_Folder, "autoencoder_best_model.pth"),
            )
            print(f"Saved best model at epoch {epoch+1} with test loss {test_loss:.4f}")

    # 保存训练和验证损失到csv文件
    df_history = pd.DataFrame(
        {
            "train_loss": history["train_loss"],
            "train_mse": history["train_mse"],
            "train_ssim": history["train_ssim"],
            "test_loss": history["test_loss"],
            "test_mse": history["test_mse"],
            "test_ssim": history["test_ssim"],
        }
    )
    df_history.to_csv(os.path.join(Output_Folder, "training_history.csv"), index=False)
