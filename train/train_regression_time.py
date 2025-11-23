import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import os
from PIL import Image


from dataset.RA_time_dataset import TimeSeriesDataset

from models.swin_transformer_v2 import TimeMultimodal_Model as swin_model
from models.resnet import TimeMultimodal_Model as resnet_model

plt.rcParams["font.sans-serif"] = ["STSONG"]
plt.rcParams["axes.unicode_minus"] = False  # 解决负号显示问题


# 设置随机种子
def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


#############################
# 3. 模型训练与评估
#############################


def train(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    for sample in loader:
        past_images, past_features, labels = (
            sample["past_img"],
            sample["past_features"],
            sample["label"],
        )
        past_images, past_features, labels = (
            past_images.to(device),
            past_features.to(device),
            labels.to(device).unsqueeze(1),
        )

        optimizer.zero_grad()
        pred, _, _, _ = model(past_images, past_features)

        loss = criterion(pred, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(past_images)
    return total_loss / len(loader.dataset)


def evaluate(model, loader, device="cuda"):
    model.eval()
    preds, trues = [], []

    with torch.no_grad():
        for sample in loader:
            past_images, past_features, labels = (
                sample["past_img"],
                sample["past_features"],
                sample["label"],
            )
            past_images, past_features, labels = (
                past_images.to(device),
                past_features.to(device),
                labels.to(device).unsqueeze(1),
            )

            pred, _, _, _ = model(past_images, past_features)

            # 收集数据用于分析
            preds.append(pred.cpu().numpy())

        preds = np.vstack(preds)
        labels = pd.DataFrame(loader.dataset.samples)["label"].values.reshape(-1, 1)

        val_loss = mean_squared_error(labels, preds)
        val_mae = mean_absolute_error(labels, preds)
        val_rmse = np.sqrt(val_loss)
        val_r2 = r2_score(labels, preds)

    return val_loss, val_mae, val_rmse, val_r2


if __name__ == "__main__":
    ####################
    # 需要改的配置
    ####################
    LABEL = "ESR"
    Label_Name = f"DAS28-{LABEL}"
    Model_Name = "resnet"  # resnet swin_transformer_v2
    Output_Folder = f"./RA_Time/{LABEL}/"  
    Original = True  # original为true时，下面的pretrained_Path不生效
    Pretrained_Path = "./checkpoints/ESR_SFT_ResNet_Encoder.pth"


    File_Path = "./data/Tongue_data.csv"
    Image_Dir = "./data/images/"  # 图片文件夹路径
    Epoches = 150
    Random_State = 1337
    os.makedirs(Output_Folder, exist_ok=True)

    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(Random_State)

    # 图像预处理
    image_size = (224, 224) if Model_Name == "resnet" else (256, 256)
    image_transform = transforms.Compose(
        [transforms.Resize(image_size), transforms.ToTensor(), transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])]
    )

    train_dataset = TimeSeriesDataset(
        csv_path=File_Path,
        img_dir=Image_Dir,
        label_name=Label_Name,
        split="train",
        transform=image_transform,
    )
    test_dataset = TimeSeriesDataset(
        csv_path=File_Path,
        img_dir=Image_Dir,
        label_name=Label_Name,
        split="test",
        transform=image_transform,
        scaler=train_dataset.scaler,
    )

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

    # 特征名称
    feature_names = pd.read_csv(File_Path).columns[-103:].tolist()

    # 初始化模型
    if Model_Name == "resnet":
        model = resnet_model(num_features=103, pretrained_path=Pretrained_Path, device=device, original=Original).to(device)
    elif Model_Name == "swin_transformer_v2":
        model = swin_model(num_features=103, pretrained_path=Pretrained_Path, device=device, original=Original).to(device)
    else:
        raise ValueError("Invalid model name")


    optimizer = torch.optim.AdamW(
        [
            {"params": model.parameters(), "lr": 1e-3},
        ],
        weight_decay=1e-2,
    )

    # 添加学习率调度器，根据验证集的R2分数调整学习率
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",  
        factor=0.5,  
        patience=5,  
        min_lr=1e-6,  
    )

    criterion = nn.MSELoss()

    # 训练日志
    history = {"train_loss": [], "test_loss": [], "test_mae": [], "test_rmse": [], "test_r2": []}
    best_loss = float("inf")

    # 训练循环
    for epoch in range(Epoches):
        train_loss = train(model, train_loader, optimizer, criterion, device=device)

        # 验证
        val_loss, val_mae, val_rmse, val_r2 = evaluate(model, test_loader, device=device)

        # 使用调度器根据验证集R2分数调整学习率
        scheduler.step(val_r2)

        # 记录历史
        history["train_loss"].append(train_loss)
        history["test_loss"].append(val_loss)
        history["test_mae"].append(val_mae)
        history["test_rmse"].append(val_rmse)
        history["test_r2"].append(val_r2)

        print(f"Epoch {epoch+1}: Train Loss={train_loss:.4f}, Val Loss={val_loss:.4f}, RMSE={val_rmse:.4f}, MAE={val_mae:.4f}, R²={val_r2:.4f}")

        # 保存最佳模型
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(
                {"model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(), "best_loss": best_loss, "epoch": epoch},
                os.path.join(Output_Folder, "times_multimodal_best_model.pth"),
            )
            print(f"Saved best model at epoch {epoch+1} with val loss {val_loss:.4f}")

    # 保存训练和验证损失到csv文件
    df_history = pd.DataFrame(
        {
            "train_loss": history["train_loss"],
            "test_loss": history["test_loss"],
            "test_mae": history["test_mae"],
            "test_rmse": history["test_rmse"],
            "test_r2": history["test_r2"],
        }
    )
    df_history.to_csv(os.path.join(Output_Folder, "training_history.csv"), index=False)
