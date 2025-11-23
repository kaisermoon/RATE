import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os


from dataset.SFT_dataset import MultiModalDataset

# from models.swin_transformer_v2 import MultiModalNet

from models.resnet import MultiModalNet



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
    for images, features, labels in loader:
        images, features, labels = images.to(device), features.to(device), labels.to(device).unsqueeze(1)

        optimizer.zero_grad()
        pred, _, _, _ = model(images, features)
        loss = criterion(pred, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(images)
    return total_loss / len(loader.dataset)


def evaluate(model, loader, device, return_predictions=False):
    model.eval()
    preds, trues = [], []
    img_features_list, phy_features_list, attn_weights_list = [], [], []
    image_names_list = []

    with torch.no_grad():
        for images, features, img_names in loader:
            images, features = images.to(device), features.to(device)
            pred, img_features, phy_features, attn_weights = model(images, features)

            # 收集数据用于分析
            preds.append(pred.cpu().numpy())
            img_features_list.append(img_features.cpu().numpy())
            phy_features_list.append(phy_features.cpu().numpy())
            attn_weights_list.append(attn_weights.cpu().numpy())
            image_names_list.extend(img_names)

    preds = np.vstack(preds)
    img_features = np.vstack(img_features_list)
    phy_features = np.vstack(phy_features_list)
    attn_weights = np.vstack(attn_weights_list)

    if return_predictions:
        return {
            "preds": preds,
            "img_features": img_features,
            "phy_features": phy_features,
            "attn_weights": attn_weights,
            "image_names": image_names_list,
        }

    return None


if __name__ == "__main__":
    Label_Name = "DAS28-CRP"
    File_Path = "./data/Tongue_data.csv"
    Image_Dir = "./data/images/"  # 图片文件夹路径
    Pretrained_Path = "./checkpoints/image_branch.pth"  # 预训练模型路径
    Random_State = 42
    Output_Folder = "./RA_output/CRP/"
    Epoches = 150
    os.makedirs(Output_Folder, exist_ok=True)

    cuda = torch.cuda.is_available()
    device = torch.device("cuda:1" if cuda else "cpu")
    set_seed(Random_State)

    #############################
    # 1. 数据预处理 - 多模态
    #############################

    # 图像预处理
    image_transform = transforms.Compose(
        [transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])]
    )

    # 加载数据
    data = pd.read_csv(File_Path)

    # 数据清洗
    data = data[(data[Label_Name] >= 0)]  # 只保留小于等于阈值的数据
    data.replace([np.inf, -np.inf], np.nan, inplace=True)


    data = data.dropna(subset=data.iloc[:, -56:].columns.tolist() + [Label_Name], how="any")

    # 分层划分数据集
    bins = np.arange(0, 11, 1)
    y_binned = pd.cut(data[Label_Name], bins=bins, labels=False, include_lowest=True)

    train_df, test_df = train_test_split(data, test_size=0.2, stratify=y_binned, random_state=Random_State)
    

    # 创建数据集

    train_dataset = MultiModalDataset(train_df, Image_Dir, transform=image_transform)
    test_dataset = MultiModalDataset(test_df, Image_Dir, transform=image_transform, is_test=True, scaler=train_dataset.scaler)

    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=16,
        shuffle=True,
        num_workers=4,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=16,
        shuffle=False,
        num_workers=4,
    )

    # 特征名称
    feature_names = data.columns[-56:].tolist()

    #############################
    # 4. 主程序
    #############################

    # 初始化模型

    model = MultiModalNet(num_features=56).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)

    criterion = nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)

    # 训练日志
    history = {"train_loss": [], "test_loss": [], "test_mae": [], "test_rmse": [], "test_r2": []}
    best_loss = float("inf")

    # 训练循环
    for epoch in range(Epoches):
        train_loss = train(model, train_loader, optimizer, criterion, device)

        # 验证
        val_results = evaluate(model, test_loader, device=device, return_predictions=True)
        val_preds = val_results["preds"]
        val_labels = test_df[Label_Name].values.reshape(-1, 1)
        val_loss = mean_squared_error(val_labels, val_preds)
        val_mae = mean_absolute_error(val_labels, val_preds)
        val_rmse = np.sqrt(val_loss)
        val_r2 = r2_score(val_labels, val_preds)

        # 记录历史
        history["train_loss"].append(train_loss)
        history["test_loss"].append(val_loss)
        history["test_mae"].append(val_mae)
        history["test_rmse"].append(val_rmse)
        history["test_r2"].append(val_r2)

        # 学习率调整
        scheduler.step(val_loss)

        print(f"Epoch {epoch+1}: Train Loss={train_loss:.4f}, Val Loss={val_loss:.4f}, RMSE={val_rmse:.4f}, MAE={val_mae:.4f}, R²={val_r2:.4f}")

        # 保存最佳模型
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(
                {"model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(), "best_loss": best_loss, "epoch": epoch},
                os.path.join(Output_Folder, "multimodal_best_model.pth"),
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
