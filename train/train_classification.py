import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import os
from PIL import Image
from sklearn.model_selection import StratifiedShuffleSplit

from dataset.SFT_dataset import MultiModalDataset

# from models.swin_transformer_v2 import MultiModalNet

from models.resnet import Classifier_MultiModalNet

# from models.swin_transformer_v2 import Classifier_MultiModalNet


# 设置随机种子
def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


#############################
# 3. 模型训练与评估
#############################


def train(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0
    correct = 0
    for images, features, labels in loader:
        images, features, labels = images.to(device), features.to(device), labels.to(device)

        optimizer.zero_grad()
        pred, _, _, _ = model(images, features)
        loss = criterion(pred, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(images)
        predicted = pred.argmax(dim=1)
        correct += (predicted == labels).sum().item()

    accuracy = correct / len(loader.dataset)
    return total_loss / len(loader.dataset), accuracy


def evaluate(model, loader, criterion, device, return_predictions=False):
    model.eval()
    all_preds, all_trues = [], []
    all_preds_probs = []
    img_features_list, phy_features_list, attn_weights_list = [], [], []
    image_names_list = []

    with torch.no_grad():
        for images, features, labels, img_names in loader:
            images, features, labels = images.to(device), features.to(device), labels.to(device)
            pred, img_features, phy_features, attn_weights = model(images, features)

            # 收集数据用于分析
            # 计算cross-entropy损失
            val_loss = criterion(pred, labels)
            all_preds.extend(pred.argmax(dim=1).cpu().numpy())
            all_preds_probs.extend(F.softmax(pred, dim=1).cpu().numpy())
            img_features_list.append(img_features.cpu().numpy())
            phy_features_list.append(phy_features.cpu().numpy())
            attn_weights_list.append(attn_weights.cpu().numpy())
            image_names_list.extend(img_names)

    img_features = np.vstack(img_features_list)
    phy_features = np.vstack(phy_features_list)
    attn_weights = np.vstack(attn_weights_list)

    if return_predictions:
        return {
            "preds": np.array(all_preds),
            "pred_probs": np.array(all_preds_probs),
            "img_features": img_features,
            "phy_features": phy_features,
            "attn_weights": attn_weights,
            "image_names": image_names_list,
        }, val_loss

    return None


if __name__ == "__main__":

    Label_Name = "CDAI分类"
    # 分类映射
    Label_Map = {"缓解": 0, "低活动度": 1, "中度活动度": 2, "高活动度": 3}
    Label_Map_Reverse = {v: k for k, v in Label_Map.items()}
    File_Path = "./data/Tongue_data.csv"
    Image_Dir = "./data/images/"  # 图片文件夹路径
    Random_State = 42
    Epoches = 100
    Output_Folder = "./RA_output/CDAI/"
    Pretrained_Path = "./checkpoints/image_branch.pth"  # 预训练模型路径


    os.makedirs(Output_Folder, exist_ok=True)

    cuda = torch.cuda.is_available()
    device = torch.device("cuda" if cuda else "cpu")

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
    data[Label_Name] = data[Label_Name].map(Label_Map)
    data = data[data[Label_Name].notna()]  # 移除未匹配分类的样本
    data.replace([np.inf, -np.inf], np.nan, inplace=True)

    data = data.dropna(subset=data.iloc[:, -56:].columns.tolist() + [Label_Name], how="any")
    

    # 使用原始分类标签进行分层抽样
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=Random_State)
    for train_index, test_index in sss.split(data, data[Label_Name]):
        train_df = data.iloc[train_index]
        test_df = data.iloc[test_index]

    # 创建数据集
    train_dataset = MultiModalDataset(train_df, Image_Dir, transform=image_transform, Label_Name=Label_Name, scaler=None, is_classification=True)
    test_dataset = MultiModalDataset(
        test_df, Image_Dir, transform=image_transform, is_test=True, scaler=train_dataset.scaler, Label_Name=Label_Name, is_classification=True
    )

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
    model = Classifier_MultiModalNet(
        num_features=len(feature_names),
        pretrained_path=Pretrained_Path,
        device=device,
        num_classes=len(Label_Map),  # 分类数量
        original=True,
    ).to(device)


    optimizer = torch.optim.AdamW(
        [
            {"params": model.image_branch.parameters(), "lr": 1e-4},
            {"params": model.feature_branch.parameters(), "lr": 1e-3},
            {"params": model.fusion.parameters(), "lr": 1e-3},
            {"params": model.attention.parameters(), "lr": 1e-3},
        ],
        weight_decay=1e-2,
    )

    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)

    # 训练日志
    history = {"train_loss": [], "test_loss": [], "test_accuracy": [], "test_precision": [], "test_recall": [], "test_f1": [], "test_auc": []}
    best_f1 = 0  # 使用F1作为最佳模型保存标准

    # 训练循环
    for epoch in range(Epoches):
        train_loss, train_acc = train(model, train_loader, optimizer, criterion)

        # 验证
        val_results, val_loss = evaluate(model, test_loader, criterion, device, return_predictions=True)
        val_preds = val_results["preds"]
        val_labels = np.array(test_df[Label_Name].values)
        val_preds_probs = val_results["pred_probs"]

        # 计算验证集指标
        val_accuracy = accuracy_score(val_labels, val_preds)
        val_precision = precision_score(val_labels, val_preds, average="weighted", zero_division=0)
        val_recall = recall_score(val_labels, val_preds, average="weighted", zero_division=0)
        val_f1 = f1_score(val_labels, val_preds, average="weighted", zero_division=0)
        # 对于多分类AUC，需要确保数据格式正确
        try:
            val_auc = roc_auc_score(val_labels, val_preds_probs, multi_class="ovr", average="weighted")
        except ValueError as e:
            val_auc = 0.0  # 如果出现错误，设置为0
            print(f"Error calculating AUC: {e}")

        # 记录历史
        history["train_loss"].append(train_loss)
        history["test_loss"].append(val_loss.item())
        history["test_accuracy"].append(val_accuracy)
        history["test_precision"].append(val_precision)
        history["test_recall"].append(val_recall)
        history["test_f1"].append(val_f1)
        history["test_auc"].append(val_auc)

        # 学习率调整
        # scheduler.step(val_loss)

        print(
            f"Epoch {epoch+1}: Train Loss={train_loss:.4f}, "
            f"Acc={val_accuracy:.4f}, Prec={val_precision:.4f}, Rec={val_recall:.4f}, "
            f"F1={val_f1:.4f}, AUC={val_auc:.4f}"
        )

        # 保存最佳模型
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(
                {"model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(), "best_f1": best_f1, "epoch": epoch},
                os.path.join(Output_Folder, f"{Label_Name}_multimodal_best_model.pth"),
            )
            print(f"Saved best model at epoch {epoch+1} with F1 {best_f1:.4f}")

    # 保存训练和验证损失到csv文件
    df_history = pd.DataFrame(
        {
            "train_loss": history["train_loss"],
            "test_loss": history["test_loss"],
            "test_accuracy": history["test_accuracy"],
            "test_precision": history["test_precision"],
            "test_recall": history["test_recall"],
            "test_f1": history["test_f1"],
            "test_auc": history["test_auc"],
        }
    )
    df_history.to_csv(os.path.join(Output_Folder, "training_history.csv"), index=False)
