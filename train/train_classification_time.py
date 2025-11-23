import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import os
from PIL import Image
from sklearn.manifold import TSNE
import matplotlib.cm as cm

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
            labels.to(device).long(),
        )

        optimizer.zero_grad()
        pred, _, _, _ = model(past_images, past_features)
        # pred = model(past_images, past_features)

        loss = criterion(pred, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(past_images)
    return total_loss / len(loader.dataset)


def evaluate(model, loader, device="cuda"):
    model.eval()
    preds, trues, pred_probs = [], [], []
    image_names_list = []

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
                labels.to(device).long(),
            )

            pred, _, _, _ = model(past_images, past_features)
            

            # 收集数据用于分析
            preds.append(pred.cpu().numpy())
            trues.append(labels.cpu().numpy())
            pred_probs.append(F.softmax(pred, dim=1).cpu().numpy())  # 获取概率用于AUC计算
            image_names_list.extend(sample["img_name"])

    preds = np.vstack(preds)
    trues = np.hstack(trues)
    pred_probs = np.vstack(pred_probs)

    # 计算预测类别
    pred_classes = np.argmax(preds, axis=1)

    # 计算各种指标
    accuracy = accuracy_score(trues, pred_classes)

    # 对于多分类，precision、recall、f1需要指定average参数
    precision = precision_score(trues, pred_classes, average="weighted", zero_division=0)
    recall = recall_score(trues, pred_classes, average="weighted")
    f1 = f1_score(trues, pred_classes, average="weighted")

    # 计算AUC（二分类）
    # 计算AUC（二分类）- 修改后的正确方式
    try:
        if pred_probs.shape[1] == 2:  # 二分类情况
            # 方式1: 使用正类概率
            auc = roc_auc_score(trues, pred_probs[:, 1])
        else:
            # 方式2: 如果是多分类或需要指定multi_class参数
            auc = roc_auc_score(trues, pred_probs, multi_class="ovr", average="weighted")
    except Exception as e:
        print(f"AUC计算错误: {e}")  # 调试信息
        auc = 0.0  # 如果计算失败，设为0

    return accuracy, precision, recall, f1, auc, pred_classes, trues, pred_probs, image_names_list


if __name__ == "__main__":
    LABEL = "ESR"  ###  CDAI  SDAI  ESR 《==================== 这里修改标签 ===================> ###
    Label_Name = f"DAS28-{LABEL}"  ### CDAI分类  SDAI分类  f"{LABEL}分类"  《==================== 这里修改标签 ===================> ###
    Classification = True  # 是否为分类任务
    Model_Name = "resnet"  # resnet swin_transformer_v2
    Original = False  # original为true时，下面的pretrained_Path不生效
    Output_Folder = f"./RA_Time/EULAR/"  
    Pretrained_Path = "./checkpoints/ESR_SFT_ResNet_Encoder.pth"

    Epoches = 150
    Random_State = 1337
    File_Path = "./data/Tongue_data.csv"
    Image_Dir = "./data/images/"  # 图片文件夹路径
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
        classifier=Classification,
    )
    test_dataset = TimeSeriesDataset(
        csv_path=File_Path,
        img_dir=Image_Dir,
        label_name=Label_Name,
        split="test",
        transform=image_transform,
        scaler=train_dataset.scaler,
        classifier=Classification,
    )

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

    # 特征名称
    feature_names = pd.read_csv(File_Path).columns[-103:].tolist()

    # 初始化模型
    if Model_Name == "resnet":
        model = resnet_model(num_features=103, pretrained_path=Pretrained_Path, num_class=3, device=device, original=Original).to(device)
    elif Model_Name == "swin_transformer_v2":
        model = swin_model(num_features=103, pretrained_path=Pretrained_Path, num_class=3, device=device, original=Original).to(device)
    else:
        raise ValueError("Invalid model name")


    optimizer = torch.optim.AdamW(
        [
            {"params": model.parameters(), "lr": 1e-3},
        ],
        weight_decay=1e-2,
    )


    criterion = nn.CrossEntropyLoss() if Classification else nn.MSELoss()

    # 训练日志
    history = {"train_loss": [], "test_accuracy": [], "test_precision": [], "test_recall": [], "test_f1": [], "test_auc": []}
    best_f1 = 0  # 使用F1作为最佳模型保存标准

    # 训练循环
    for epoch in range(Epoches):
        train_loss = train(model, train_loader, optimizer, criterion, device=device)

        # 验证
        accuracy, precision, recall, f1, auc, pred_classes, trues, pred_probs, image_names_list = evaluate(model, test_loader, device=device)

        # 记录历史
        history["train_loss"].append(train_loss)
        history["test_accuracy"].append(accuracy)
        history["test_precision"].append(precision)
        history["test_recall"].append(recall)
        history["test_f1"].append(f1)
        history["test_auc"].append(auc)

        print(
            f"Epoch {epoch+1}: Train Loss={train_loss:.4f}, "
            f"Acc={accuracy:.4f}, Prec={precision:.4f}, Rec={recall:.4f}, "
            f"F1={f1:.4f}, AUC={auc:.4f}"
        )

        # 保存最佳模型（基于F1-score）
        if f1 > best_f1:
            best_f1 = f1
            torch.save(
                {"model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(), "best_f1": best_f1, "epoch": epoch},
                os.path.join(Output_Folder, "times_multimodal_best_model.pth"),
            )
            print(f"Saved best model at epoch {epoch+1} with F1 {f1:.4f}")

            # 保存结果
            results_df = pd.DataFrame(
                {
                    "image_name": image_names_list,
                    "true": trues,
                    "pred": pred_classes,
                }
            )

            # 添加每个类别的预测概率
            for i in range(pred_probs.shape[1]):
                results_df[f"prob_class_{i}"] = pred_probs[:, i]

            # 保存到CSV
            results_df.to_csv(os.path.join(Output_Folder, f"evaluate_results.csv"), index=False)

            # 保存指标
            metrics_df = pd.DataFrame({"Accuracy": accuracy, "Precision": precision, "Recall": recall, "F1": f1, "AUC": auc}, index=[0])

            metrics_df.to_csv(os.path.join(Output_Folder, f"evaluate_metrics.csv"), index=False)

    # 保存训练和验证损失到csv文件
    df_history = pd.DataFrame(
        {
            "train_loss": history["train_loss"],
            "test_accuracy": history["test_accuracy"],
            "test_precision": history["test_precision"],
            "test_recall": history["test_recall"],
            "test_f1": history["test_f1"],
            "test_auc": history["test_auc"],
        }
    )
    df_history.to_csv(os.path.join(Output_Folder, "training_history.csv"), index=False)
