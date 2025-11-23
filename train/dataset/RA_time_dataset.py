import os
import pandas as pd
import numpy as np
import torch
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedShuffleSplit
from PIL import Image


def extract_date_from_img_name(img_name):
    """
    从图片名称中提取日期 (YYYYMMDD格式)
    """
    try:
        # 第一次拆分：按"-"拆分取第一部分
        first_part = img_name.split("-")[0]
        # 第二次拆分：按"_"拆分
        parts = first_part.split("_")
        # 获取第二部分作为日期
        if len(parts) >= 2:
            date_str = parts[1]
            # 验证是否为8位数字日期
            if len(date_str) == 8 and date_str.isdigit():
                return date_str
            else:
                return None
        else:
            return None
    except:
        return None


def reorder_visit_points_by_group(df):
    """
    按匹配序号分组，每组内按日期排序并重新分配访视点
    """
    # 提取日期
    df = df.copy()
    df["extracted_date"] = df["图片名称"].apply(extract_date_from_img_name)

    # 移除日期为空的行
    df_valid = df.dropna(subset=["extracted_date"])

    # 按匹配序号分组，然后按日期排序
    def assign_visit_points(group):
        # 按日期排序
        group_sorted = group.sort_values("extracted_date")

        # 为不同日期分配递增的访视点
        unique_dates = sorted(group_sorted["extracted_date"].unique())
        date_to_visit = {date: f"V{i}" for i, date in enumerate(unique_dates)}

        # 应用新的访视点
        group_sorted["校正访视点"] = group_sorted["extracted_date"].map(date_to_visit)

        return group_sorted

    # 对每个匹配序号组应用函数
    df_result = df_valid.groupby("匹配序号", group_keys=False)[df_valid.columns].apply(assign_visit_points)

    # 删除extracted_date列
    df_result = df_result.drop("extracted_date", axis=1)

    return df_result


class TimeSeriesDataset(Dataset):
    def __init__(self, csv_path, img_dir, label_name, split="train", test_size=0.2, random_state=1337, transform=None, scaler=None, classifier=False):
        """
        初始化数据集
        :param csv_path: CSV文件路径
        :param img_dir: 图片目录
        :param label_name: 标签列名
        :param split: 数据集类型 ('train'/'test')
        :param test_size: 测试集比例
        :param random_state: 随机种子
        :param transform: 图像预处理变换
        :param scaler: 特征缩放器
        """
        self.classifier = classifier
        self.data = pd.read_csv(csv_path)
        self.img_dir = img_dir
        self.label_name = label_name
        self.samples = []  # 存储所有样本
        self.transform = transform
        self.split = split
        self.scaler = scaler if scaler else StandardScaler()  # 训练集使用空的，测试集使用训练集的缩放器
        self._preprocess_data()

        # 测试：统计样本数量
        self.sample_count_2 = 0
        self.sample_count_3 = 0
        self.sample_count_4 = 0
        self._generate_samples()
        

        # 划分训练集和测试集
        self.bins = np.arange(0, 11, 1)
        self.samples = pd.DataFrame(self.samples)
        

        # 根据不同任务选择不同的划分策略
        if not self.classifier:
            y_binned = pd.cut(self.samples["label"], bins=self.bins, labels=False, include_lowest=True)
            train_samples, test_samples = train_test_split(self.samples, test_size=test_size, stratify=y_binned, random_state=random_state)
        else:
            
            sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=random_state)
            for train_index, test_index in sss.split(self.samples, self.samples["label"]):
                train_samples = self.samples.iloc[train_index]
                test_samples = self.samples.iloc[test_index]

        self.samples = train_samples if self.split == "train" else test_samples



    def _preprocess_data(self):
        
        if self.classifier:
            Label_Map = {"缓解": 0, "低活动度": 1, "中度活动度": 2, "高活动度": 3}
            self.data[self.label_name] = self.data[self.label_name].map(Label_Map)
            self.data = self.data[self.data[self.label_name].notna()]

        """数据预处理：处理缺失值并确保访视点排序"""
        self.data["校正访视点"] = self.data["校正访视点"].map({"V0": 0, "V1": 1, "V2": 2, "V3": 3})
        self.data.dropna(subset=["校正访视点"], inplace=True)
        self.data.sort_values(["匹配序号", "校正访视点"], inplace=True)

        # 数据进一步清洗
        self.data = self.data[(self.data[self.label_name] >= 0) & (self.data[self.label_name] < 8)]
        self.data.replace([np.inf, -np.inf], np.nan, inplace=True)
        self.data = self.data.dropna(subset=self.data.iloc[:, 28:].columns.tolist() + [self.label_name], how="any")
        

        # 有几个缺失数据
        final_counts = self.data.groupby("匹配序号").size()
        valid_match_ids = final_counts[final_counts.isin([6, 9, 12])].index
        self.data = self.data[self.data["匹配序号"].isin(valid_match_ids)].reset_index(drop=True)
        # 重排
        self.data = reorder_visit_points_by_group(self.data)
        self.data["校正访视点"] = self.data["校正访视点"].map({"V0": 0, "V1": 1, "V2": 2, "V3": 3})
        self.data.dropna(subset=["校正访视点"], inplace=True)
        self.data.sort_values(["匹配序号", "校正访视点"], inplace=True)


        if self.split == "train":
            self.data.iloc[:, -103:-48] = self.scaler.fit_transform(self.data.iloc[:, -103:-48].values)
        else:
            self.data.iloc[:, -103:-48] = self.scaler.transform(self.data.iloc[:, -103:-48].values)

    def _generate_samples(self):
        """生成样本对：根据样本数量应用不同策略"""
        grouped = self.data.groupby("匹配序号")
        for name, group in grouped:
            # group按照"原计划访视点"排序
            group = group.sort_values("校正访视点")
            visit_points = group["校正访视点"].values
            n = len(visit_points)

            # 双样本直接处理
            if n == 6:
                self.sample_count_2 += 1
                self._add_sample(group, 0, 1)

            # 多样本滑动窗口处理
            elif n >= 9:
                if n == 9:
                    self.sample_count_3 += 1
                elif n == 12:
                    self.sample_count_4 += 1
                for i in range(int(n / 3 - 1)):
                    self._add_sample(group, i, i + 1)

    def _add_sample(self, group, idx_past, idx_now):
        # 取出group中"校正访视点"为idx_past的样本

        sample_past = group[group["校正访视点"] == idx_past]
        sample_now = group[group["校正访视点"] == idx_now]



        # zip样本对取出数据
        for index in range(len(sample_past)):

            past_data = sample_past.iloc[index]
            now_data = sample_now.iloc[index]

            label = now_data[self.label_name].astype(np.float32)


            if self.classifier:
                # eular分类使用下面注释这个
                error = abs(label - past_data[self.label_name].astype(np.float32))
                max_das28 = max(past_data[self.label_name].astype(np.float32), label)
                # 如果error小于past_data[self.label_name].astype(np.float32)的百分之3，则认为不变
                if error >= 1.2 and label < 3.2:
                    label = 2
                elif (error >= 1.2 and label >= 3.2) or (0.6 <= error < 1.2 and max_das28 < 5.1):
                    label = 1
                else:
                    label = 0

                label = int(label)

            sample = {
                "past_img": past_data["图片名称"],
                "past_features": past_data.iloc[-103:].values.astype(np.float32),
                "now_img": now_data["图片名称"],
                "now_features": now_data.iloc[-103:].values.astype(np.float32),
                "label": label,
            }
            self.samples.append(sample)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples.iloc[idx]

        return {
            "past_img": (
                self.transform(Image.open(os.path.join(self.img_dir, sample["past_img"])).convert("RGB"))
                if self.transform
                else Image.open(os.path.join(self.img_dir, sample["past_img"])).convert("RGB")
            ),
            "past_features": torch.tensor(sample["past_features"]),
            "now_img": (
                self.transform(Image.open(os.path.join(self.img_dir, sample["now_img"])).convert("RGB"))
                if self.transform
                else Image.open(os.path.join(self.img_dir, sample["now_img"])).convert("RGB")
            ),
            "now_features": torch.tensor(sample["now_features"]),
            "label": torch.tensor(sample["label"], dtype=torch.float32),
            "img_name": sample["past_img"],
        }


# 主函数
if __name__ == "__main__":
    
    import os

    # 图像预处理
    image_transform = transforms.Compose(
        [transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])]
    )

    train_dataset = TimeSeriesDataset(
        csv_path="./data/Tongue_data.csv",
        img_dir="./data/images",
        label_name="SDAI分类",
        split="train",
        transform=image_transform,
        classifier=True,
    )
    test_dataset = TimeSeriesDataset(
        csv_path="./data/Tongue_data.csv",
        img_dir="./data/images",
        label_name="SDAI分类",
        split="test",
        transform=image_transform,
        scaler=train_dataset.scaler,
        classifier=True,
    )

    # 检查训练集中所有图片是否存在
    print("检查训练集图片...")
    missing_images_train = []
    for i in range(len(train_dataset)):
        sample = train_dataset.samples.iloc[i]
        past_img_path = os.path.join(train_dataset.img_dir, sample["past_img"])
        now_img_path = os.path.join(train_dataset.img_dir, sample["now_img"])

        if not os.path.exists(past_img_path):
            print(f"训练集缺失图片: {sample['past_img']}")
            missing_images_train.append(sample["past_img"])

        if not os.path.exists(now_img_path):
            print(f"训练集缺失图片: {sample['now_img']}")
            missing_images_train.append(sample["now_img"])

    # 检查测试集中所有图片是否存在
    print("检查测试集图片...")
    missing_images_test = []
    for i in range(len(test_dataset)):
        sample = test_dataset.samples.iloc[i]
        past_img_path = os.path.join(test_dataset.img_dir, sample["past_img"])
        now_img_path = os.path.join(test_dataset.img_dir, sample["now_img"])

        if not os.path.exists(past_img_path):
            print(f"测试集缺失图片: {sample['past_img']}")
            missing_images_test.append(sample["past_img"])

        if not os.path.exists(now_img_path):
            print(f"测试集缺失图片: {sample['now_img']}")
            missing_images_test.append(sample["now_img"])

    # 打印统计信息
    print(f"训练集缺失图片数量: {len(missing_images_train)}")
    print(f"测试集缺失图片数量: {len(missing_images_test)}")
    print(f"总共缺失图片数量: {len(missing_images_train) + len(missing_images_test)}")

    train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=2, shuffle=False)
    # 打印数据集信息
    print(f"训练集样本数: {len(train_dataset)}")
    print(f"测试集样本数: {len(test_dataset)}")

    # 验证数据加载
    sample_batch = next(iter(train_loader))
    print("批次维度:")
    print(f"过去特征: {sample_batch['past_features'].shape}")  
    print(f"当前特征: {sample_batch['now_features'].shape}")  
    print(f"标签: {sample_batch['label']}")  
