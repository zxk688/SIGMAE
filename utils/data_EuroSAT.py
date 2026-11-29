import os
import rasterio
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
from collections import Counter

l2abands = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12"]

S2_L2A_MEAN = [
    752.40087073,
    884.29673756,
    1144.16202635,
    1297.47289228,
    1624.90992062,
    2194.6423161,
    2422.21248945,
    2517.76053101,
    2581.64687018,
    2645.51888987,
    2368.51236873,
    1805.06846033,
]

S2_L2A_STD = [
    1108.02887453,
    1155.15170768,
    1183.6292542,
    1368.11351514,
    1370.265037,
    1355.55390699,
    1416.51487101,
    1474.78900051,
    1439.3086061,
    1582.28010962,
    1455.52084939,
    1343.48379601,
]

from torchvision import datasets, transforms
import random
trans =  transforms.Normalize(
                mean=torch.tensor(S2_L2A_MEAN),
                std=torch.tensor(S2_L2A_STD))
S2_L1C_MEAN = [
    1605.57504906,
    1390.78157673,
    1314.8729939,
    1363.52445545,
    1549.44374991,
    2091.74883118,
    2371.7172463,
    2299.90463006,
    2560.29504086,
    830.06605044,
    # 22.10351321,
    2177.07172323,
    1524.06546312,
  ]


S2_L1C_STD = [
    786.78685367,
    850.34818441,
    875.06484736,
    1138.84957046,
    1122.17775652,
    1161.59187054,
    1274.39184232,
    1248.42891965,
    1345.52684884,
    577.31607053,
    # 51.15431158,
    1336.09932639,
    1136.53823676,
]
from torchvision import datasets, transforms
import random
trans =  transforms.Normalize(
                mean=torch.tensor(S2_L1C_MEAN),
                std=torch.tensor(S2_L1C_STD))

# 定义 Dataset 类
class EuroSAT_MSDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.classes = sorted(os.listdir(root_dir))
        # print(self.classes)
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}
        self.samples = []
        for cls in self.classes:
            cls_dir = os.path.join(root_dir, cls)
            for fname in os.listdir(cls_dir):
                if fname.endswith(".tif"):
                    path = os.path.join(cls_dir, fname)
                    self.samples.append((path, self.class_to_idx[cls]))
                    # print(self.class_to_idx[cls], path)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        with rasterio.open(path) as src:
            img = src.read()   # [C, H, W]
            img = torch.tensor(img, dtype=torch.float32)

        if self.transform:
            img = self.transform(img)

        return img, label


# 自动划分训练集和测试集
def split_dataset(dataset, test_size=0.2, random_state=42):
    # 获取所有路径和标签
    all_paths = [p for p, _ in dataset.samples]
    all_labels = [l for _, l in dataset.samples]

    # 使用 stratified 按类别比例划分
    train_paths, test_paths, train_labels, test_labels = train_test_split(
        all_paths, all_labels, test_size=test_size, stratify=all_labels, random_state=random_state
    )

    print("\nTrain-Test Split:")
    print(f"Train samples: {len(train_paths)}")
    print(f"Test samples: {len(test_paths)}")

    return train_paths, test_paths, train_labels, test_labels

# 构建新的 Dataset 用于训练/测试
class EuroSAT_MSDatasetSplit(Dataset):
    def __init__(self, paths, labels, transform=None):
        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path, label = self.paths[idx], self.labels[idx]
        
        with rasterio.open(path) as src:
            # 读取所有波段，假设图像包含 13 个波段
            bands = src.read()  # [C, H, W]

            # 选择需要的12个波段
            band_indices = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12]  # 排除 B10，即索引10
            selected_bands_data = bands[band_indices]  # 选择所需的波段

            # 将选择的波段数据转换为 Tensor
            img = torch.tensor(selected_bands_data, dtype=torch.float32)

        # 如果有变换操作，进行变换
        if self.transform:
            img = self.transform(img)
        img = trans(img)
        # sample_dict = {'rgb':img,'depth':label,'semseg':label}
        return img, label

# 主函数
def main():
    # 设置数据集路径
    dataset_path = '/root/autodl-tmp/demo/MultiMAEFloating/EuroSAT_MS'

    # 初始化 EuroSAT 数据集
    dataset = EuroSAT_MSDataset(dataset_path)
    # for i in range(len(dataset)):
    #     omage, label = dataset[i]
    #     print(label)
    #     print(omage.shape, omage.max(), omage.min())
    # # 打印每个类别的样本数量
    # print_class_statistics(dataset)

    # 自动划分训练集和测试集
    train_paths, test_paths, train_labels, test_labels = split_dataset(dataset)

    # 构建训练集和测试集 Dataset
    train_dataset = EuroSAT_MSDatasetSplit(train_paths, train_labels)
    test_dataset = EuroSAT_MSDatasetSplit(test_paths, test_labels)
    print(len(train_dataset))
    print(len(test_dataset))
    for i in range(len(train_dataset)):
        omage, label = train_dataset[i]
        print(omage.shape)
    print("\nFinished splitting dataset!")

# 运行主程序
if __name__ == "__main__":
    main()
