import os
import numpy as np
import torch
from torch.utils.data import Dataset
import rasterio
from PIL import Image

class WildfireDataset(Dataset):
    def __init__(self, images_dir, labels_dir):
        """
        初始化数据集。
        Args:
            images_dir (str): 图像文件夹路径（存储 .tif 文件）
            labels_dir (str): 标签文件夹路径（存储 .png 文件）
            transform (callable, optional): 对图像的变换函数
            target_transform (callable, optional): 对标签的变换函数
        """
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        # 获取图像和标签文件路径
        self.image_files = sorted([os.path.join(images_dir, f) for f in os.listdir(images_dir) if f.endswith('.tif')])
        self.label_files = sorted([os.path.join(labels_dir, f) for f in os.listdir(labels_dir) if f.endswith('.png')])

        # 检查文件名是否匹配
        self._check_file_matching()

    def _check_file_matching(self):
        """确保图像和标签的文件名匹配（去掉扩展名后相同）。"""
        image_names = [os.path.splitext(os.path.basename(f))[0] for f in self.image_files]
        label_names = [os.path.splitext(os.path.basename(f))[0] for f in self.label_files]

        assert image_names == label_names, "图像和标签文件名不匹配！"

    def __len__(self):
        """返回数据集大小。"""
        return len(self.image_files)

    def __getitem__(self, idx):

        with rasterio.open(self.image_files[idx]) as img_src:
            image = img_src.read()  # shape: (bands, height, width)
        # print(self.image_files[idx])
        # print(self.label_files[idx])
        #计算nbr
        nbr2 = calculate_nbr2(image)
        nbr = calculate_nbr(image)
        ndvi = calculate_ndvi(image)
        # 加载标签
        label = np.array(Image.open(self.label_files[idx]))  # shape: (height, width)
        # 归一化标签为 0-1
        label = label / 255.0  # 假设标签值的范围是 0 到 255

        # print(label.max())
        # 转换为 PyTorch Tensor
        image = torch.tensor(image, dtype=torch.float32)  # (C, H, W)
        label = torch.tensor(label, dtype=torch.float32)  # (H, W)
        nbr2 = torch.tensor(nbr2, dtype=torch.float32)
        nbr = torch.tensor(nbr, dtype=torch.float32)
        ndvi = torch.tensor(ndvi, dtype=torch.float32)

        nbr2 = nbr2.unsqueeze(0)
        nbr = nbr.unsqueeze(0)
        ndvi = ndvi.unsqueeze(0)

        stacked = torch.cat([nbr2, nbr, ndvi], dim=0)  # [3, 224, 224]

        sample_dict = {'rgb':image,'depth':stacked,'semseg':label}
        return sample_dict
        # return image, label, nbr



def calculate_nbr(image):
        # 提取 NIR 和 SWIR 通道
    nir = image[7, :, :]  # B8 通道 (NIR)
    swir = image[11, :, :]  # B12 通道 (SWIR)

    # 计算 NBR 指数
    nbr = (nir - swir) / (nir + swir +  1e-5)  # 加上小值以避免分母为零
    return nbr


def calculate_ndbi(image):  
    NIR = image[7, :, :]
    SWIR = image[10, :, :]  # B11
    return (SWIR - NIR) / (SWIR + NIR + 1e-5)


def calculate_ndvi(image):  # 归一化植被指数（NDVI）
    NIR = image[7, :, :]
    RED = image[3, :, :]
    return (NIR - RED) / (NIR + RED + 1e-5)


def calculate_nbr2(image):
    # 提取 NIR 和 SWIR 通道
    # print(image.max(), image.min())
    B11 = image[10, :, :]  # B11 通道 
    B12 = image[11, :, :]  # B12 通道 

    # 计算 NBR 指数
    nbr2 = (B11 - B12) / (B11 + B12 + 1e-5)  # 加上小值以避免分母为零
    return nbr2
