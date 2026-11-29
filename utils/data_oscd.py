import os
import torch
from torch.utils.data import Dataset
import rasterio
import numpy as np
from PIL import Image
import albumentations as A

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
                mean=torch.tensor(S2_L2A_MEAN),
                std=torch.tensor(S2_L2A_STD))


class ChangeDetectionFilesDataset(Dataset):
    """
    读取已经切好的变化检测数据集
    图像：tif 文件，多光谱
    标签：png 文件
    """

    def __init__(self, img1_dir, img2_dir, mask_dir, transform=None, size=224):
        """
        Args:
            img1_dir (str): 第一时刻图像文件夹
            img2_dir (str): 第二时刻图像文件夹
            mask_dir (str): 标签文件夹
            transform (callable, optional): 对 img1/img2 的 transform
        """
        self.img1_dir = img1_dir
        self.img2_dir = img2_dir
        self.mask_dir = mask_dir
        aug_prob = 0.7
        self.aug_prob = aug_prob
        if "train" in img1_dir.lower():
            self.is_train = True
        else:
            self.is_train = False
        # print(self.is_train)
        # 获取文件列表并排序
        self.img1_files = sorted([f for f in os.listdir(img1_dir) if f.endswith(".tif")])
        self.img2_files = sorted([f for f in os.listdir(img2_dir) if f.endswith(".tif")])
        self.mask_files = sorted([f for f in os.listdir(mask_dir) if f.endswith(".png")])
        # print(len(self.img1_files), len(self.img2_files), len(self.mask_files))
        assert len(self.img1_files) == len(self.img2_files) == len(self.mask_files), "文件数量不匹配！"

        self.transform = A.Compose([
            # ----------------- 几何增强 (时相一致) -----------------
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.ShiftScaleRotate(
                shift_limit=0.1, scale_limit=0.2, rotate_limit=45,
                border_mode=0, value=0, mask_value=0, p=0.5
            ),

            # ----------------- 光谱增强 -----------------
            A.GaussNoise(var_limit=(5, 25), p=0.3),  # 模拟传感器噪声
            A.CoarseDropout(max_holes=4, max_height=32, max_width=32,
                            fill_value=0, p=0.3),  # 随机mask局部区域

            # ----------------- 辐射增强 -----------------
            A.RandomBrightnessContrast(p=0.3),
            A.RandomGamma(gamma_limit=(80, 120), p=0.3),

            # ----------------- 调整大小 & Tensor -----------------
            A.Resize(size, size),
        ], additional_targets={
            'image2': 'image',  # 确保 img1 和 img2 一致增强
            'mask': 'mask'      # mask 同步几何增强
        })

    def __len__(self):
        return len(self.img1_files)

    def __getitem__(self, idx):
        # 读取 img1
        
        img1_path = os.path.join(self.img1_dir, self.img1_files[idx])
        with rasterio.open(img1_path) as src:
            img1 = src.read()
            band_indices = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12]  # 排除 B10
            img1 = img1[band_indices]
            
        img1 = np.transpose(img1, (1, 2, 0)).astype(np.float32)  # [H, W, 12]

        # 读取 img2
        img2_path = os.path.join(self.img2_dir, self.img2_files[idx])
        with rasterio.open(img2_path) as src:
            img2 = src.read()
            band_indices = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12]
            img2 = img2[band_indices]
            
        img2 = np.transpose(img2, (1, 2, 0)).astype(np.float32)
        # print(img1_path, img2_path)
        # 读取 mask
        mask_path = os.path.join(self.mask_dir, self.mask_files[idx])
        mask = np.array(Image.open(mask_path), dtype=np.uint8)

        # ----------------- 选择 transform -----------------
        # if self.is_train:
        #     transformed = self.transform(image=img1, image2=img2, mask=mask)

        #     img1 = transformed['image']
        #     img2 = transformed['image2']
        #     mask = transformed['mask']

        # 转回 torch.Tensor [C, H, W]
        img1 = torch.from_numpy(np.transpose(img1, (2, 0, 1))).float()
        img2 = torch.from_numpy(np.transpose(img2, (2, 0, 1))).float()
        mask = torch.from_numpy(mask).long()
        img1 = trans(img1)
        img2 = trans(img2)

        stacked = torch.cat([img1, img2], dim=0)  # [24, H, W]
        sample_dict = {'rgb': stacked, 'depth': mask, 'detection': mask}

        return sample_dict

# # 测试
if __name__ == "__main__":
    dataset = ChangeDetectionFilesDataset(
        img1_dir="/root/autodl-tmp/demo/MultiMAEFloating/OSCD/test/img1",
        img2_dir="/root/autodl-tmp/demo/MultiMAEFloating/OSCD/test/img2",
        mask_dir="/root/autodl-tmp/demo/MultiMAEFloating/OSCD/test/masks"
    )

    print("Dataset size:", len(dataset))
#     for i in range(len(dataset)):
#         img1, img2, mask = dataset[i]
#         print(img1.max(), img1.min(),img2.max(), img2.min(),mask.max(),mask.min() )
# #     print(img1.max(), img1.min())



# import pandas as pd
# import numpy as np
# from PIL import Image
# import io
# import os
# import rasterio

# # --------------------------
# # 工具函数
# # --------------------------
# def to_numpy_recursive(x):
#     """递归把嵌套 object array 或 list 转为 numpy array"""
#     if isinstance(x, np.ndarray) and x.dtype == object:
#         return np.stack([to_numpy_recursive(e) for e in x], axis=0)
#     elif isinstance(x, (list, tuple)):
#         return np.stack([to_numpy_recursive(e) for e in x], axis=0)
#     else:
#         return np.array(x, dtype=np.uint16)

# def decode_sample(row):
#     """从 parquet 行解码多光谱图像和 mask"""
#     img1 = to_numpy_recursive(row["image1"])
#     img2 = to_numpy_recursive(row["image2"])
#     mask_bytes = row["mask"]["bytes"]
#     mask = np.array(Image.open(io.BytesIO(mask_bytes)))
#     return img1, img2, mask

# def save_as_tif(image, output_path):
#     """保存多通道图像为 tif"""
#     with rasterio.open(
#         output_path,
#         "w",
#         driver="GTiff",
#         height=image.shape[1],
#         width=image.shape[2],
#         count=image.shape[0],  # 通道数
#         dtype=image.dtype,
#     ) as dst:
#         for i in range(image.shape[0]):
#             dst.write(image[i], i + 1)

# def save_as_png(label, output_path):
#     """保存单通道标签为 png"""
#     label_image = Image.fromarray(label.astype(np.uint8))
#     label_image.save(output_path)

# def split_and_save(img, mask, output_img_dir, output_mask_dir, base_name, crop_size=120):
#     """切割图像和 mask 并保存"""
#     os.makedirs(output_img_dir, exist_ok=True)
#     os.makedirs(output_mask_dir, exist_ok=True)

#     C, H, W = img.shape
#     num_crops_h = (H + crop_size - 1) // crop_size
#     num_crops_w = (W + crop_size - 1) // crop_size

#     for i in range(num_crops_h):
#         for j in range(num_crops_w):
#             # 向左上扩展裁剪
#             y = 0 if i == 0 else max(0, i * crop_size - (H - crop_size * num_crops_h))
#             x = 0 if j == 0 else max(0, j * crop_size - (W - crop_size * num_crops_w))

#             y = min(y, H - crop_size)
#             x = min(x, W - crop_size)

#             img_crop = img[:, y:y+crop_size, x:x+crop_size]
#             mask_crop = mask[y:y+crop_size, x:x+crop_size]

#             crop_name = f"{base_name}_{i}_{j}"
#             save_as_tif(img_crop, os.path.join(output_img_dir, f"{crop_name}.tif"))
#             save_as_png(mask_crop, os.path.join(output_mask_dir, f"{crop_name}.png"))

# def split_and_save2(img, mask, output_img_dir, output_mask_dir, base_name, crop_size=120):
#     """切割图像和 mask 并保存"""
#     os.makedirs(output_img_dir, exist_ok=True)
#     os.makedirs(output_mask_dir, exist_ok=True)

#     C, H, W = img.shape
#     num_crops_h = (H + crop_size - 1) // crop_size
#     num_crops_w = (W + crop_size - 1) // crop_size

#     for i in range(num_crops_h):
#         for j in range(num_crops_w):
#             # 向左上扩展裁剪
#             y = 0 if i == 0 else max(0, i * crop_size - (H - crop_size * num_crops_h))
#             x = 0 if j == 0 else max(0, j * crop_size - (W - crop_size * num_crops_w))

#             y = min(y, H - crop_size)
#             x = min(x, W - crop_size)

#             img_crop = img[:, y:y+crop_size, x:x+crop_size]
#             mask_crop = mask[y:y+crop_size, x:x+crop_size]

#             crop_name = f"{base_name}_{i}_{j}"
#             save_as_tif(img_crop, os.path.join(output_img_dir, f"{crop_name}.tif"))
#             # save_as_png(mask_crop, os.path.join(output_mask_dir, f"{crop_name}.png"))

# # --------------------------
# # 主流程
# # --------------------------
# parquet_path = "/root/autodl-tmp/demo/MultiMAEFloating/train-00000-of-00001.parquet"
# output_img1_dir = "/root/autodl-tmp/demo/MultiMAEFloating/OSCD-120/train/img1"
# output_img2_dir = "/root/autodl-tmp/demo/MultiMAEFloating/OSCD-120/train/img2"
# output_mask_dir = "/root/autodl-tmp/demo/MultiMAEFloating/OSCD-120/train/masks"
# crop_size = 120

# df = pd.read_parquet(parquet_path)

# for idx, row in df.iterrows():
#     img1, img2, mask = decode_sample(row)
#     base_name = f"sample_{idx}"

#     # 分别保存 img1 / img2
#     split_and_save(img1, mask, output_img1_dir, output_mask_dir, base_name, crop_size)
#     split_and_save2(img2, mask, output_img2_dir, output_mask_dir, f"{base_name}_t2", crop_size)

#     print(f"Processed sample {idx}")