import os
import rasterio
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision.transforms import Resize

# L2A 归一化统计量，与下游 SegMunich 微调共用同一套值。
# 顺序与 BAND_FILE_ORDER 一一对应：[B01,B02,B03,B04,B05,B06,B07,B08,B8A,B09,B11,B12]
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

# 显式指定波段语义顺序。不能依赖 os.listdir 的字典序：文件名零填充时
# "B8A.tif" > "B12.tif"（第二位 '8' > '1'），B8A 会被排到最后，
# 使 idx 8-11 整体错位，NDBI 取到的就不是 B11 而是 B12。
BAND_FILE_ORDER = [
    "B01", "B02", "B03", "B04", "B05", "B06",
    "B07", "B08", "B8A", "B09", "B11", "B12",
]

# 与 BAND_FILE_ORDER 下标一一对应，供光谱指数按语义取通道
l2abands = [b if not b.startswith("B0") else "B" + b[2:] for b in BAND_FILE_ORDER]

def calculate_ndvi(scene):  # 归一化植被指数（NDVI）
    NIR = scene[l2abands.index("B8")]
    RED = scene[l2abands.index("B4")]
    return (NIR - RED) / (NIR + RED + 1e-5)

def calculate_ndwi(scene):  
    NIR = scene[l2abands.index("B8")]
    band3 = scene[l2abands.index("B3")]
    return ( - NIR + band3) / (NIR + band3 + 1e-5)

def calculate_ndbi(scene):
    # 标准定义 (Zha et al., 2003)：SWIR-1 对应 S2 的 B11
    NIR = scene[l2abands.index("B8")]
    band11 = scene[l2abands.index("B11")]
    return (-NIR + band11) / (NIR + band11 + 1e-5)


class BigEarthNetDataset(Dataset):
    def __init__(self, root_dir):
        self.root = root_dir
        self.samples = []
        
        # 遍历二级目录
        for l2_dir in os.listdir(root_dir):
            l2_path = os.path.join(root_dir, l2_dir)
            if not os.path.isdir(l2_path):
                continue
                
            # 遍历三级目录
            for l3_dir in os.listdir(l2_path):
                l3_path = os.path.join(l2_path, l3_dir)
                if os.path.isdir(l3_path):
                    self.samples.append(l3_path)

        # 创建尺寸转换器
        self.resize = Resize((120, 120))
        
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        l3_path = self.samples[idx]
        bands = []
        
        # 按 BAND_FILE_ORDER 显式读取，保证通道顺序与 l2abands 一致
        files = os.listdir(l3_path)
        for band_name in BAND_FILE_ORDER:
            matches = [f for f in files
                       if f.upper() == f"{band_name}.TIF"
                       or f.upper().endswith(f"_{band_name}.TIF")]
            if len(matches) != 1:
                raise RuntimeError(
                    f"{l3_path}: 波段 {band_name} 找到 {len(matches)} 个文件，应为 1 个")
            with rasterio.open(os.path.join(l3_path, matches[0])) as src:
                band = src.read(1)
                # rasterio 返回 uint16；旧版 PyTorch 无法直接 from_numpy(uint16)
                bands.append(torch.from_numpy(band.astype(np.float32)))
        
        # 调整尺寸并堆叠
        resized_bands = [self.resize(b.unsqueeze(0)) for b in bands]  # 添加通道维度
        stacked = torch.cat(resized_bands, dim=0)
        # print(stacked.shape)
        image = trans(stacked)


        ndvi = calculate_ndvi(stacked)  
        # ndvi1 = calculate_ndvi(image)  

        ndwi = calculate_ndwi(stacked)
        ndbi = calculate_ndbi(stacked)
        
        ndvi = torch.unsqueeze(ndvi, dim=0)    
        
        ndwi = torch.unsqueeze(ndwi, dim=0)
        
        ndbi = torch.unsqueeze(ndbi, dim=0)      
        # mask = mask.unsqueeze(0)  
        # print(ndvi1.max(), ndvi1.min(), ndwi.max(), ndwi.min()) 
        ################################
        stacked = torch.cat([ndvi, ndwi, ndbi], dim=0)  # [3, 224, 224]

        sample_dict = {'rgb':image,'depth':stacked,'semseg':ndbi}
        
        return sample_dict


