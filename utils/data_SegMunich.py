# munich_dataset.py
import os
import glob
import torch
import numpy as np
import rasterio
from torch.utils.data import Dataset

l2abands = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12"]
S2_MEAN = [752.40087073, 884.29673756, 1144.16202635, 1297.47289228, 1624.90992062, 2194.6423161, 2422.21248945, 2581.64687018, 2368.51236873, 1805.06846033]

S2_STD = [1108.02887453, 1155.15170768, 1183.6292542, 1368.11351514, 1370.265037, 1355.55390699, 1416.51487101, 1439.3086061, 1455.52084939, 1343.48379601]

from torchvision import datasets, transforms
import random
trans =  transforms.Normalize(
                mean=torch.tensor(S2_MEAN),
                std=torch.tensor(S2_STD))

def pad_zero_10to12(img10: torch.Tensor) -> torch.Tensor:
    """
    把 10 通道 Sentinel-2 影像补成 12 通道，顺序：
    [B1,B2,B3,B4,B5,B6,B7,B8,B8A,B9,B11,B12]
    输入 img10 顺序: [B1,B2,B3,B4,B5,B6,B7,B8A,B11,B12]
    """
    c, h, w = img10.shape
    img12 = torch.zeros(12, h, w, dtype=img10.dtype, device=img10.device)

    # 复制已有波段
    img12[0]  = img10[0]  # B1
    img12[1]  = img10[1]  # B2
    img12[2]  = img10[2]  # B3
    img12[3]  = img10[3]  # B4
    img12[4]  = img10[4]  # B5
    img12[5]  = img10[5]  # B6
    img12[6]  = img10[6]  # B7
    # idx 7 留空（B8）→ 默认 0
    img12[8]  = img10[7]  # B8A
    # idx 9 留空（B9）→ 默认 0
    img12[10] = img10[8]  # B11
    img12[11] = img10[9]  # B12

    return img12

class MunichDataset(Dataset):

    def __init__(self,
                 data_root: str,
                 split: str = 'train',
                 band_indices=None,
                 transforms=None):
        """
        Args:
            data_root (str): 数据集根目录
            split (str): 'train' 或 'val'
            band_indices (list[int] | None): 若 None，则保留全部 13 通道；
                                             若给定列表，则按列表挑选通道（下标从 0 开始）。
            transforms: albumentations.Compose(...) 等
        """
        super().__init__()
        self.split = split
        self.transforms = transforms

        img_dir = os.path.join(data_root, 'img_dir', split)
        ann_dir = os.path.join(data_root, 'ann_dir', split)

        self.img_paths = sorted(glob.glob(os.path.join(img_dir, '*.tif')))
        self.ann_paths = sorted(glob.glob(os.path.join(ann_dir, '*.png')))

        assert len(self.img_paths) == len(self.ann_paths), \
            f"图像与标注数量不一致: {len(self.img_paths)} vs {len(self.ann_paths)}"

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        # ---------- 1. 读多光谱影像 ----------
        img_path = self.img_paths[idx]
        with rasterio.open(img_path) as src:
            img = src.read()                    # [C, H, W]  dtype=float32/uint16
            img = torch.from_numpy(img.astype(np.float32))

        # ---------- 2. 读单通道标签 ----------
        ann_path = self.ann_paths[idx]
        with rasterio.open(ann_path) as src:
            label = src.read(1)                 # 单波段
            label = torch.from_numpy(label.astype(np.int64))
        img = trans(img)
        img = pad_zero_10to12(img)
        sample_dict = {'rgb':img,'depth':label,'semseg':label}
        return sample_dict
        # return img, label


# ---------------- 快速测试 ----------------
# from collections import Counter
# if __name__ == '__main__':
#     ds = MunichDataset(
#         data_root='/root/autodl-tmp/demo/MultiMAEFloating/SegMunich',
#         split='val',
#         band_indices=None          # 13 通道；想要 12 通道就传 list(range(13)) 再删掉不要的
#     )
#     all_uniques = set()
#     class_counter = Counter()
#     for i in range(len(ds)):   # 或者 len(ds)
#         _, label = ds[i]
#         vals, cnts = np.unique(label, return_counts=True)
#         all_uniques.update(vals.tolist())
#         class_counter.update(dict(zip(vals.tolist(), cnts.tolist())))
#     print(len(ds))
#     print("出现过的类别:", sorted(all_uniques))
#     print("每个类别的像素数统计:")
    # total_pixels = sum(class_counter.values())
    # for k, v in sorted(class_counter.items()):
    #     ratio = v / total_pixels * 100
    #     print(f"  类别 {k}: {v} 像素，占比 {ratio:.2f}%")
