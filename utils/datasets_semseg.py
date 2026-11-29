# Copyright (c) EPFL VILAB.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# Based on BEiT, timm, DINO, DeiT and MAE-priv code bases
# https://github.com/microsoft/unilm/tree/master/beit
# https://github.com/rwightman/pytorch-image-models/tree/master/timm
# https://github.com/facebookresearch/deit
# https://github.com/facebookresearch/dino
# https://github.com/BUPT-PRIV/MAE-priv
# --------------------------------------------------------
from typing import Dict, Tuple
from .data import FloatingSeaObjectDataset
from .transforms_s import get_transform
import numpy as np
import torch

try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
except:
    print('albumentations not installed')
import cv2
import torch.nn.functional as F

from utils import (IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD, PAD_MASK_VALUE,
                   SEG_IGNORE_INDEX)

from .dataset_folder import ImageFolder, MultiTaskImageFolder


def simple_transform(train: bool,
                     additional_targets: Dict[str, str],
                     input_size: int =512,
                     pad_value=0,
                     pad_mask_value: int =PAD_MASK_VALUE):
    """Default transform for semantic segmentation, applied on all modalities

    During training:
        1. Random horizontal Flip
        2. Rescaling so that longest side matches input size
        3. Color jitter (for RGB-modality only)
        4. Large scale jitter (LSJ)
        5. Padding
        6. Random crop to given size
        7. Normalization with ImageNet mean and std dev

    During validation / test:
        1. Rescaling so that longest side matches given size
        2. Padding
        3. Normalization with ImageNet mean and std dev
     """

    def custom_color_jitter(image, **kwargs):
        # 为了不改变通道数，直接进行简单的随机增益处理
        noise = (np.random.rand(*image.shape) - 0.5) * 0.4  # 随机噪声
        return np.clip(image + noise, 0, 255).astype(np.uint8)  # 确保值在合理范围内
    

    if train:
        transform = A.Compose([
            A.HorizontalFlip(p=0.5),
            A.LongestMaxSize(max_size=input_size, p=1),
            A.Lambda(image=custom_color_jitter, p=0.5),  # 使用自定义颜色抖动
            A.RandomScale(scale_limit=(0.1, 2.0), p=1),  # LSJ
            A.PadIfNeeded(min_height=input_size, min_width=input_size,
                          position=A.PadIfNeeded.PositionType.TOP_LEFT,
                          border_mode=cv2.BORDER_CONSTANT,
                          value=pad_value),
            A.RandomCrop(height=input_size, width=input_size, p=1),
            A.Normalize(mean=[0, 0, 0, 0], std=[1, 1, 1, 1]),  # 针对四通道数据的归一化
            ToTensorV2(),
        ], additional_targets=additional_targets)

    else:
        transform = A.Compose([
            A.LongestMaxSize(max_size=input_size, p=1),
            A.PadIfNeeded(min_height=input_size, min_width=input_size,
                          position=A.PadIfNeeded.PositionType.TOP_LEFT,
                          border_mode=cv2.BORDER_CONSTANT,
                          value=pad_value),
            A.Normalize(mean=[0, 0, 0, 0], std=[1, 1, 1, 1]),  # 针对四通道数据的归一化
            ToTensorV2(),
        ], additional_targets=additional_targets)

    return transform

def convert_to_onehot(arr_2d):
    arr_2d[arr_2d==10] = 1
    arr_2d[arr_2d==20] = 2
    arr_2d[arr_2d==30] = 3
    arr_2d[arr_2d==40] = 4
    arr_2d[arr_2d==50] = 5
    arr_2d[arr_2d==60] = 6
    arr_2d[arr_2d==70] = 7
    return arr_2d

    
    
class DataAugmentationForSemSeg(object):
    """Data transform / augmentation for semantic segmentation downstream tasks.
    """

    def __init__(self, transform, seg_num_classes, seg_ignore_index=SEG_IGNORE_INDEX, standardize_depth=True,
                 seg_reduce_zero_label=False, seg_use_void_label=False):

        self.transform = transform
        self.seg_num_classes = seg_num_classes
        self.seg_ignore_index = seg_ignore_index
        self.standardize_depth = standardize_depth
        self.seg_reduce_zero_label = seg_reduce_zero_label
        self.seg_use_void_label = seg_use_void_label

    @staticmethod
    def standardize_depth_map(img, mask_valid=None, trunc_value=0.1):
        img[img == PAD_MASK_VALUE] = torch.nan
        if mask_valid is not None:
            # This is if we want to apply masking before standardization
            img[~mask_valid] = torch.nan
        sorted_img = torch.sort(torch.flatten(img))[0]
        # Remove nan, nan at the end of sort
        num_nan = sorted_img.isnan().sum()
        if num_nan > 0:
            sorted_img = sorted_img[:-num_nan]
        # Remove outliers
        trunc_img = sorted_img[int(trunc_value * len(sorted_img)): int((1 - trunc_value) * len(sorted_img))]
        trunc_mean = trunc_img.mean()
        trunc_var = trunc_img.var()
        eps = 1e-6
        # Replace nan by mean
        img = torch.nan_to_num(img, nan=trunc_mean)
        # Standardize
        img = (img - trunc_mean) / torch.sqrt(trunc_var + eps)
        return img

    def seg_adapt_labels(self, img):
        # print()
        if self.seg_use_void_label:
            # Set void label to num_classes
            if self.seg_reduce_zero_label:
                pad_replace = self.seg_num_classes + 1
            else:
                pad_replace = self.seg_num_classes
        else:
            # pad_replace = self.seg_ignore_index
            pad_replace = 6
        img[img == PAD_MASK_VALUE] = pad_replace
        # print(torch.unique(img))
        if self.seg_reduce_zero_label:
            # img[img == 0] = self.seg_ignore_index
            img[img == 0] = 6
            img = img - 1
            # img[img == self.seg_ignore_index - 1] = self.seg_ignore_index
        
        # print(torch.unique(img))
        return img

    def __call__(self, task_dict):
        # print(task_dict)#进来的都是pillow
        # Need to replace rgb key to image
        task_dict['image'] = task_dict.pop('rgb')
        

        # Convert to np.array
        task_dict = {k: np.array(v) for k, v in task_dict.items()}
        # task_dict['image'] = task_dict['image'][:,:,:3]#modified
        # print('seg_adapt_labels',np.max(task_dict['semseg'] ),np.min(task_dict['semseg'] ))
        task_dict = self.transform(**task_dict)
        # print(torch.max(task_dict['image']),torch.min(task_dict['image']))
        # print(torch.max(task_dict['depth']),torch.min(task_dict['depth']))
        # print('transform:',torch.max(task_dict['semseg']),torch.min(task_dict['semseg']))

        # And then replace it back to rgb
        task_dict['rgb'] = task_dict.pop('image')

        
        for task in task_dict:
            if task in ['depth']:
                img = task_dict[task].to(torch.float)
                
                if (torch.max(img)!=0):
                    # img = (2*(img-torch.min(img))/(torch.max(img)-torch.min(img))-1)
                    img = task_dict[task] /255
                    
                if self.standardize_depth:
                    # Mask valid set to None here, as masking is applied after standardization
                    img = self.standardize_depth_map(img, mask_valid=None)
                if 'mask_valid' in task_dict:
                    mask_valid = (task_dict['mask_valid'] == 255).squeeze()
                    img[~mask_valid] = 0.0
                task_dict[task] = img.unsqueeze(0)
            elif task in ['rgb']:
                task_dict[task] = task_dict[task].to(torch.float)
       
            elif task in ['semseg']:

                img = task_dict[task].to(torch.long)
                # img = task_dict[task]
                # print('before',torch.max(img),torch.min(img))
                # img = self.seg_adapt_labels(img)# eliminate error labels
                # print('seg_adapt_labels',torch.unique(img))
                task_dict[task] = convert_to_onehot(img)# modeified from 0,10,20 to 0,1,2,
                
                
            elif task in ['pseudo_semseg']:
                # If it's pseudo-semseg, then it's an input modality and should therefore be resized
                img = task_dict[task]
                img = F.interpolate(img[None,None,:,:], scale_factor=0.25, mode='nearest').long()[0,0]
                task_dict[task] = img

        return task_dict


def build_semseg_dataset(args):
    # transform = DataAugmentationForSemSeg(transform=transform, seg_num_classes=args.num_classes,
    #                                       standardize_depth=args.standardize_depth,
    #                                       seg_reduce_zero_label=args.seg_reduce_zero_label,
    #                                       seg_use_void_label=args.seg_use_void_label)
    # prefixes = {'depth': 'pseudo_'} if args.load_pseudo_depth else None
    # return MultiTaskImageFolder(data_path, args.all_domains, transform=transform, prefixes=prefixes, max_images=max_images)
    dataset = FloatingSeaObjectDataset(args.data_path, fold="train", transform=get_transform("train", intensity=args.augmentation_intensity, add_fdi_ndvi=args.add_fdi_ndvi),
                                       output_size=args.input_size, seed=args.seed)
    return dataset

def build_semseg_dataset_test(args):
    
    dataset = FloatingSeaObjectDataset(args.data_path, fold="test", transform=get_transform("test", intensity=args.augmentation_intensity, add_fdi_ndvi=args.add_fdi_ndvi),
                                       output_size=args.input_size, seed=args.seed)
    return dataset

def build_semseg_dataset_val(args):
    
    dataset = FloatingSeaObjectDataset(args.data_path, fold="val", transform=get_transform("test", intensity=args.augmentation_intensity, add_fdi_ndvi=args.add_fdi_ndvi),
                                       output_size=args.input_size, seed=args.seed)
    return dataset

def ade_classes():
    """ADE20K class names for external use."""
    return [
        'wall', 'building', 'sky', 'floor', 'tree', 'ceiling', 'road', 'bed ',
        'windowpane', 'grass', 'cabinet', 'sidewalk', 'person', 'earth',
        'door', 'table', 'mountain', 'plant', 'curtain', 'chair', 'car',
        'water', 'painting', 'sofa', 'shelf', 'house', 'sea', 'mirror', 'rug',
        'field', 'armchair', 'seat', 'fence', 'desk', 'rock', 'wardrobe',
        'lamp', 'bathtub', 'railing', 'cushion', 'base', 'box', 'column',
        'signboard', 'chest of drawers', 'counter', 'sand', 'sink',
        'skyscraper', 'fireplace', 'refrigerator', 'grandstand', 'path',
        'stairs', 'runway', 'case', 'pool table', 'pillow', 'screen door',
        'stairway', 'river', 'bridge', 'bookcase', 'blind', 'coffee table',
        'toilet', 'flower', 'book', 'hill', 'bench', 'countertop', 'stove',
        'palm', 'kitchen island', 'computer', 'swivel chair', 'boat', 'bar',
        'arcade machine', 'hovel', 'bus', 'towel', 'light', 'truck', 'tower',
        'chandelier', 'awning', 'streetlight', 'booth', 'television receiver',
        'airplane', 'dirt track', 'apparel', 'pole', 'land', 'bannister',
        'escalator', 'ottoman', 'bottle', 'buffet', 'poster', 'stage', 'van',
        'ship', 'fountain', 'conveyer belt', 'canopy', 'washer', 'plaything',
        'swimming pool', 'stool', 'barrel', 'basket', 'waterfall', 'tent',
        'bag', 'minibike', 'cradle', 'oven', 'ball', 'food', 'step', 'tank',
        'trade name', 'microwave', 'pot', 'animal', 'bicycle', 'lake',
        'dishwasher', 'screen', 'blanket', 'sculpture', 'hood', 'sconce',
        'vase', 'traffic light', 'tray', 'ashcan', 'fan', 'pier', 'crt screen',
        'plate', 'monitor', 'bulletin board', 'shower', 'radiator', 'glass',
        'clock', 'flag'
    ]


def hypersim_classes():
    """Hypersim class names for external use."""
    return [
        'wall', 'floor', 'cabinet', 'bed', 'chair', 'sofa', 'table', 'door', 
        'window', 'bookshelf', 'picture', 'counter', 'blinds', 'desk', 'shelves', 
        'curtain', 'dresser', 'pillow', 'mirror', 'floor-mat', 'clothes', 
        'ceiling', 'books', 'fridge', 'TV', 'paper', 'towel', 'shower-curtain', 
        'box', 'white-board', 'person', 'night-stand', 'toilet', 'sink', 'lamp',
        'bathtub', 'bag', 'other-struct', 'other-furntr', 'other-prop'
    ]


def nyu_v2_40_classes():
    """NYUv2 40 class names for external use."""
    return [
        'wall', 'floor', 'cabinet', 'bed', 'chair', 'sofa']
