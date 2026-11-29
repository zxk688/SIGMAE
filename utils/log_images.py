# Copyright (c) EPFL VILAB.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
import wandb

import utils
from utils.datasets_semseg import (ade_classes, hypersim_classes,
                                   nyu_v2_40_classes)


def inv_norm(tensor: torch.Tensor) -> torch.Tensor:
    """Inverse of the normalization that was done during pre-processing
    """
    inv_normalize = transforms.Normalize(
        mean=[-0.485 / 0.229, -0.456 / 0.224, -0.406 / 0.225],
        std=[1 / 0.229, 1 / 0.224, 1 / 0.225])

    return inv_normalize(tensor)



palette = {0 : (0, 0, 0), 
           1 : (255, 255, 255),     
           }

invert_palette = {v: k for k, v in palette.items()}

def convert_to_color(arr_2d, palette=palette):
    # print(arr_2d.shape)
    """ Numeric labels to RGB-color encoding """
    arr_3d = np.zeros((arr_2d.shape[0], arr_2d.shape[1], 3), dtype=np.uint8)

    for c, i in palette.items():
        m = arr_2d == c
        arr_3d[m] = i

    return arr_3d

def convert_from_color(arr_3d, palette=invert_palette):
    """ RGB-color encoding to grayscale labels """
    arr_2d = np.zeros((arr_3d.shape[0], arr_3d.shape[1]), dtype=np.uint8)

    for c, i in palette.items():
        m = np.all(arr_3d == np.array(c).reshape(1, 1, 3), axis=2)
        arr_2d[m] = i

    return arr_2d

from PIL import Image
import os
import cv2
from rasterio.windows import from_bounds
import rasterio
l2abands = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12"]


def calculate_ndvi(scene):  # 归一化植被指数（NDVI）
    scene = scene.cpu().numpy()
    NIR = scene[l2abands.index("B8")].astype(float)
    RED = scene[l2abands.index("B4")].astype(float)
    return (NIR - RED) / (NIR + RED + 1e-12)

def calculate_fdi(scene):
    scene = scene.cpu().numpy()
    NIR = scene[l2abands.index("B8")]
    RED2 = scene[l2abands.index("B6")] 
#    RED2 = cv2.resize(RED2, NIR.shape)
    # print(NIR.shape)
    SWIR1 = scene[l2abands.index("B11")]
    #SWIR1 = cv2.resize(SWIR1, NIR.shape)

    lambda_NIR = 832.9
    lambda_RED = 664.8
    lambda_SWIR1 = 1612.05
    NIR_prime = RED2 + (SWIR1 - RED2) * 10 * (lambda_NIR - lambda_RED) / (lambda_SWIR1 - lambda_RED)

    return NIR - NIR_prime

def calculate_nbr(image):
        # 提取 NIR 和 SWIR 通道
    nir = image[7, :, :]  # B8 通道 (NIR)
    swir = image[11, :, :]  # B12 通道 (SWIR)

    # 计算 NBR 指数
    nbr = (nir - swir) / (nir + swir + 1e-6)  # 加上小值以避免分母为零
    return nbr

def calculate_nbr2(image):
    # 提取 NIR 和 SWIR 通道
    # print(image.max(), image.min())
    B11 = image[10, :, :]  # B11 通道 
    B12 = image[11, :, :]  # B12 通道 

    # 计算 NBR 指数
    nbr2 = (B11 - B12) / (B11 + B12 + 1e-6)  # 加上小值以避免分母为零
    return nbr2


import matplotlib.pyplot as plt
def save_plain_fdi_image(fdi_tensor, output_path, colormap="viridis", vmin=-1, vmax=1):
    """
    保存没有标题和边框的 FDI 图像，确保不同图像的最小值映射到相同的颜色条。
    
    参数:
        fdi_tensor (torch.Tensor): 输入的 FDI 张量，形状为 [batch_size, H, W]。
        output_path (str): 保存图片的路径。
        colormap (str): matplotlib 使用的颜色映射（默认 "viridis"）。
        vmin (float): 颜色条的最小值，默认 -1。
        vmax (float): 颜色条的最大值，默认 1。
    """
    # 将张量从 GPU 转移到 CPU，并转换为 NumPy 数组
    # print(fdi_tensor.shape)
    # print(type(fdi_tensor))
    # fdi_np = fdi_tensor.squeeze(0).detach().cpu().numpy()  # 移除批量维度
    fdi_np = fdi_tensor
    print(fdi_np.max(), fdi_np.min())
    # 创建一个 Matplotlib 图形对象
    plt.figure(figsize=(10, 10))
    
    # 使用 vmin 和 vmax 确保所有图像都使用相同的颜色映射范围
    plt.imshow(fdi_np, cmap=colormap, vmin=vmin, vmax=vmax)
    plt.axis("off")  # 关闭坐标轴

    # 添加颜色条（color bar）
    # plt.colorbar()

    # 保存图片
    plt.savefig(output_path, dpi=100, bbox_inches="tight", pad_inches=0)
    plt.close()
    print(f"无标题的 FDI 图片已保存至: {output_path}")


@torch.no_grad()
def log_semseg_wandb(
        images1: torch.Tensor, 
        preds: List[np.ndarray], 
        gts: List[np.ndarray],
        image_count=4000, 
 
    ):

# wildfires
    image1_ave_dir = '/root/autodl-tmp/demo/MultiMAEFloating/0828/wildfires-soft/image1'
    pred_save_dir = '/root/autodl-tmp/demo/MultiMAEFloating/0828/wildfires-soft/pred'
    gt_save_dir = '/root/autodl-tmp/demo/MultiMAEFloating/0828/wildfires-soft/gt'
    image_ave_dir_np = '/root/autodl-tmp/demo/MultiMAEFloating/wildfires-soft/image_np'


    os.makedirs(image1_ave_dir, exist_ok=True)
    os.makedirs(pred_save_dir, exist_ok=True)
    os.makedirs(gt_save_dir, exist_ok=True)
    os.makedirs(image_ave_dir_np, exist_ok=True)


    image_count = min(len(images1), image_count)

    images1 = images1[:image_count]

    preds = preds[:image_count]
    gts = gts[:image_count]

    for i, (image1,  pred, gt) in enumerate(zip(images1, preds, gts)):

        image_rgb1 = normalize_channel_to_255(image1)
        image_np_path1 = os.path.join(image1_ave_dir, f"{i}.png")

        rgb_image_pil = Image.fromarray(image_rgb1)
        rgb_image_pil.save(image_np_path1)


        # # 将颜色映射应用到分割结果和深度图
        # print(pred.max())
        pred_colored = convert_to_color(pred)  # 自定义函数
        gt_colored = convert_to_color(gt)      # 自定义函数

        pred_path = os.path.join(pred_save_dir, f"{i}.png")

        cv2.imwrite(pred_path, pred_colored)

        gt_path = os.path.join(gt_save_dir, f"{i}.png")
        # 保存分割 GT
        cv2.imwrite(gt_path, gt_colored)


def log_semseg_wandb_cd(
        images1: torch.Tensor, 
        images2: torch.Tensor, 
        preds: List[np.ndarray], 
        gts: List[np.ndarray],
        depth_gts: List[np.ndarray],
        dataset_name: str = 'ade20k',
        image_count=4000, 
        prefix=""
    ):

# wildfires
    image1_ave_dir = '/root/autodl-tmp/demo/MultiMAEFloating/0828/wildfires/image1'
    image2_ave_dir = '/root/autodl-tmp/demo/MultiMAEFloating/0828/wildfires/image2'
    pred_save_dir = '/root/autodl-tmp/demo/MultiMAEFloating/0828/wildfires/pred'
    gt_save_dir = '/root/autodl-tmp/demo/MultiMAEFloating/0828/wildfires/gt'
    image_ave_dir_np = '/root/autodl-tmp/demo/MultiMAEFloating/wildfires/image_np'


    os.makedirs(image1_ave_dir, exist_ok=True)
    os.makedirs(image2_ave_dir, exist_ok=True)
    os.makedirs(pred_save_dir, exist_ok=True)
    os.makedirs(gt_save_dir, exist_ok=True)
    os.makedirs(image_ave_dir_np, exist_ok=True)


    image_count = min(len(images1), image_count)

    images1 = images1[:image_count]
    images2 = images2[:image_count]
    preds = preds[:image_count]
    gts = gts[:image_count]
    depth_gts = depth_gts[:image_count] if len(depth_gts) > 0 else None

    for i, (image1,image2,  pred, gt) in enumerate(zip(images1, images2, preds, gts)):

        image_rgb1 = normalize_channel_to_255(image1)
        image_np_path1 = os.path.join(image1_ave_dir, f"{i}.png")

        rgb_image_pil = Image.fromarray(image_rgb1)
        rgb_image_pil.save(image_np_path1)


        image_rgb2 = normalize_channel_to_255(image2)
        image_np_path2 = os.path.join(image2_ave_dir, f"{i}.png")

        rgb_image_pil = Image.fromarray(image_rgb2)
        rgb_image_pil.save(image_np_path2)

        # # 将颜色映射应用到分割结果和深度图
        pred_colored = convert_to_color(pred)  # 自定义函数
        gt_colored = convert_to_color(gt)      # 自定义函数

        pred_path = os.path.join(pred_save_dir, f"{i}.png")

        cv2.imwrite(pred_path, pred_colored)

        gt_path = os.path.join(gt_save_dir, f"{i}.png")
        # 保存分割 GT
        cv2.imwrite(gt_path, gt_colored)



def normalize_channel_to_255(image):
    if isinstance(image, np.ndarray):
        # 如果输入已经是 NumPy 数组，无需转换
        pass
    elif isinstance(image, torch.Tensor):
        # 如果输入是 PyTorch 张量，将其转换为 NumPy 数组
        image = image.cpu().numpy()
    else:
        raise TypeError(f"不支持的输入类型：{type(image)}")
    # print(image.shape)
    # image = image.numpy()
    # 提取 RGB 通道：B4 (Red), B3 (Green), B2 (Blue)
    red = image[3, :, :]   # B4
    green = image[2, :, :] # B3
    blue = image[1,:, :]  # B2

    def to_255(channel):
        channel_min, channel_max = channel.min(), channel.max()
        normalized = (channel - channel_min) / (channel_max - channel_min) * 255
        return normalized.astype(np.uint8)
    red = to_255(red)
    green = to_255(green)
    blue = to_255(blue)
    rgb_image = np.stack([red, green, blue], axis=-1)
    # rgb_image = (rgb_image.permute(2, 0, 1)).astype(np.uint8)
    return rgb_image

@torch.no_grad()
def log_taskonomy_wandb(
        preds: Dict[str, torch.Tensor], 
        gts: Dict[str, torch.Tensor], 
        image_count=8, 
        prefix=""
    ):
    pred_tasks = list(preds.keys())
    gt_tasks = list(gts.keys())
    if 'mask_valid' in gt_tasks:
        gt_tasks.remove('mask_valid')

    image_count = min(len(preds[pred_tasks[0]]), image_count)

    all_images = {}

    for i in range(image_count):

        # Log GTs
        for task in gt_tasks:
            gt_img = gts[task][i]
            if task == 'rgb':
                gt_img = inv_norm(gt_img)
            if gt_img.shape[0] == 1:
                gt_img = gt_img[0]
            elif gt_img.shape[0] == 2:
                gt_img = F.pad(gt_img, (0,0,0,0,0,1), mode='constant', value=0.0)

            gt_img = wandb.Image(gt_img, caption=f'GT #{i}')
            key = f'{prefix}_gt_{task}'
            if key not in all_images:
                all_images[key] = [gt_img]
            else:
                all_images[key].append(gt_img)

        # Log preds
        for task in pred_tasks:
            pred_img = preds[task][i]
            if task == 'rgb':
                pred_img = inv_norm(pred_img)
            if pred_img.shape[0] == 1:
                pred_img = pred_img[0]
            elif pred_img.shape[0] == 2:
                pred_img = F.pad(pred_img, (0,0,0,0,0,1), mode='constant', value=0.0)

            pred_img = wandb.Image(pred_img, caption=f'Pred #{i}')
            key = f'{prefix}_pred_{task}'
            if key not in all_images:
                all_images[key] = [pred_img]
            else:
                all_images[key].append(pred_img)

    wandb.log(all_images, commit=False)
