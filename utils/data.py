import torch
from rasterio.windows import from_bounds
import rasterio as rio
from rasterio import features
from shapely.geometry import LineString, Polygon
import geopandas as gpd
import os
import numpy as np
import pandas as pd

import rasterio
from rasterio.transform import from_origin
import cv2
from sklearn.preprocessing import MinMaxScaler
l1cbands = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B10", "B11", "B12"]
l2abands = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12"]

# offset from image border to sample hard negative mining samples
HARD_NEGATIVE_MINING_SAMPLE_BORDER_OFFSET = 1000  # meter


def split_line_gdf_into_segments(lines):
    def segments(curve):
        return list(map(LineString, zip(curve.coords[:-1], curve.coords[1:])))

    line_segments = []
    for geometry in lines.geometry:
        line_segments += segments(geometry)
    return gpd.GeoDataFrame(geometry=line_segments)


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

    
'''
数据 闭合曲线和非闭合曲线
闭合曲线转化为多边形，非闭合曲线分割然后组成线段
硬负样本挖掘 随即生成线段
然后将三者结合起来，作为数据
'''

class FloatingSeaObjectRegionDataset(torch.utils.data.Dataset):
    def __init__(self, root, region, output_size=224,
                 transform=None, hard_negative_mining=False,
                 use_l2a_probability=0):

        shapefile = os.path.join(root, region + ".shp")
        imagefile = os.path.join(root, region + ".tif")
        # imagefilel2a = os.path.join(root, region + "_l2a.tif")

        # if 0.5 use 50% of time L2A image (if available)
        # if 0 only L1C images are used
        # if 1 only L2A images are used
        self.use_l2a_probability = use_l2a_probability

        # return zero-element dataset if use_l2a_probability=1 but l2a file not available

        # if use_l2a_probability == 1 and not os.path.exists(imagefilel2a):
        #     self.lines = []#如果l2a不存在，会返回
        #     return  # break early out of this function

        self.transform = transform
        self.region = region

        self.imagefile = imagefile
        # self.imagefilel2a = imagefilel2a
        self.output_size = output_size

        with rio.open(imagefile) as src:
            self.imagemeta = src.meta
            self.imagebounds = tuple(src.bounds)
        #  打开一个地理空间栅格数据文件,提取图像的元数据（meta）和图像的边界（bounds）

        lines = gpd.read_file(shapefile)
        lines = lines.to_crs(self.imagemeta["crs"])
        #  读取矢量数据,然后转化为与栅格图像一致的坐标系统。

        # find closed lines, convert them to polygons and store them separately for later rasterization
        #  找到闭合线条，转化为多边形
        is_closed_line = lines.geometry.apply(line_is_closed)
        rasterize_polygons = lines.loc[is_closed_line].geometry.apply(Polygon)

        #  分割非闭合的线段 遍历这些线的各个点，并生成线段
        self.lines = split_line_gdf_into_segments(lines)
        #   初始化 self.lines 的硬负样本标识列
        self.lines["is_hnm"] = False

        # 硬负样本挖掘
        if hard_negative_mining:
            random_points = self.sample_points_for_hard_negative_mining()
            random_points["is_hnm"] = True
            self.lines = pd.concat([self.lines, random_points]).reset_index(drop=True)

        # remove line segments that are outside the image bounds
        self.lines = self.lines.loc[self.lines.geometry.apply(self.within_image)]

        # take lines to rasterize 硬负样本不进行栅格化
        rasterize_lines = self.lines.loc[~self.lines["is_hnm"]].geometry

        # combine with polygons to rasterize
        self.rasterize_geometries = pd.concat([rasterize_lines, rasterize_polygons])

    def within_image(self, geometry):
        left, bottom, right, top = geometry.bounds
        ileft, ibottom, iright, itop = self.imagebounds
        #                 bottom  
        #            right     left
        #                 top
        return ileft < left and iright > right and itop > top and ibottom < bottom

    def sample_points_for_hard_negative_mining(self):
        # hard negative mining:
        # get some random negatives from the image bounds to ensure that the model can learn on negative examples
        # e.g. land, clouds, etc
        #  生成的随机点位于图像的边界之内，但远离图像的边缘
        with rio.open(self.imagefile) as src:
            left, bottom, right, top = src.bounds

        #  为了防止在图像边界太窄的情况下采样点无法生成，因为偏移量过大可能会使可采样区域变得非常狭小
        offset = HARD_NEGATIVE_MINING_SAMPLE_BORDER_OFFSET  # m
        assert top - bottom > 2 * HARD_NEGATIVE_MINING_SAMPLE_BORDER_OFFSET, f"Hard Negative Mining offset 2x{HARD_NEGATIVE_MINING_SAMPLE_BORDER_OFFSET}m too large for the image height: {top - bottom}m"
        assert right - left > 2 * HARD_NEGATIVE_MINING_SAMPLE_BORDER_OFFSET, f"Hard Negative Mining offset 2x{HARD_NEGATIVE_MINING_SAMPLE_BORDER_OFFSET}m too large for the image width: {right - left}m"
        N_random_points = len(self.lines)

        # sample random x positions within bounds
        zx = np.random.rand(N_random_points)
        zx *= ((right - offset) - (left + offset))
        #  最终将这些随机数平移到图像的实际范围内，确保采样点位于图像的有效区域，并且离边界有 offset 的距离。
        zx += left + offset

        # sample random y positions within bounds
        zy = np.random.rand(N_random_points)
        zy *= ((top - offset) - (bottom + offset))
        zy += bottom + offset

        return gpd.GeoDataFrame(geometry=gpd.points_from_xy(zx, zy))

    def __len__(self):
        return len(self.lines)


    def __getitem__(self, index):
        # print(f"Getting item {index} from {self.region}")
        line = self.lines.iloc[index]
        left, bottom, right, top = line.geometry.bounds

        width = right - left
        height = top - bottom

        #  buffer_left_right 和 buffer_bottom_top 是缓冲区的大小，依据 self.output_size 计算，用来确保生成的图像有足够的边界
        buffer_left_right = (self.output_size * 10 - width) / 2
        left -= buffer_left_right
        right += buffer_left_right

        # buffer_bottom_top = (self.output_size[1] * 10 - height) / 2
        buffer_bottom_top = (self.output_size * 10 - height) / 2
        bottom -= buffer_bottom_top
        top += buffer_bottom_top

        #  坐标边界 (left, bottom, right, top) 和图像的空间变换矩阵 self.imagemeta["transform"]，创建一个用于提取图像的窗口。
        window = from_bounds(left, bottom, right, top, self.imagemeta["transform"])

        imagefile = self.imagefile

        # if os.path.exists(self.imagefilel2a):
        #     if np.random.rand() > self.use_l2a_probability:#0，1之间的随机数
        #         imagefile = self.imagefilel2a

        # if os.path.exists(self.imagefilel2a):#只用l2a
        #     imagefile = self.imagefilel2a
        
        with rio.open(imagefile) as src:
            image = src.read(window=window)
        
            # keep only 12 l2al2abands: delete 10th band (nb: 9 because start idx=0)image 只保留与 L2A 数据对应的 12 个波段
            if (image.shape[0] == 13):  # is L1C Sentinel 2 data
                image = image[[l1cbands.index(b) for b in l2abands]]

            #src.window_transform(window) 计算出指定窗口的空间变换矩阵，通常用于将图像像素坐标转换为地理坐标。
            win_transform = src.window_transform(window)

        h_, w_ = image[0].shape
        assert h_ > 0 and w_ > 0, f"{self.region}-{index} returned image size {image[0].shape}"
        # only rasterize the not-hard negative mining samples

        # 将几何对象（如线段或多边形）栅格化成掩膜（mask）。只对不是硬负样本（hard negative mining samples）的几何对象进行栅格化
        mask = features.rasterize(self.rasterize_geometries, all_touched=True,
                                  transform=win_transform, out_shape=image[0].shape)

        # if feature is near the image border, image wont be the desired output size
        H, W = self.output_size, self.output_size
        c, h, w = image.shape
        dh = (H - h) / 2
        dw = (W - w) / 2
        image = np.pad(image, [(0, 0), (int(np.ceil(dh)), int(np.floor(dh))),
                               (int(np.ceil(dw)), int(np.floor(dw)))])

        mask = np.pad(mask, [(int(np.ceil(dh)), int(np.floor(dh))),
                             (int(np.ceil(dw)), int(np.floor(dw)))])

        mask = mask.astype(float)
        image = image.astype(float)

        ################################
        # if self.transform is not None:
            # image, mask, ndvi = self.transform(image, mask)
        # cv2.imwrite(os.path.join('masks',f"{self.region} item {index}"+'.png'),mask*255)
        # ndvi = np.expand_dims(calculate_ndvi(image),0)
        
        image = torch.Tensor(image)
        mask = torch.Tensor(mask)
        image = trans(image)
        fdi = calculate_fdi(image)
        ndvi = calculate_ndvi(image)  
        ndwi = calculate_ndwi(image)
        ndbi = calculate_ndbi(image)

        fdi = torch.unsqueeze(fdi, dim=0)
        
        ndvi = torch.unsqueeze(ndvi, dim=0)    

        ndwi = torch.unsqueeze(ndwi, dim=0)
        
        ndbi = torch.unsqueeze(ndbi, dim=0)      
        # mask = mask.unsqueeze(0)   
        ################################
        stacked = torch.cat([ndvi, ndwi, ndbi], dim=0)  # [2, 224, 224]
        #   处理缺失值

        image = np.nan_to_num(image)
        assert not np.isnan(image).any()
        assert not np.isnan(mask).any()
        image = torch.tensor(image)
        # rgb_image = image[[1, 2, 3], :, :]  # 提取 B2, B3, B4 通道
        # print(image.shape, fdi.shape)
        # image = torch.cat([image, fdi], dim=0)
        sample_dict = {'rgb':image,'depth':stacked,'semseg':mask}

        return sample_dict



class FloatingSeaObjectDataset(torch.utils.data.ConcatDataset):
    def __init__(self, root, fold="train", seed=0, **kwargs):
        assert fold in ["train", "val", "test"]

        # make regions variable available to the outside
        # self.regions = get_region_split(seed)[fold]
        # self.regions = ["kolkata_20201115",  "accra_20181031","vungtau_20180423"]
        self.regions = split_gions(fold)
        # initialize a concat dataset with the corresponding regions
        super().__init__(
            [FloatingSeaObjectRegionDataset(root, region, **kwargs) for region in self.regions]
        )


def split_gions(fold):
    if fold == 'train':
         regions=[
    # "accra_20181031",
    # "biscay_20180419",
    # "danang_20181005",
    # "kentpointfarm_20180710",
    "kolkata_20201115",
    "lagos_20190101",
    "lagos_20200505",
    "london_20180611",
    "longxuyen_20181102",
    "mandaluyong_20180314",  
    "neworleans_20200202",
    "panama_20190425",
    "portalfredSouthAfrica_20180601",
    # "riodejaneiro_20180504",
    "sandiego_20180804",
    "sanfrancisco_20190219", 
    "shengsi_20190615",
    "suez_20200403",
    # "tangshan_20180130",
    # "toledo_20191221",
    "tungchungChina_20190922",
    # "tunisia_20180715",
    "turkmenistan_20181030",
    "venice_20180630",
    "venice_20180928",
    "vungtau_20180423"
    ]
    else:
        regions=[ 'accra_20181031',
    "biscay_20180419",
    "danang_20181005",
    "kentpointfarm_20180710"
    ]

    return regions

def calculate_ndvi(scene):  # 归一化植被指数（NDVI）
    NIR = scene[l2abands.index("B8")]
    RED = scene[l2abands.index("B4")]
    return (NIR - RED) / (NIR + RED + 1e-5)

def calculate_ndwi(scene):  
    NIR = scene[l2abands.index("B8")]
    band3 = scene[l2abands.index("B3")]
    return ( - NIR + band3) / (NIR + band3 + 1e-5)

def calculate_ndbi(scene):  
    NIR = scene[l2abands.index("B8")]
    SWIR = scene[l2abands.index("B11")]
    return (SWIR - NIR) / (SWIR + NIR + 1e-5)


def calculate_fdi(scene):
    # tbd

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

def line_is_closed(linestringgeometry):
    coordinates = np.stack(linestringgeometry.xy).T
    first_point = coordinates[0]
    last_point = coordinates[-1]
    return bool((first_point == last_point).all())


# dataset = FloatingSeaObjectDataset('/root/autodl-tmp/demo/data', "train")

# for i in range(len(dataset)):
#     data = dataset[i]
#     stacked = data['depth']
