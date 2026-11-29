# SIGMAE: A Spectral-Index-Guided Foundation Model for Multispectral Remote Sensing

<p align="center">
  <img src="./structure/SIGMAE.png" alt="SIGMAE Overview" width="800"/>
</p>

<div align="center">

[![arXiv](https://img.shields.io/badge/arXiv-2603.07463-b31b1b.svg)](https://arxiv.org/abs/2603.07463)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.10+-ee4c2c.svg)](https://pytorch.org/)

</div>

## Introduction

**SIGMAE** (**S**pectral-**I**ndex-**G**uided **M**asked **A**uto**e**ncoder) is a self-supervised foundation model for multispectral remote sensing imagery. It extends Masked Autoencoders (MAE) by incorporating domain-specific spectral indices — such as NDVI, NDWI, and NDBI — as prior knowledge to guide a **Semantic Saliency-Guided Dynamic Token Masking (SSDTM)** strategy. Combined with a curriculum learning schedule, SIGMAE learns powerful spatial-spectral representations that transfer effectively to downstream tasks even with limited labeled data.

<p align="center">
  <em>Pretrained on BigEarthNet-S2 (12-band Sentinel-2) &bull; ViT-Base/Large architectures &bull; Supports classification, semantic segmentation, and change detection</em>
</p>

## Key Contributions

- **Spectral Index-Guided Masking:** Computes patch-level semantic saliency from NDVI, NDWI, and NDBI, then normalizes patch ranks within each image to guide visible-token selection.
- **Curriculum Learning Strategy:** Continuously changes visible-token selection from low-saliency patches, through random selection, to high-saliency patches. The curriculum length can be configured independently of the total training duration.
- **Strong Downstream Transfer:** Outperforms prior geospatial foundation models on five benchmarks across scene classification, semantic segmentation, object extraction, and change detection, even with 90% masking ratios and limited labeled data.
- **Parameter Efficient:** Achieves competitive or superior performance with fewer parameters compared to other remote sensing foundation models.

## Model Architecture

SIGMAE follows a Vision Transformer (ViT) encoder-decoder design:

1. **Input Adapter:** Under the supplied `in_domains: rgb` configuration, 12-band multispectral image patches are projected into token embeddings. NDVI, NDWI, and NDBI maps are computed separately and guide masking; they are not additional encoder input tokens in this configuration.
2. **SSDTM Masking:** Patch saliency ranks and uniform random noise are mixed according to the curriculum. The patches with the lowest mixed scores are kept as visible tokens; all remaining patches are masked.
3. **ViT Encoder:** Processes only the unmasked tokens through multiple transformer blocks.
4. **Task-Specific Decoders:** Reconstruct masked patches during pretraining; replaced by lightweight task heads (linear classifier, ConvNeXt, DPT, etc.) during finetuning.

| Model | Layers | Hidden Dim | Heads | Params |
|-------|--------|------------|-------|--------|
| SIGMAE-Base | 12 | 768 | 12 | ~118M |


## Datasets

| Task | Dataset | Description |
|------|---------|-------------|
| Pretraining | [BigEarthNet-S2](https://bigearth.net/) | 12-band Sentinel-2 multispectral patches (120x120) |
| Scene Classification | [EuroSAT](https://github.com/phelber/EuroSAT) | 10-class multispectral scenes (MS version) |
| Semantic Segmentation | [SegMunich](https://huggingface.co/datasets/GFM-Bench/SegMunich) | 13-class urban/peri-urban segmentation |
| Semantic Segmentation | [Wildfires](https://github.com/links-ads/burned-area-seg) | Wildfire-scar extraction ([paper](https://paperswithcode.com/paper/robust-burned-area-delineation-through)) |
| Change Detection | [OSCD](https://rcdaudt.github.io/oscd/) | Bi-temporal urban change detection |

## Installation

```bash
# Clone the repository
git clone https://github.com/zxk688/SIGMAE.git
cd SIGMAE

# Create environment
conda create -n sigmae python=3.10
conda activate sigmae

# Install PyTorch (CUDA 11.8 example)
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118

# Install dependencies imported by the pretraining path
pip install einops numpy scipy pyyaml pillow rasterio

# Additional dependencies imported by fine-tuning utilities and reference models
pip install scikit-learn albumentations opencv-python-headless matplotlib wandb pandas geopandas shapely tifffile ml-collections
```

### Requirements

- Python 3.8+
- PyTorch 1.10+
- einops
- numpy
- scipy
- PyYAML
- timm

## Pretraining

SIGMAE is pretrained on BigEarthNet-S2 12-band multispectral images using masked image modeling with spectral index guidance.

### Data Preparation

Download [BigEarthNet-S2](https://bigearth.net/) and set the dataset path in `cfgs/pretrain/bigearthnet.yaml` before running.

### Launch Pretraining

```bash
# Single GPU
python run_pretraining_sigmae_info_dynamic.py \
    --config cfgs/pretrain/bigearthnet.yaml \
    --output_dir ./output/pretrain \
    --batch_size 750

# Multi-GPU (DistributedDataParallel)
python -m torch.distributed.launch --nproc_per_node=8 \
    run_pretraining_sigmae_info_dynamic.py \
    --config cfgs/pretrain/bigearthnet.yaml \
    --output_dir ./output/pretrain \
    --batch_size 750
```

### Key Pretraining Configurations

| Parameter | Description | Default |
|-----------|-------------|---------|
| `input_size` | Input image resolution | 120 |
| `patch_size` | Patch size for tokenization | 8 |
| `num_encoded_tokens` | Number of visible tokens (controls masking ratio) | 114 |
| `decoder_dim` | Decoder hidden dimension | 256 |
| `decoder_depth` | Decoder transformer depth | 2 |
| `epochs` | Total pretraining epochs | 1000 |
| `curriculum_epochs` | Masking curriculum length; 0 follows `epochs` | 0 |
| `blr` | Base learning rate | 1e-4 |


## Finetuning

### Scene Classification (EuroSAT)

```bash

python run_finetuning_cls.py \
    --config cfgs/finetune/cls/cls.yaml \
    --finetune ./output/pretrain/checkpoint-999.pth \
    --data_path /path/to/EuroSAT_MS \
    --batch_size 20 \
    --epochs 50
```

### Semantic Segmentation

```bash
# SegMunich or Wildfires
python run_finetuning_semseg.py \
    --config cfgs/finetune/segmentation/segmentation.yaml \
    --finetune ./output/pretrain/checkpoint-999.pth \
    --output_dir ./output/finetune/wildfires \
    --batch_size 4 \
    --epochs 50
```

### Change Detection (OSCD)

```bash
python run_finetuning_change_detection.py \
    --config cfgs/finetune/change_detection/change-detection.yaml \
    --finetune ./output/pretrain/checkpoint-999.pth \
    --output_dir ./output/finetune/oscd \
    --batch_size 6 \
    --epochs 50
```

## Model Zoo

| Model | Pretraining Data | Weights |
|-------|-----------------|---------|
| SIGMAE-Base | BigEarthNet-S2 | [Baidu Netdisk](https://pan.baidu.com/s/1R1xw7PO1Wpy8aD6Y4BbcqQ?pwd=1113) (code: `1113`) |

Finetuned checkpoints for downstream tasks will be released upon acceptance.


## Citation

If you find this work useful, please cite:

```bibtex
@article{zhang2026sigmae,
  title={SIGMAE: A Spectral-Index-Guided Foundation Model for Multispectral Remote Sensing},
  author={Zhang, Xiaokang and Li, Bo and Zhou, Chufeng and Yu, Weikang and Zhang, Lefei},
  journal={arXiv preprint arXiv:2603.07463},
  year={2026}
}
```

## License

This project is released under the Apache 2.0 License.

## Acknowledgements

This project builds upon several open-source codebases:

- [MultiMAE](https://github.com/EPFL-VILAB/MultiMAE) — Multi-modal masked autoencoder framework
- [MAE](https://github.com/facebookresearch/mae) — Masked Autoencoders (Kaiming He et al.)
- [timm](https://github.com/rwightman/pytorch-image-models) — PyTorch image models
- [BEiT](https://github.com/microsoft/unilm/tree/master/beit) — BERT Pre-Training of Image Transformers
- [DeiT](https://github.com/facebookresearch/deit) — Data-efficient Image Transformers

We thank the authors of these works for making their code publicly available.
