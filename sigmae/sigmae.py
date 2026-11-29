
import itertools
import math
from collections import OrderedDict
from functools import partial
from typing import Dict, List, Optional, Union

import torch
from einops import rearrange, repeat
from torch import nn
from torch.distributions.dirichlet import Dirichlet

from utils.registry import register_model

from .sigmae_utils import Block, trunc_normal_


__all__ = [
    'pretrain_sigmae_base',
    'pretrain_sigmae_large',
    'multivit_base',
    'multivit_large',
]

import torch
import torch.nn.functional as F
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from math import floor
import numpy as np


def calculate_patches_4d(index_tensor, patch_size):
    """
    计算每个 patch 的元素绝对值均值和标准差。

    参数:
        index_tensor (torch.Tensor): 输入的光谱指数，形状为 [batch_size, 1, H, W]。
        patch_size (int | tuple): Patch 的高和宽。

    返回:
        patch_abs_means (torch.Tensor): 每个 patch 的元素绝对值均值，形状为 [batch_size, patch_count]。
        patch_stds (torch.Tensor): 每个 patch 的标准差，形状为 [batch_size, patch_count]。
    """
    B, C, H, W = index_tensor.shape
    patch_h, patch_w = (patch_size, patch_size) if isinstance(patch_size, int) else patch_size
    assert C == 1, "输入的光谱指数 tensor 应该是单通道的。"
    assert H % patch_h == 0 and W % patch_w == 0, "输入的高宽必须是 patch 大小的整数倍。"

    # 去掉单通道维度
    index_tensor = index_tensor.squeeze(1)  # [batch_size, H, W]

    # 划分为 non-overlapping patches
    patches = index_tensor.unfold(1, patch_h, patch_h).unfold(2, patch_w, patch_w)
    # patches 形状为 [batch_size, num_patches_H, num_patches_W, patch_size, patch_size]

    # 对应论文式 (1): 分子为 mu_k(|A_i|)，分母使用 sigma_k(A_i)。
    patch_abs_means = patches.abs().mean(dim=(-1, -2))
    patch_stds = patches.std(dim=(-1, -2), unbiased=False)

    # 展平为 [batch_size, patch_count]
    patch_abs_means = patch_abs_means.view(B, -1)
    patch_stds = patch_stds.view(B, -1)

    return patch_abs_means, patch_stds


def percentile_rank_normalize(scores):
    """Apply Eq. (2) independently to every image in a batch.

    The smallest score receives rank 1 (normalized value 0), and the largest
    receives rank L (normalized value 1). Consequently, only the within-image
    patch ordering is retained before SSM is mixed with U(0, 1) noise.
    """
    if scores.ndim != 2:
        raise ValueError("scores must have shape [batch_size, num_patches]")

    batch_size, num_patches = scores.shape
    if num_patches <= 1:
        return torch.zeros_like(scores)

    sorted_indices = torch.argsort(scores, dim=1, descending=False)
    zero_based_ranks = torch.empty_like(sorted_indices)
    rank_values = torch.arange(num_patches, device=scores.device)
    rank_values = rank_values.unsqueeze(0).expand(batch_size, -1)
    zero_based_ranks.scatter_(dim=1, index=sorted_indices, src=rank_values)

    return zero_based_ranks.to(dtype=scores.dtype) / float(num_patches - 1)




class SIGMAE(nn.Module):

    def __init__(self,
                 input_adapters: Dict[str, nn.Module],
                 output_adapters: Optional[Dict[str, nn.Module]],
                 num_global_tokens: int = 1,
                 dim_tokens: int = 768,
                 depth: int = 12,
                 num_heads: int = 12,
                 mlp_ratio: float = 4.0,
                 qkv_bias: bool = True,
                 drop_rate: float = 0.0,
                 attn_drop_rate: float = 0.0,
                 drop_path_rate: float = 0.0,
                 norm_layer: nn.Module = partial(nn.LayerNorm, eps=1e-6)):
        super().__init__()

        # Initialize input and output adapters
        for adapter in input_adapters.values():
            adapter.init(dim_tokens=dim_tokens)
        self.input_adapters = nn.ModuleDict(input_adapters)
        #######################change**************************
        if output_adapters is not None:
            for adapter in output_adapters.values():
                adapter.init(dim_tokens_enc=dim_tokens)
            self.output_adapters = nn.ModuleDict(output_adapters)
        else:
            self.output_adapters = None
        #######################change**************************


        # Additional learnable tokens that can be used by encoder to process/store global information
        self.num_global_tokens = num_global_tokens
        # print('self.num_global_tokens', self.num_global_tokens)
        self.global_tokens = nn.Parameter(torch.zeros(1, num_global_tokens, dim_tokens))
        trunc_normal_(self.global_tokens, std=0.02)
        
        # Transformer encoder
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule
    
        self.encoder = nn.Sequential(*[
            Block(dim=dim_tokens, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias,
                  drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer)
            for i in range(depth)
        ])


        self.apply(self._init_weights)
        for name, m in self.named_modules():
            if isinstance(m, nn.Linear):
                if 'qkv' in name:
                    # treat the weights of Q, K, V separately
                    val = math.sqrt(6. / float(m.weight.shape[0] // 3 + m.weight.shape[1]))
                    nn.init.uniform_(m.weight, -val, val)
                elif 'kv' in name:
                    # treat the weights of K, V separately
                    val = math.sqrt(6. / float(m.weight.shape[0] // 2 + m.weight.shape[1]))
                    nn.init.uniform_(m.weight, -val, val)

            if isinstance(m, nn.Conv2d):
                if '.proj' in name:
                    # From MAE, initialize projection like nn.Linear (instead of nn.Conv2d)
                    w = m.weight.data
                    nn.init.xavier_uniform_(w.view([w.shape[0], -1]))

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def get_num_layers(self):
        return len(self.encoder)

    @torch.jit.ignore
    def no_weight_decay(self):
        no_wd_set = {'global_tokens'}

        for task, adapter in self.input_adapters.items():
            if hasattr(adapter, 'no_weight_decay'):
                to_skip = adapter.no_weight_decay()
                to_skip = set([f'input_adapters.{task}.{name}' for name in to_skip])
                no_wd_set = no_wd_set | to_skip

        for task, adapter in self.output_adapters.items():
            if hasattr(adapter, 'no_weight_decay'):
                to_skip = adapter.no_weight_decay()
                to_skip = set([f'output_adapters.{task}.{name}' for name in to_skip])
                no_wd_set = no_wd_set | to_skip

        return no_wd_set

    def sample_alphas(self, B: int, n_tasks: int, alphas: float = 1.0, eps: float = 1e-5):
        """
        Sample alphas for Dirichlet sampling such that tasks are first uniformly chosen and then Dirichlet sampling
        is performed over the chosen ones.

        :param B: Batch size
        :param n_tasks: Number of input tasks
        :param alphas: Float or list to multiply task choices {0,1} by
        :param eps: Small constant since Dirichlet alphas need to be positive
        """
        valid_task_choices = torch.Tensor([list(i) for i in itertools.product([0, 1], repeat=n_tasks)][1:])
        rand_per_sample_choice = torch.randint(0, len(valid_task_choices), (B,))
        alphas_tensor = torch.index_select(valid_task_choices, 0, rand_per_sample_choice)
        alphas_tensor = alphas_tensor * torch.tensor(alphas) + eps
        return alphas_tensor

    def generate_random_masks(self,
                            input_tokens: Dict[str, torch.Tensor],
                            num_encoded_tokens: int,
                            alphas: Union[float, List[float]] = 1.0,
                            sample_tasks_uniformly: bool = False) :

        B = list(input_tokens.values())[0].shape[0]
        device = list(input_tokens.values())[0].device

        alphas = [alphas] * len(input_tokens) if isinstance(alphas, float) else alphas
        if sample_tasks_uniformly:
            alphas = self.sample_alphas(B, len(input_tokens), alphas=alphas)
            task_sampling_dist = Dirichlet(alphas).sample().to(device)
        else:
            task_sampling_dist = Dirichlet(torch.Tensor(alphas)).sample((B,)).to(device)

        samples_per_task = (task_sampling_dist * num_encoded_tokens).round().long()  # 20  2
        
        task_masks = []

        num_tokens_per_task = [task_tokens.shape[1] for task_tokens in input_tokens.values()]
        for i, num_tokens in enumerate(num_tokens_per_task):
            # Use noise to shuffle arange
            noise = torch.rand(B, num_tokens, device=device)  # noise in [0, 1]
            ids_arange_shuffle = torch.argsort(noise, dim=1)  # ascend: small is keep, large is remove
            mask = torch.arange(num_tokens, device=device).unsqueeze(0).expand(B, -1) # 0-195
            mask = torch.gather(mask, dim=1, index=ids_arange_shuffle) # 根据ids_arange_shuffle进行排序
            # print('mask',mask.shape)
            # 0 is keep (unmasked), 1 is remove (masked)
            mask = torch.where(mask < samples_per_task[:, i].unsqueeze(1), 0, 1)  #  200 196
            
            task_masks.append(mask)

        mask_all = torch.cat(task_masks, dim=1)
   
        ids_shuffle = torch.argsort(mask_all + torch.rand_like(mask_all.float()), dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        ids_keep = ids_shuffle[:, :num_encoded_tokens]

        # Update binary mask to adjust for task rounding
        mask_all = torch.ones_like(mask_all)
        mask_all[:, :num_encoded_tokens] = 0
        # Unshuffle to get the binary mask
        mask_all = torch.gather(mask_all, dim=1, index=ids_restore)
        # print(mask_all.shape)
        # Split to get task masks
        task_masks = torch.split(mask_all, num_tokens_per_task, dim=1)
        # Convert to dict
        task_masks = {domain: mask for domain, mask in zip(input_tokens.keys(), task_masks)}

        return task_masks, ids_keep, ids_restore
    

    def generate_random_masks_mae(self,
      
        input_tokens: Dict[str, torch.Tensor],
        stacked,
        num_encoded_tokens: int,
        current_epoch: int,
        total_epochs: int,
        initial_noise_ratio: float = 0.5):
        """
        Apply random masking instead of Dirichlet sampling.

        :param input_tokens: Dictionary of tensors to sample num_encoded_tokens from
        :param num_encoded_tokens: Number of tokens to select
        """
        B = list(input_tokens.values())[0].shape[0]  # Batch size
        device = list(input_tokens.values())[0].device

        task_masks = {}
        ids_keep_per_task = {}
        ids_restore_per_task = {}

        for domain, task_tokens in input_tokens.items():
            N, L, D = task_tokens.shape
            len_keep = num_encoded_tokens  # Prevent over-indexing

            noise = torch.rand(N, L, device=device)  # Random noise
            ids_shuffle = torch.argsort(noise, dim=1)  # Shuffle indices
            ids_restore = torch.argsort(ids_shuffle, dim=1)  # Restore indices
            ids_keep = ids_shuffle[:, :len_keep]  # Indices to keep

            # Generate binary mask: 0 = keep, 1 = remove
            mask = torch.ones([N, L], device=device)
            mask[:, :len_keep] = 0
            mask = torch.gather(mask, dim=1, index=ids_restore)

            # Store masks and indices
            task_masks[domain] = mask


        return task_masks, ids_keep, ids_restore



    def generate_sigmae_masks(        
        self,
        input_tokens: Dict[str, torch.Tensor],
        stacked,
        num_encoded_tokens_all: int,
        current_epoch: int,
        total_epochs: int,
        curriculum_epochs: Optional[int] = None,
        epsilon=1e-6
    ):
 
        if stacked.ndim != 4 or stacked.shape[1] < 3:
            raise ValueError("stacked must have shape [B, 3, H, W] for NDVI, NDWI and NDBI")
        ndvi, ndwi, ndbi = stacked[:, 0, :, :], stacked[:, 1, :, :], stacked[:, 2, :, :]

        ndvi = ndvi.unsqueeze(1) 
        ndwi = ndwi.unsqueeze(1) 
        ndbi = ndbi.unsqueeze(1) 

        first_adapter = next(iter(self.input_adapters.values()))
        patch_size = getattr(first_adapter, 'patch_size_full', (8, 8))
        ndvi_values, ndvi_stds = calculate_patches_4d(ndvi, patch_size)  # [B, N]
        ndwi_values, ndwi_stds = calculate_patches_4d(ndwi, patch_size)  # [B, N]
        ndbi_values, ndbi_stds = calculate_patches_4d(ndbi, patch_size)  # [B, N]

        # 对 NDVI、NDWI 和 NDBI 的 patch 级 SSM 取平均。
        mu_abs = torch.stack([ndvi_values, ndwi_values, ndbi_values], dim=-1)
        sigma = torch.stack([ndvi_stds, ndwi_stds, ndbi_stds], dim=-1)
        semantic_saliency = mu_abs / torch.sqrt(sigma.square() + epsilon)
        ssm = semantic_saliency.mean(dim=-1)

        # 在每张图像内做百分位秩归一化，而不是 min-max 归一化。
        normalized_ssm = percentile_rank_normalize(ssm)

        B, N = normalized_ssm.shape
        device = normalized_ssm.device
        if not 0 <= num_encoded_tokens_all <= N:
            raise ValueError(f"num_encoded_tokens_all must be in [0, {N}], got {num_encoded_tokens_all}")

        # gamma(e) follows the normalized training progress. current_epoch is
        # one-based in the training entry point, so this reaches exactly 0 at
        # the first epoch and 1 at the final epoch.
        if total_epochs <= 0:
            raise ValueError("total_epochs must be positive")

        if curriculum_epochs is None or curriculum_epochs <= 0:
            curriculum_epochs = total_epochs
        if curriculum_epochs == 1:
            gamma = 0.0
        else:
            gamma = min(
                max(float(current_epoch - 1) / float(curriculum_epochs - 1), 0.0), 1.0,)
        # print("gamma", gamma)
        random_noise = torch.rand_like(normalized_ssm)  # nu ~ U(0, 1)

        # continuous curriculum normalized_ssm -> nu -> -normalized_ssm.
        if gamma <= 0.5:
            dynamic_scores = (
                (1.0 - 2.0 * gamma) * normalized_ssm
                + 2.0 * gamma * random_noise
            )
        else:
            dynamic_scores = (
                (1.0 - 2.0 * gamma) * normalized_ssm
                + 2.0 * (1.0 - gamma) * random_noise
            )
    
        ids_arange_shuffle_S = torch.argsort(dynamic_scores, dim=1, descending=False)

        
        ids_restore_S = torch.argsort(ids_arange_shuffle_S, dim=1)
        ids_keep_S = ids_arange_shuffle_S[:, :num_encoded_tokens_all]


        # 保证返回的掩码数量一致
        mask_all_S = torch.ones(B, N, dtype=torch.long, device=device)
        mask_all_S[:, :num_encoded_tokens_all] = 0
        mask_all_S = torch.gather(mask_all_S, dim=1, index=ids_restore_S)


        # 分离 task_mask 并转换为 Dict
        num_tokens_per_task = [task_tokens.shape[1] for task_tokens in input_tokens.values()]
        task_masks = torch.split(mask_all_S, num_tokens_per_task, dim=1)
        task_masks = {domain: mask for domain, mask in zip(input_tokens.keys(), task_masks)}

        return task_masks, ids_keep_S, ids_restore_S
     


    @staticmethod
    def make_mask(N_H, N_W, xy_idxs, full_tasks=[], indicate_visible=True, flatten=True, device='cuda'):
        """
        Creates masks for each task, given lists of un-masked x,y coordinates.
        """
        xy_idxs = {
            k: torch.LongTensor(v)
            for k, v in xy_idxs.items()
        }

        task_masks = {
            k: torch.ones(N_H, N_W).to(device)
            for k in xy_idxs.keys()
        }

        for k in xy_idxs.keys():
            if len(xy_idxs[k]) > 0:
                task_masks[k][xy_idxs[k][:, 1], xy_idxs[k][:, 0]] = 0

        for task in full_tasks:
            task_masks[task][:] = 0

        if not indicate_visible:
            task_masks = {k: 1 - v for k, v in task_masks.items()}

        if flatten:
            task_masks = {k: v.flatten().unsqueeze(0) for k, v in task_masks.items()}

        return task_masks

    def generate_input_info(self, input_task_tokens, image_size):
        input_info = OrderedDict()
        i = 0
     
        input_info['tasks'] = {}
        for domain, tensor in input_task_tokens.items():
            num_tokens = tensor.shape[1]
            d = {
                'num_tokens': num_tokens,
                'has_2d_posemb': True,  # TODO: Modify when adding non-2D tasks
                'start_idx': i,
                'end_idx': i + num_tokens,
            }
            i += num_tokens
            input_info['tasks'][domain] = d

        input_info['image_size'] = image_size
        input_info['num_task_tokens'] = i
        input_info['num_global_tokens'] = self.num_global_tokens

        return input_info

    def forward(self, 
                ndvi,
                x: Union[Dict[str, torch.Tensor], torch.Tensor], 
                mask_inputs: bool = True,
                task_masks: Dict[str, torch.Tensor] = None,
                num_encoded_tokens: int = 128,
                alphas: Union[float, List[float]] = 1.0,
                sample_tasks_uniformly: bool = False,
                fp32_output_adapters: List[str] = [],
                epoch: int=1,
                epochs: int=600,
                curriculum_epochs: Optional[int] = None):


        ## Processing input modalities
        # If input x is a Tensor, assume it's RGB
        x = {'rgb': x} if isinstance(x, torch.Tensor) else x

        # Need image size for tokens->image reconstruction
        # We assume that at least one of rgb or semseg is given as input before masking
        if 'rgb' in x:
            B, C, H, W = x['rgb'].shape
        elif 'semseg' in x:
            B, H, W = x['semseg'].shape
            H *= self.input_adapters['semseg'].stride_level
            W *= self.input_adapters['semseg'].stride_level
        else:
            B, C, H, W = list(x.values())[0].shape  # TODO: Deal with case where not all have same shape

        

        # Encode selected inputs to tokens
        input_task_tokens = {
            domain: self.input_adapters[domain](tensor)
            for domain, tensor in x.items()
            if domain in self.input_adapters
        }
        # print(input_task_tokens['rgb'].shape) 
        # print(input_task_tokens['depth'].shape)
     
        input_info = self.generate_input_info(input_task_tokens=input_task_tokens, image_size=(H, W))

        # Select random subset of tokens from the chosen input tasks and concatenate them
        if mask_inputs:
            num_encoded_tokens = num_encoded_tokens if num_encoded_tokens is not None else self.num_encoded_tokens
        else:
            num_encoded_tokens = sum([tensor.shape[1] for tensor in input_task_tokens.values()])

        # Generating masks
        if task_masks is None:
            task_masks, ids_keep, ids_restore = self.generate_sigmae_masks(
                input_task_tokens,
                ndvi,
                num_encoded_tokens,
                current_epoch=epoch,
                total_epochs=epochs,
                curriculum_epochs=curriculum_epochs
            )
            # task_masks, ids_keep, ids_restore = self.generate_random_masks_mae(
            #     input_task_tokens,
            #     ndvi,
            #     num_encoded_tokens,
            #     current_epoch=epoch,
            #     total_epochs=epochs
            # )

        else:
            mask_all = torch.cat([task_masks[task] for task in input_task_tokens.keys()], dim=1)
            ids_shuffle = torch.argsort(mask_all, dim=1)
            ids_restore = torch.argsort(ids_shuffle, dim=1)
            ids_keep = ids_shuffle[:, :(mask_all == 0).sum()]

        input_tokens = torch.cat([task_tokens for task_tokens in input_task_tokens.values()], dim=1)
        # print(input_tokens.shape)
        # Apply mask
        input_tokens = torch.gather(input_tokens, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, input_tokens.shape[2]))
        # print('input_tokens', input_tokens.shape)
        # Add global tokens to input tokens
        global_tokens = repeat(self.global_tokens, '() n d -> b n d', b=B)
        input_tokens = torch.cat([input_tokens, global_tokens], dim=1)

        ## Transformer forward pass
        encoder_tokens = self.encoder(input_tokens)

        ## Output decoders
        if self.output_adapters is None:
            return encoder_tokens, task_masks

        # Decode tokens for each task using task-specific output adapters
        preds = {
            domain: self.output_adapters[domain](
                encoder_tokens=encoder_tokens,
                input_info=input_info,
                ids_keep=ids_keep,
                ids_restore=ids_restore,
            )
            for domain in self.output_adapters
            if domain not in fp32_output_adapters
        }
        # Force running selected output adapters in fp32 mode
        with torch.cuda.amp.autocast(enabled=False):
            for domain in fp32_output_adapters:
                if domain not in self.output_adapters:
                    continue
                preds[domain] = self.output_adapters[domain](
                    encoder_tokens=encoder_tokens.float(),
                    input_info=input_info,
                    ids_keep=ids_keep,
                    ids_restore=ids_restore,
                )
        
        return preds, task_masks


@register_model
def pretrain_sigmae_base(
        input_adapters: Dict[str, nn.Module],
        output_adapters: Optional[Dict[str, nn.Module]],
        **kwargs):
    model = SIGMAE(
        input_adapters=input_adapters,
        output_adapters=output_adapters,
        dim_tokens=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        **kwargs
    )
    return model

@register_model
def pretrain_sigmae_large(
        input_adapters: Dict[str, nn.Module],
        output_adapters: Optional[Dict[str, nn.Module]],
        **kwargs):
    model = SIGMAE(
        input_adapters=input_adapters,
        output_adapters=output_adapters,
        dim_tokens=1024,
        depth=24,
        num_heads=16,
        mlp_ratio=4,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        **kwargs
    )
    return model



class MultiViT(SIGMAE):

    def process_input(self, x):

        # If input x is a Tensor, assume it's RGB
        x = {'rgb': x} if isinstance(x, torch.Tensor) else x
        # Need image size for tokens->image reconstruction
        if 'rgb' in x:
            B, _, H, W = x['rgb'].shape
        elif 'semseg' in x:
            B, H, W = x['semseg'].shape
            H *= self.input_adapters['semseg'].stride_level
            W *= self.input_adapters['semseg'].stride_level
        else:
            B, _, H, W = list(x.values())[0].shape  # TODO: Deal with case where not all have same shape

        # print(self.input_adapters.keys())
        # Encode selected inputs to tokens
        input_task_tokens = {
            domain: self.input_adapters[domain](tensor)
            for domain, tensor in x.items()
            if domain in self.input_adapters
        }
        # print(self.input_adapters['rgb'])
        input_info = self.generate_input_info(input_task_tokens=input_task_tokens, image_size=(H, W))
        input_tokens = torch.cat([task_tokens for task_tokens in input_task_tokens.values()], dim=1)
        # print('input_tokens', input_tokens.shape)
        # Add global tokens to input tokens
        global_tokens = repeat(self.global_tokens, '() n d -> b n d', b=B)
        input_tokens = torch.cat([input_tokens, global_tokens], dim=1)

        # print('input_tokens2', input_tokens.shape)
        return input_tokens, input_info

    def forward(self, x: Union[Dict[str, torch.Tensor], torch.Tensor], return_all_layers=False, **kwargs):
        """
        Forward pass through input adapters, transformer encoder and output adapters.

        :param x: Input tensor or dictionary of tensors
        :param return_all_layers: Set to True to return all transformer layers
        """

        input_tokens, input_info = self.process_input(x)

        # Pass tokens through Transformer
        if not return_all_layers:
            encoder_tokens = self.encoder(input_tokens)

        else:
            # Optionally access every intermediate layer
            encoder_tokens = []
            tokens = input_tokens
            for block in self.encoder:
                tokens = block(tokens)
                encoder_tokens.append(tokens)
        # print(len(self.encoder))
        # print('encoder_tokens', encoder_tokens.shape)
        if self.output_adapters is None:
            return encoder_tokens

        # Decode tokens for each task using task-specific output adapters
        preds = {
            domain: self.output_adapters[domain](
                encoder_tokens=encoder_tokens,
                input_info=input_info,
            )
            for domain in self.output_adapters
        }

        return preds


class MultiViT_DC(SIGMAE):

    def process_input(self, x):

        # If input x is a Tensor, assume it's RGB
        x = {'rgb': x} if isinstance(x, torch.Tensor) else x
        # Need image size for tokens->image reconstruction
        if 'rgb' in x:
            # print(x['rgb'].shape)
            img1, img2 = x['rgb'][:, 0:12, :, :], x['rgb'][:, 12:, :, :]
            # print(img1.shape, img2.shape)
            B, _, H, W = img1.shape
        elif 'semseg' in x:
            B, H, W = x['semseg'].shape
            H *= self.input_adapters['semseg'].stride_level
            W *= self.input_adapters['semseg'].stride_level
        else:
            B, _, H, W = list(x.values())[0].shape  # TODO: Deal with case where not all have same shape

        # print(self.input_adapters.keys())
        # Encode selected inputs to tokens
        # input_task_tokens = {
        #     domain: self.input_adapters[domain](tensor)
        #     for domain, tensor in x.items()
        #     if domain in self.input_adapters
        # }
        input_task_tokens1 = {
            "rgb": self.input_adapters['rgb'](img1)
            
        }
        input_task_tokens2 = {
            "rgb": self.input_adapters['rgb'](img2)
            
        }

        # print(self.input_adapters['rgb'])
        input_info2 = self.generate_input_info(input_task_tokens=input_task_tokens2, image_size=(H, W))
        input_tokens1 = torch.cat([task_tokens for task_tokens in input_task_tokens1.values()], dim=1)


        input_tokens2 = torch.cat([task_tokens for task_tokens in input_task_tokens2.values()], dim=1)
        # print('input_tokens', input_tokens.shape)
        # Add global tokens to input tokens
        global_tokens = repeat(self.global_tokens, '() n d -> b n d', b=B)
        input_tokens1 = torch.cat([input_tokens1, global_tokens], dim=1)
        input_tokens2 = torch.cat([input_tokens2, global_tokens], dim=1)

        # print('input_tokens2', input_tokens.shape)
        return input_tokens1, input_tokens2, input_info2

    def forward(self, x: Union[Dict[str, torch.Tensor], torch.Tensor], return_all_layers=True, **kwargs):
        """
        Forward pass through input adapters, transformer encoder and output adapters.

        :param x: Input tensor or dictionary of tensors
        :param return_all_layers: Set to True to return all transformer layers
        """

        input_tokens1, input_tokens2, input_info1 = self.process_input(x)

        # Pass tokens through Transformer
        # if not return_all_layers:
        #     encoder_tokens1 = self.encoder(input_tokens1)
        #     encoder_tokens2 = self.encoder(input_tokens2)

        # else:
            # Optionally access every intermediate layer
        encoder_tokens1 = []
        encoder_tokens2 = []
        tokens1 = input_tokens1
        tokens2 = input_tokens2
        for block in self.encoder:
            tokens1 = block(tokens1)
            tokens2 = block(tokens2)
            # print('tokens1', tokens1.shape)
            encoder_tokens1.append(tokens1)
            encoder_tokens2.append(tokens2)


        # print('encoder_tokens1', len(encoder_tokens1))
        # print('encoder_tokens', encoder_tokens.shape)
        if self.output_adapters is None:
            return encoder_tokens1

        # Decode tokens for each task using task-specific output adapters
        preds = {
            domain: self.output_adapters[domain](
                encoder_tokens=encoder_tokens1,
                encoder_tokens2=encoder_tokens2,
                input_info=input_info1,
            )
            for domain in self.output_adapters
        }

        return preds
    

@register_model
def multivit_base(
        input_adapters: Dict[str, nn.Module],
        output_adapters: Optional[Dict[str, nn.Module]],
        **kwargs):
    model = MultiViT(
        input_adapters=input_adapters,
        output_adapters=output_adapters,
        dim_tokens=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        **kwargs
    )
    return model


@register_model
def multivit_base_dc(
        input_adapters: Dict[str, nn.Module],
        output_adapters: Optional[Dict[str, nn.Module]],
        **kwargs):
    model = MultiViT_DC(
        input_adapters=input_adapters,
        output_adapters=output_adapters,
        dim_tokens=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        **kwargs
    )
    return model


@register_model
def multivit_large(
        input_adapters: Dict[str, nn.Module],
        output_adapters: Optional[Dict[str, nn.Module]],
        **kwargs):
    model = MultiViT(
        input_adapters=input_adapters,
        output_adapters=output_adapters,
        dim_tokens=1024,
        depth=24,
        num_heads=16,
        mlp_ratio=4,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        **kwargs
    )
    return model
