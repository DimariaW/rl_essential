
import numpy as np
import torch
import torch.nn as nn
import torch.distributions as torchd

import rl_essential.base as rl_base
from grocery.models import HLGauss, Pyramid, GroupNormSiLUDeconv, weight_init, identity

from typing import Literal


class ValueHead(nn.Module):
    def __init__(self, n_channels: int, m_channels: int, num_groups: int, out_channels: int, length: int,
                 checkpoints: Literal[0, 1, 2, 3, 4, 5, 6] = 0):
        super().__init__()

        self.pyramid = Pyramid(1, 0, n_channels, m_channels, num_groups, 
                               output_padding = 1 if length % 2 == 0 else 0, checkpoints = checkpoints)
        self.after_gsc = GroupNormSiLUDeconv(num_groups, n_channels, out_channels, 3, 1, 1, output_padding=0)
        
        self.out_layernorm = nn.LayerNorm(out_channels*length)
        self.out_silu = nn.SiLU()
        self.out_linear = nn.Linear(out_channels*length, 256, bias=False)
    
    def forward(self, feature: torch.Tensor):
        bs_size = feature.shape[:-2]
        out_feature = self.after_gsc(self.pyramid(feature)).view(*bs_size, -1)
        out_logits = self.out_linear(self.out_silu(self.out_layernorm(out_feature)))
        return HLGauss(out_logits, low=-1, high=1, bins=256, trans=identity)

    
class PolicyHead(nn.Module):
    def __init__(self, n_channels: int, m_channels: int, num_groups: int, out_channels: int, length: int, num_actions: int, 
                 checkpoints: Literal[0, 1, 2, 3, 4, 5, 6] = 0):
        super().__init__()
        self.pyramid = Pyramid(1, 0, n_channels, m_channels, num_groups, 
                               output_padding = 1 if length % 2 == 0 else 0, checkpoints = checkpoints)
        self.after_gsc = GroupNormSiLUDeconv(num_groups, n_channels, out_channels, 3, 1, 1, output_padding=0)

        self.out_layernorm = nn.LayerNorm(out_channels*length)
        self.out_silu = nn.SiLU()
        self.out_linear = nn.Linear(out_channels*length, num_actions, bias=False)
    
    def forward(self, feature: torch.Tensor):
        bs_size = feature.shape[:-2]
        out_feature = self.after_gsc(self.pyramid(feature)).view(*bs_size, -1)
        out_logits = self.out_linear(self.out_silu(self.out_layernorm(out_feature)))
        return out_logits


class Unet4Maj(rl_base.Model):
    def __init__(self, 
                 in_length: int, in_channels: int,  # input shape 
                 n:int, m: int, n_channels: int, m_channels: int, num_groups: int,  # network hyperparameters
                 out_channels: int, num_actions: int, 
                 checkpoints: Literal[0, 1, 2, 3, 4, 5, 6] = 0):  # output shape
        super().__init__("unet4maj")
        self.pre_conv = nn.Conv1d(in_channels, n_channels, kernel_size=3, stride=1, padding=1)
        self.backbone = Pyramid(n, m, n_channels, m_channels, num_groups, output_padding = 1 if in_length % 2 == 0 else 0, checkpoints=checkpoints)
        self.policy_head = PolicyHead(n_channels, m_channels, num_groups, out_channels, in_length, num_actions, checkpoints=checkpoints)
        self.value_head = ValueHead(n_channels, m_channels, num_groups, out_channels, in_length, checkpoints=checkpoints)
        self.apply(weight_init())
       
    def _get_masked_logits(self, logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        _mean_logits = torch.sum(logits*mask, dim=-1, keepdim=True) / torch.sum(mask, dim=-1, keepdim=True)
        logits[~mask] = -torch.inf
        return logits - _mean_logits
    
    def get_policy(self, feature: dict[str, torch.Tensor])-> torchd.Categorical:
        backbone = self.backbone(self.pre_conv(feature['feature']))
        logits = self.policy_head(backbone)
        return torchd.Categorical(logits=self._get_masked_logits(logits, feature['action_mask']))
    
    def get_policy_value(self, feature: dict[str, torch.Tensor]) -> tuple[torchd.Categorical, HLGauss]:
        backbone = self.backbone(self.pre_conv(feature['feature']))
        logits = self.policy_head(backbone)
        policy = torchd.Categorical(logits=self._get_masked_logits(logits, feature['action_mask']))
        value = self.value_head(backbone)
        return policy, value
    
    def forward(self,  feature: dict[str, torch.Tensor]) -> tuple[torch.Tensor, HLGauss]:
        backbone = self.backbone(self.pre_conv(feature['feature']))
        logits = self.policy_head(backbone)
        logits = self._get_masked_logits(logits, feature['action_mask'])
        value = self.value_head(backbone)
        return logits, value