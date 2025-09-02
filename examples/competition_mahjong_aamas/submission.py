
from collections import OrderedDict
import numpy as np
import torch
import torch.special as special
import torch.nn as nn
import torch.distributions as torchd
import torch.utils.checkpoint as torchckpt


# preprocess function
def identity(x):
    return x

def symlog(x):
    return torch.sign(x) * torch.log(torch.abs(x) + 1.0)

def symexp(x):
    return torch.sign(x) * (torch.exp(torch.abs(x)) - 1.0)


# histogram loss with Guassian smoothing
class HLGauss(torchd.Distribution):
    def __init__(
        self,
        logits: torch.Tensor,
        low = -5.0,
        high = 5.0,
        bins = 1024,
        trans = symexp
    ):
        super().__init__(validate_args=False)
        self.device = logits.device

        self.logits = logits - torch.logsumexp(logits, -1, keepdim=True)
        self.probs = torch.exp(self.logits)
        
        self.buckets = trans(torch.linspace(low, high, steps=bins+1, device=self.device))
        self.value_clip_low, self.value_clip_high = self.buckets[0] + 1e-5, self.buckets[-1] - 1e-5
        self.bucket_centers = (self.buckets[:-1] + self.buckets[1:])/2
        
        self.sqrt2 = 1.41421356237309504880168 
        
    @property
    def mean(self) -> torch.Tensor:
        return torch.sum(self.probs * self.bucket_centers, dim=-1)
    
    @property
    def mode(self) -> torch.Tensor:
        return torch.sum(self.probs * self.bucket_centers, dim=-1)
    
    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        value = torch.clip(value, self.value_clip_low, self.value_clip_high)
        below = torch.sum(self.buckets <= value.unsqueeze(-1), dim=-1) - 1
        width = self.buckets[below+1] - self.buckets[below]
        sigma = 0.75 * width 

        cdf_evals = special.erf( (self.buckets - value.unsqueeze(-1)) / (self.sqrt2 * sigma.unsqueeze(-1)) ) 
        z = cdf_evals[..., -1] - cdf_evals[..., 0] 
        bin_probs = cdf_evals[..., 1:] - cdf_evals[..., :-1] 
        target_probs = bin_probs / z.unsqueeze(-1)
        return (target_probs * self.logits).sum(-1)       

    def sample(self) -> torch.Tensor:
        index = torchd.Categorical(probs=self.probs).sample()
        return self.bucket_centers[index]


class GroupNormSiLUConv(nn.Module):
    def __init__(self, num_groups: int, num_channels: int, out_channels: int, kernel_size: int, stride: int, padding: int, 
                 groups: int = 1):
        super().__init__()
        self.group_norm = nn.GroupNorm(num_groups, num_channels)
        self.silu = nn.SiLU()
        self.conv = nn.Conv1d(num_channels, out_channels, kernel_size, stride, padding, groups=groups)
    
    def forward(self, feature):
        return self.conv(self.silu(self.group_norm(feature)))


class GroupNormSiLUDeconv(nn.Module):
    def __init__(self, num_groups: int, num_channels: int, out_channels: int, kernel_size: int, stride: int, padding: int, output_padding: int, 
                 groups: int = 1):
        super().__init__()
        self.group_norm = nn.GroupNorm(num_groups, num_channels)
        self.silu = nn.SiLU()
        self.deconv = nn.ConvTranspose1d(num_channels, out_channels, kernel_size, stride, padding, output_padding, groups=groups)
    
    def forward(self, feature):
        return self.deconv(self.silu(self.group_norm(feature)))


class ConvResBlock(nn.Module):
    def __init__(self, num_groups: int, num_channels: int, out_channels: int, kernel_size: int, stride: int, padding: int,
                 groups: int = 1):
        """ modern architecture for ConvResBlock
        feature -> GSC -> GSC -> output1
        feature -> down_sampling -> output2
        output = output1 + output2
        """
        super().__init__()
        self.gsc1=GroupNormSiLUConv(num_groups, num_channels, out_channels, kernel_size, stride, padding, groups=groups)
        self.gsc2=GroupNormSiLUConv(num_groups, out_channels, out_channels, kernel_size, 1, padding, groups=groups)
        if stride > 1 or num_channels != out_channels:
            self.down_sampling = nn.Conv1d(num_channels, out_channels, kernel_size=1, stride=stride, padding=0, groups=groups)
    
    def forward(self, feature):
        residual = feature
        output = self.gsc2(self.gsc1(feature))
        if hasattr(self, "down_sampling"):
            residual = self.down_sampling(residual)
        return output + residual


class DeconvResBlock(nn.Module):
    def __init__(self, num_groups: int, num_channels: int, out_channels: int, kernel_size: int, stride: int, padding: int, output_padding: int,
                 groups: int = 1):
        """ modern architecture for ConvResBlock
        feature -> GSC -> GSC -> output1
        feature -> down_sampling -> output2
        output = output1 + output2
        """
        super().__init__()
        self.gsc1=GroupNormSiLUDeconv(num_groups, num_channels, out_channels, kernel_size, stride, padding, output_padding, groups=groups)
        self.gsc2=GroupNormSiLUDeconv(num_groups, out_channels, out_channels, kernel_size, 1, padding, 0, groups=groups)
        if stride > 1 or num_channels != out_channels:
            self.up_sampling = nn.ConvTranspose1d(num_channels, out_channels, 
                                                  kernel_size=1, stride=stride, padding=0, output_padding=output_padding, groups=groups)
        self.deconv_skipin = nn.ConvTranspose1d(out_channels, out_channels, kernel_size=1, stride=1, padding=0, output_padding=0, groups=groups)

    def forward(self, feature, skip_in):
        residual = feature
        output = self.gsc2(self.gsc1(feature) + self.deconv_skipin(skip_in))
        if hasattr(self, "up_sampling"):
            residual = self.up_sampling(residual)
        return output + residual


class Pyramid(nn.Module):
    def __init__(self, n: int, m: int, n_channels: int, m_channels: int, num_groups: int, output_padding: int, groups: int = 1, checkpoints = 0):
        """
        checkpoints level can be [0, 1, 2, 3, 4, 5, 6], where 0 means no checkpoints, 6 means full checkpoints.
        In level 6, The cuda memory usage is decreased by 60% while computation time is increased by 30%. 
        """
        super().__init__()
        self.conv_n = nn.ModuleList([ConvResBlock(num_groups, n_channels, n_channels, 3, stride=1, padding=1, groups=groups) for _ in range(n)])
        self.conv_down = ConvResBlock(num_groups, n_channels, m_channels, 3, stride=2, padding=1, groups=groups)
        self.conv_m = nn.ModuleList([ConvResBlock(num_groups, m_channels, m_channels, 3, stride=1, padding=1, groups=groups) for _ in range(m)])

        self.deconv_m = nn.ModuleList([DeconvResBlock(num_groups, m_channels, m_channels, 3, 1, 1, output_padding=0, groups=groups) for _ in range(m)])
        self.deconv_up = DeconvResBlock(num_groups, m_channels, n_channels, 3, 2, 1, output_padding=output_padding, groups=groups)
        self.deconv_n = nn.ModuleList([DeconvResBlock(num_groups, n_channels, n_channels, 3, 1, 1, output_padding=0, groups=groups) for _ in range(n)])

        self.checkpoints = checkpoints
    
    def forward(self, input: torch.Tensor):  # shape(B, C, L)
        # conv n
        skip_out_n = []
        for conv_n in self.conv_n:
            skip_out_n.append(input)
            input = conv_n(input) if self.checkpoints < 1 else torchckpt.checkpoint(conv_n, input, use_reentrant=False)
        # conv down
        skip_out_down = input
        input = self.conv_down(input) if self.checkpoints < 2 else torchckpt.checkpoint(self.conv_down, input, use_reentrant=False)
        # conv m
        skip_out_m = []
        for conv_m in self.conv_m:
            skip_out_m.append(input)
            input = conv_m(input) if self.checkpoints < 3 else torchckpt.checkpoint(conv_m, input, use_reentrant=False)
        # deconv m
        for i, deconv_m in enumerate(self.deconv_m):
            skip_in = skip_out_m[-i-1]
            input = deconv_m(input, skip_in) if self.checkpoints < 4 else torchckpt.checkpoint(deconv_m, input, skip_in, use_reentrant=False)
        # deconv up
        skip_in = skip_out_down
        input = self.deconv_up(input, skip_in) if self.checkpoints < 5 else torchckpt.checkpoint(self.deconv_up, input, skip_in, use_reentrant=False)
        # deconv n
        for i, deconv_n in enumerate(self.deconv_n):
            skip_in = skip_out_n[-i-1]
            input = deconv_n(input, skip_in) if self.checkpoints < 6 else torchckpt.checkpoint(deconv_n, input, skip_in, use_reentrant=False)
        return input


class ValueHead(nn.Module):
    def __init__(self, n_channels: int, m_channels: int, num_groups: int, out_channels: int, length: int,
                 checkpoints = 0):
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
                 checkpoints = 0):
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


class Unet4Maj(nn.Module):
    def __init__(self, 
                 in_length: int, in_channels: int,  # input shape 
                 n:int, m: int, n_channels: int, m_channels: int, num_groups: int,  # network hyperparameters
                 out_channels: int, num_actions: int, 
                 checkpoints = 0):  # output shape
        super().__init__()
        self.pre_conv = nn.Conv1d(in_channels, n_channels, kernel_size=3, stride=1, padding=1)
        self.backbone = Pyramid(n, m, n_channels, m_channels, num_groups, output_padding = 1 if in_length % 2 == 0 else 0, checkpoints=checkpoints)
        self.policy_head = PolicyHead(n_channels, m_channels, num_groups, out_channels, in_length, num_actions, checkpoints=checkpoints)
        self.value_head = ValueHead(n_channels, m_channels, num_groups, out_channels, in_length, checkpoints=checkpoints)
       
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


model = Unet4Maj(
    in_length=34, in_channels=29,
    n=2, m=1, n_channels=64, m_channels=96, num_groups=4,
    out_channels=64, num_actions=38
)

import os

current_dir = os.path.dirname(os.path.abspath(__file__))
model.load_state_dict(torch.load(os.path.join(current_dir, "model.pth"), map_location='cpu'))
model.eval()
#torch.save(model.state_dict(), os.path.join(current_dir, "model.pth"))


def my_controller(observation, action_space, is_act_continuous=False):
    if observation['obs'] is None:
        agent_action = []
        for _a_space in action_space:
            each = [0] * _a_space.n
            idx = _a_space.sample()
            each[idx] = 1
            agent_action.append(each)
        return agent_action
    else:
        player = observation['controlled_player_index']
        _obs, _legal_action_idx = observation['obs']['observation'], np.nonzero(observation['obs']['action_mask'])[0]
        _legal_actions = np.array([False]*38)
        _legal_actions_obs = np.zeros((34, 5), dtype=np.int8)
        for _action in _legal_action_idx:
            _legal_actions[_action] = True
            if _action < 34:
                _legal_actions_obs[_action, 0] = 1
            else:
                _legal_actions_obs[:, _action-33] = 1
        
        _relative_idx =[0, 1] + [2 + (i+player)%4 for i in range(4)]

        _obs = np.concatenate([_obs[i] for i in _relative_idx] + [_legal_actions_obs], axis=-1, dtype=np.int8)
        _obs = np.transpose(_obs, (1, 0))

        state_tensor = {
            "feature": torch.from_numpy(_obs).unsqueeze(0).float(),
            "action_mask": torch.from_numpy(_legal_actions).unsqueeze(0)
        }
        with torch.no_grad():
            policy = model.get_policy(state_tensor)
            action_idx = torch.argmax(policy.logits[0])
        
        agent_action = [[0] * 38]
        agent_action[0][action_idx.item()] = 1
        return agent_action
    

#print(my_controller(
#    observation={
#        'obs': {
#            'observation': np.zeros((6, 34, 4), dtype=np.int8),
#            'action_mask': np.ones((38,), dtype=np.int8)
#
#    }, 'controlled_player_index': 0},
#    action_space=[]
#))