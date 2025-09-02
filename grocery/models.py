
import numpy as np
import torch
import torch.special as special
import torch.nn as nn
import torch.distributions as torchd
import torch.utils.checkpoint as torchckpt

from typing import Literal, Callable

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
        trans: Callable = symexp
    ):
        super().__init__(validate_args=False)
        self.device = logits.device

        self.logits = logits - torch.logsumexp(logits, -1, keepdim=True)
        self.probs = torch.exp(self.logits)
        
        self.buckets = trans(torch.linspace(low, high, steps=bins+1, device=self.device))
        self.value_clip_low, self.value_clip_high = self.buckets[0] + 1e-5, self.buckets[-1] - 1e-5
        self.bucket_centers = (self.buckets[:-1] + self.buckets[1:])/2
        
        self.sqrt2 = 1.41421356237309504880168 
        
        self.bins = bins+1
        
    @property
    def mean(self) -> torch.Tensor:
        return torch.sum(self.probs * self.bucket_centers, dim=-1)
    
    @property
    def mode(self) -> torch.Tensor:
        return torch.sum(self.probs * self.bucket_centers, dim=-1)
    
    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        value = torch.clip(value, self.value_clip_low, self.value_clip_high)
        below = torch.sum(self.buckets <= value.unsqueeze(-1), dim=-1) - 1
        below = torch.clip(below, 0, self.bins-2)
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

# weight init
def weight_init(given_scale=1.0):
    
    def f(m):
        if isinstance(m, nn.Linear):
            in_num = m.in_features
            out_num = m.out_features
            denoms = (in_num + out_num) / 2.0
            scale = given_scale / denoms
            std = np.sqrt(scale) / 0.87962566103423978
            nn.init.trunc_normal_(
                m.weight.data, mean=0.0, std=std, a=-2.0 * std, b=2.0 * std
            )
            if hasattr(m.bias, "data"):
                m.bias.data.fill_(0.0)
        elif isinstance(m, nn.Embedding):
            denoms = m.embedding_dim
            scale = given_scale / denoms
            std = np.sqrt(scale) / 0.87962566103423978
            nn.init.trunc_normal_(
                m.weight.data, mean=0.0, std=std, a=-2.0 * std, b=2.0 * std
            )
        elif isinstance(m, nn.Conv1d) or isinstance(m, nn.ConvTranspose1d):
            space = m.kernel_size[0]
            in_num = space * m.in_channels / m.groups
            out_num = space * m.out_channels / m.groups
            denoms = (in_num + out_num) / 2.0
            scale = given_scale / denoms
            std = np.sqrt(scale) / 0.87962566103423978
            nn.init.trunc_normal_(
                m.weight.data, mean=0.0, std=std, a=-2.0 * std, b=2.0 * std
            )
            if hasattr(m.bias, "data"):
                m.bias.data.fill_(0.0)
        elif isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
            space = m.kernel_size[0] * m.kernel_size[1]
            in_num = space * m.in_channels / m.groups
            out_num = space * m.out_channels / m.groups
            denoms = (in_num + out_num) / 2.0
            scale = given_scale / denoms
            std = np.sqrt(scale) / 0.87962566103423978
            nn.init.trunc_normal_(
                m.weight.data, mean=0.0, std=std, a=-2.0 * std, b=2.0 * std
            )
            if hasattr(m.bias, "data"):
                m.bias.data.fill_(0.0)
        elif isinstance(m, nn.GroupNorm):
            if hasattr(m.weight, "data"):
                m.weight.data.fill_(1.0)
            if hasattr(m.bias, "data"):
                m.bias.data.fill_(0.0)
        elif isinstance(m, nn.LayerNorm):
            if hasattr(m.weight, "data"):
                m.weight.data.fill_(1.0)
            if hasattr(m.bias, "data"):
                m.bias.data.fill_(0.0)
        elif isinstance(m, nn.RMSNorm):
            if hasattr(m.weight, "data"):
                m.weight.data.fill_(1.0)
    return f


class GroupNormSiLUConv(nn.Module):
    def __init__(self, num_groups: int, num_channels: int, out_channels: int, kernel_size: int, stride: int, padding: int, 
                 groups: int = 1):
        super().__init__()
        self.group_norm = nn.GroupNorm(num_groups, num_channels)
        self.silu = nn.SiLU()
        self.conv = nn.Conv1d(num_channels, out_channels, kernel_size, stride, padding, groups=groups)
    
    def forward(self, feature):
        return self.conv(self.silu(self.group_norm(feature)))


class GroupNormSiLUConv2d(nn.Module):
    def __init__(self, num_groups: int, num_channels: int, out_channels: int, 
                 kernel_size: int | tuple[int, int], stride: int | tuple[int, int], padding: int | tuple[int, int], 
                 groups: int = 1):
        super().__init__()
        self.group_norm = nn.GroupNorm(num_groups, num_channels)
        self.silu = nn.SiLU()
        self.conv = nn.Conv2d(num_channels, out_channels, kernel_size, stride, padding, groups=groups)
    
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


class GroupNormSiLUDeconv2d(nn.Module):
    def __init__(self, num_groups: int, num_channels: int, out_channels: int, 
                 kernel_size: int | tuple[int, int], stride: int | tuple[int, int], padding: int | tuple[int, int], output_padding: int | tuple[int, int], 
                 groups: int = 1):
        super().__init__()
        self.group_norm = nn.GroupNorm(num_groups, num_channels)
        self.silu = nn.SiLU()
        self.deconv = nn.ConvTranspose2d(num_channels, out_channels, kernel_size, stride, padding, output_padding, groups=groups)
    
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


class Conv2dResBlock(nn.Module):
    def __init__(self, num_groups: int, num_channels: int, out_channels: int, 
                 kernel_size: int | tuple[int, int], stride: int | tuple[int, int], padding: int | tuple[int, int],
                 groups: int = 1):
        """ modern architecture for ConvResBlock
        feature -> GSC -> GSC -> output1
        feature -> down_sampling -> output2
        output = output1 + output2
        """
        super().__init__()
        self.gsc1=GroupNormSiLUConv2d(num_groups, num_channels, out_channels, kernel_size, stride, padding, groups=groups)
        self.gsc2=GroupNormSiLUConv2d(num_groups, out_channels, out_channels, kernel_size, 1, padding, groups=groups)
        if stride > 1 or num_channels != out_channels:
            self.down_sampling = nn.Conv2d(num_channels, out_channels, kernel_size=1, stride=stride, padding=0, groups=groups)
    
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


class Deconv2dResBlock(nn.Module):
    def __init__(self, num_groups: int, num_channels: int, out_channels: int, 
                 kernel_size: int | tuple[int, int], stride: int | tuple[int, int], padding: int | tuple[int, int], output_padding: int | tuple[int, int],
                 groups: int = 1):
        """ modern architecture for ConvResBlock
        feature -> GSC -> GSC -> output1
        feature -> down_sampling -> output2
        output = output1 + output2
        """
        super().__init__()
        self.gsc1=GroupNormSiLUDeconv2d(num_groups, num_channels, out_channels, kernel_size, stride, padding, output_padding, groups=groups)
        self.gsc2=GroupNormSiLUDeconv2d(num_groups, out_channels, out_channels, kernel_size, 1, padding, 0, groups=groups)
        if stride > 1 or num_channels != out_channels:
            self.up_sampling = nn.ConvTranspose2d(num_channels, out_channels, 
                                                  kernel_size=1, stride=stride, padding=0, output_padding=output_padding, groups=groups)
        self.deconv_skipin = nn.ConvTranspose2d(out_channels, out_channels, kernel_size=1, stride=1, padding=0, output_padding=0, groups=groups)
    
    def forward(self, feature, skip_in):
        residual = feature
        output = self.gsc2(self.gsc1(feature) + self.deconv_skipin(skip_in))
        if hasattr(self, "up_sampling"):
            residual = self.up_sampling(residual)
        return output + residual


class Pyramid(nn.Module):
    def __init__(self, n: int, m: int, n_channels: int, m_channels: int, num_groups: int, output_padding: int, groups: int = 1, checkpoints: Literal[0, 1, 2, 3, 4, 5, 6] = 0):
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


class Pyramid2d(nn.Module):
    def __init__(self, n: int, m: int, n_channels: int, m_channels: int, num_groups: int, output_padding: int | tuple[int, int], groups: int = 1, checkpoints: Literal[0, 1, 2, 3, 4, 5, 6] = 0):
        """
        checkpoints level can be [0, 1, 2, 3, 4, 5, 6], where 0 means no checkpoints, 6 means full checkpoints.
        In level 6, The cuda memory usage is decreased by 60% while computation time is increased by 30%. 
        """
        super().__init__()
        self.conv_n = nn.ModuleList([Conv2dResBlock(num_groups, n_channels, n_channels, 3, stride=1, padding=1, groups=groups) for _ in range(n)])
        self.conv_down = Conv2dResBlock(num_groups, n_channels, m_channels, 3, stride=2, padding=1, groups=groups)
        self.conv_m = nn.ModuleList([Conv2dResBlock(num_groups, m_channels, m_channels, 3, stride=1, padding=1, groups=groups) for _ in range(m)])

        self.deconv_m = nn.ModuleList([Deconv2dResBlock(num_groups, m_channels, m_channels, 3, 1, 1, output_padding=0, groups=groups) for _ in range(m)])
        self.deconv_up = Deconv2dResBlock(num_groups, m_channels, n_channels, 3, 2, 1, output_padding=output_padding, groups=groups)
        self.deconv_n = nn.ModuleList([Deconv2dResBlock(num_groups, n_channels, n_channels, 3, 1, 1, output_padding=0, groups=groups) for _ in range(n)])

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


class PyramidVec(nn.Module):
    def __init__(self, n: int, m: int, n_length: int, m_length: int, num_groups: int, groups: int = 1, checkpoints: Literal[0, 1, 2, 3, 4, 5, 6] = 0):
        """
        checkpoints level can be [0, 1, 2, 3, 4, 5, 6], where 0 means no checkpoints, 6 means full checkpoints.
        In level 6, The cuda memory usage is decreased by 60% while computation time is increased by 30%. 
        """
        super().__init__()
        n_channels, m_channels = n_length, m_length
        self.conv_n = nn.ModuleList([ConvResBlock(num_groups, n_channels, n_channels, 1, 1, 0, groups=groups) for _ in range(n)])
        self.conv_down = ConvResBlock(num_groups, n_channels, m_channels, 1, 1, 0, groups=groups)
        self.conv_m = nn.ModuleList([ConvResBlock(num_groups, m_channels, m_channels, 1, 1, 0, groups=groups) for _ in range(m)])

        self.deconv_m = nn.ModuleList([DeconvResBlock(num_groups, m_channels, m_channels, 1, 1, 0, output_padding=0, groups=groups) for _ in range(m)])
        self.deconv_up = DeconvResBlock(num_groups, m_channels, n_channels, 1, 1, 0, output_padding=0, groups=groups)
        self.deconv_n = nn.ModuleList([DeconvResBlock(num_groups, n_channels, n_channels, 1, 1, 0, output_padding=0, groups=groups) for _ in range(n)])

        self.checkpoints = checkpoints
    
    def forward(self, input: torch.Tensor):  # shape(B, C)
        input_dim = input.dim()
        if input_dim == 2:
            input = input.unsqueeze(-1)  # shape(B, C, 1)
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
        return input.squeeze(-1) if input_dim == 2 else input


class SelfAttention(nn.Module):
    def __init__(self, num_heads: int, embed_dim: int, atten_dropout: float = 0., residual_dropout: float = 0.):
        super().__init__()
        self.pre_norm = nn.RMSNorm(embed_dim, eps=1e-5)
        self.c_attn = nn.Linear(embed_dim, 3*embed_dim, bias=False)
        self.c_proj = nn.Linear(embed_dim, embed_dim, bias=True)

        self.num_heads = num_heads
        self.embed_dim = embed_dim
        self.atten_dropout = atten_dropout
        self.residual_dropout = residual_dropout

        # weight init
        self.pre_norm.apply(weight_init())
        self.c_attn.apply(weight_init(given_scale=4*num_heads/(num_heads+1)))
        self.c_proj.apply(weight_init())
    
    def forward(self, feature: torch.Tensor, key_cache: torch.Tensor | None = None, value_cache: torch.Tensor | None = None) -> torch.Tensor:
        # get shape
        batch_size, seq_len, embed_dim = feature.shape
        head_dim = embed_dim//self.num_heads
        # get q, k, v
        normed_feature: torch.Tensor = self.pre_norm(feature)
        query_projected: torch.Tensor = self.c_attn(normed_feature)
        query, key, value = query_projected.chunk(3, -1)
        
        query = query.view(batch_size, seq_len, self.num_heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, seq_len, self.num_heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, seq_len, self.num_heads, head_dim).transpose(1, 2)
        if key_cache is not None:
            key_cache = key_cache.view(batch_size, -1, self.num_heads, head_dim).transpose(1, 2)
            value_cache = value_cache.view(batch_size, -1, self.num_heads, head_dim).transpose(1, 2)
            key = torch.cat([key, key_cache], dim=2)
            value = torch.cat([value, value_cache], dim=2)
        ret = nn.functional.scaled_dot_product_attention(query, key, value, 
                                                         attn_mask=None, 
                                                         dropout_p=self.atten_dropout if self.training else 0., 
                                                         is_causal=False)
        ret = ret.transpose(1, 2).view(batch_size, seq_len, self.num_heads*head_dim)

        return feature + torch.dropout(self.c_proj(ret), p=self.residual_dropout if self.training else 0., train=True)


class FeedForward(nn.Module):
    def __init__(self, embed_dim: int, inner_dim: int | None = None, out_dim: int | None = None, residual: bool = True, residual_dropout: float = 0.):
        super().__init__()
        if inner_dim is None:
            inner_dim = embed_dim*2
        if out_dim is None:
            out_dim = embed_dim
        self.residual = residual
        if self.residual:
            assert embed_dim == out_dim
        self.residual_dropout = residual_dropout
        # module
        self.pre_norm = nn.RMSNorm(embed_dim, eps=1e-5)
        self.up_and_gate = nn.Linear(embed_dim, inner_dim*2, bias=True)
        self.silu = nn.SiLU()
        self.down = nn.Linear(inner_dim, out_dim, bias=True)

        self.pre_norm.apply(weight_init())
        self.up_and_gate.apply(weight_init(given_scale=(embed_dim+2*inner_dim)/(embed_dim+inner_dim)))
        self.down.apply(weight_init())

    def forward(self, feature):
        normed_feature: torch.Tensor = self.pre_norm(feature)
        up_gated = self.up_and_gate(normed_feature)
        up, gate = torch.chunk(up_gated, chunks=2, dim=-1)
        gate = self.silu(gate)
        ret = self.down(up * gate)
        return feature + torch.dropout(ret, p=self.residual_dropout if self.training else 0., train=True) if self.residual else ret
    

class TransformerBlock(nn.Module):
    def __init__(self, num_heads: int, embed_dim: int, dropout_p: float = 0., checkpoints: Literal[0, 1, 2] = 0):
        super().__init__()
        self.attention = SelfAttention(num_heads, embed_dim, atten_dropout=dropout_p, residual_dropout=dropout_p)
        self.feed_forward = FeedForward(embed_dim, residual_dropout=dropout_p)

        self.checkpoints = checkpoints
    
    def forward(self, feature, key_cache: torch.Tensor | None = None, value_cache: torch.Tensor | None = None):
        feature = self.attention(feature, key_cache, value_cache) if self.checkpoints < 2 else torchckpt.checkpoint(self.attention, feature, key_cache, value_cache, use_reentrant=False)
        return self.feed_forward(feature) if self.checkpoints < 1 else torchckpt.checkpoint(self.feed_forward, feature, use_reentrant=False)