import torch
import torch.nn as nn
from timm.models.layers import to_3tuple, trunc_normal_, DropPath
from timm.models.registry import register_model
from timm.models.vision_transformer import _cfg
import torch.nn.functional as F

# === 修改处：导入刚才分离出去的神经元模块 ===
from .spike_neurons import VoxelDynamicLIF, DynamicTauLIFNode

__all__ = ['fmri_spike_A_B']


# ==========================================
# 2. Mask 传播模块
# ==========================================
class AdaptiveEventPropagation(nn.Module):
    """
    Mask 传播: [B, C, D, H, W] -> [B, C_out, D, H, W]
    利用卷积权重决定 Mask 传播路径
    """

    def __init__(self, stride=1, padding=1):
        super().__init__()
        self.stride = stride
        self.padding = padding

    def forward(self, event_mask, conv_weights):
        if event_mask is None:
            return None

        # conv_weights: [Out, In, kD, kH, kW]
        out_ch, in_ch, kd, kh, kw = conv_weights.shape

        # 1. 制作二值化卷积核
        w_abs_flat = conv_weights.abs().view(out_ch, -1)
        max_indices = torch.argmax(w_abs_flat, dim=1, keepdim=True)
        binary_weights_flat = torch.zeros_like(w_abs_flat)
        binary_weights_flat.scatter_(1, max_indices, 1.0)
        binary_weights = binary_weights_flat.view_as(conv_weights)

        # 2. 确保 Mask 维度正确
        if event_mask.ndim == 4:
            event_mask = event_mask.unsqueeze(1)

            # 3. Mask 卷积传播
        # F.conv3d 支持多通道输入输出，这里 mask 的 C 维度会根据 binary_weights 变化
        new_mask = F.conv3d(
            event_mask.float(),
            binary_weights,
            stride=self.stride,
            padding=self.padding
        )

        return new_mask


class MaxPoolEventPropagation(nn.Module):
    """Mask 池化传播"""

    def __init__(self, kernel_size=3, stride=2, padding=1):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, event_mask, x):
        if event_mask is None:
            return None

        if event_mask.ndim == 4:
            event_mask = event_mask.unsqueeze(1)

        # 1. 获取 Pool 索引
        _, indices = F.max_pool3d(
            x,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            return_indices=True
        )

        # 2. Gather Mask
        mask_flat = event_mask.flatten(2)  # [B, C, N_in]
        indices_flat = indices.flatten(2)  # [B, C, N_out]

        # 确保通道数匹配 (如果 x 和 mask 通道不一致，需要 mask 广播)
        if mask_flat.shape[1] == 1 and indices_flat.shape[1] > 1:
            mask_flat = mask_flat.expand(-1, indices_flat.shape[1], -1)

        new_mask_flat = torch.gather(mask_flat, 2, indices_flat)
        new_mask = new_mask_flat.view(indices.shape)

        return new_mask


class EfficientSpikeSelfAttention(nn.Module):
    """高效的自注意力模块 - 使用事件掩码"""

    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0., sr_ratio=1):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} should be divided by num_heads {num_heads}."
        self.dim = dim
        self.num_heads = num_heads
        self.scale = 0.125
        self.q_conv = nn.Conv1d(dim, dim, kernel_size=1, stride=1, bias=False)
        self.q_bn = nn.BatchNorm1d(dim)
        self.q_lif = DynamicTauLIFNode(channels=dim, tau=2.0, detach_reset=True, cupy_fp32_inference=True)  # 单步模式

        self.k_conv = nn.Conv1d(dim, dim, kernel_size=1, stride=1, bias=False)
        self.k_bn = nn.BatchNorm1d(dim)
        self.k_lif = DynamicTauLIFNode(channels=dim,tau=2.0, detach_reset=True, cupy_fp32_inference=True)  # 单步模式

        self.v_conv = nn.Conv1d(dim, dim, kernel_size=1, stride=1, bias=False)
        self.v_bn = nn.BatchNorm1d(dim)
        self.v_lif = DynamicTauLIFNode(channels=dim,tau=2.0, detach_reset=True, cupy_fp32_inference=True)  # 单步模式
        self.attn_lif = DynamicTauLIFNode(channels=dim,tau=2.0, detach_reset=True, cupy_fp32_inference=True)  # 单步模式

        self.proj_conv = nn.Conv1d(dim, dim, kernel_size=1, stride=1)
        self.proj_bn = nn.BatchNorm1d(dim)
        self.proj_lif = DynamicTauLIFNode(channels=dim,tau=2.0, detach_reset=True, cupy_fp32_inference=True)  # 单步模式

    def forward(self, x, res_attn):
        # 输入形状: [B, C, D, H, W]
        B, C, D, H, W = x.shape
        x = x.flatten(2)  # [B, C, D*H*W]
        N = D * H * W

        # Q路径
        q = self.q_conv(x)  # [B, C, N]
        q = self.q_bn(q)
        q = self.q_lif(q)
        q = q.reshape(B, self.num_heads, C // self.num_heads, N).permute(0, 1, 3, 2)  # [B, num_heads, N, head_dim]

        # K路径
        k = self.k_conv(x)
        k = self.k_bn(k)
        k = self.k_lif(k)
        k = k.reshape(B, self.num_heads, C // self.num_heads, N).permute(0, 1, 2, 3)  # [B, num_heads, head_dim, N]

        # V路径
        v = self.v_conv(x)
        v = self.v_bn(v)
        v = self.v_lif(v)
        v = v.reshape(B, self.num_heads, C // self.num_heads, N).permute(0, 1, 3, 2)  # [B, num_heads, N, head_dim]

        # 注意力计算
        attn = (q @ k) * self.scale
        x = attn @ v
        x = x.permute(0, 1, 3, 2).reshape(B, C, N)  # [B, C, N]
        x = self.attn_lif(x)

        # 投影
        x = self.proj_conv(x)
        x = self.proj_bn(x)
        x = self.proj_lif(x)
        x = x.reshape(B, C, D, H, W)  # 恢复空间维度
        return x, v


# ==========================================
# 4. Block, MLP, 主模型
# ==========================================
class EfficientMLP(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1_conv = nn.Conv3d(in_features, hidden_features, kernel_size=1, stride=1)
        self.fc1_bn = nn.BatchNorm3d(hidden_features)
        self.fc1_lif = VoxelDynamicLIF(tau=2.0, detach_reset=True)

        self.fc2_conv = nn.Conv3d(hidden_features, out_features, kernel_size=1, stride=1)
        self.fc2_bn = nn.BatchNorm3d(out_features)
        self.fc2_lif = VoxelDynamicLIF(tau=2.0, detach_reset=True)

    def forward(self, x):
        x = self.fc1_conv(x)
        x = self.fc1_bn(x)
        x = self.fc1_lif(x)  # 此时 x 是 [B, C, D, H, W], LIF 会自动适配
        x = self.fc2_conv(x)
        x = self.fc2_bn(x)
        x = self.fc2_lif(x)
        return x


class EfficientBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., norm_layer=nn.LayerNorm, sr_ratio=1):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = EfficientSpikeSelfAttention(dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,
                                                attn_drop=attn_drop, proj_drop=drop, sr_ratio=sr_ratio)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = EfficientMLP(in_features=dim, hidden_features=mlp_hidden_dim, drop=drop)

    def forward(self, x, res_attn):
        x_attn, attn = self.attn(x, res_attn)
        x = x + x_attn
        x = x + self.mlp(x)
        return x, attn


class EfficientSFP(nn.Module):
    def __init__(self, img_size_d=128, img_size_h=128, img_size_w=128, patch_size=4, in_channels=2, embed_dims=256,
                 dropout_rate=0.1):
        super().__init__()
        final_dim = embed_dims[-1] if isinstance(embed_dims, list) else embed_dims

        self.conv_layers = nn.ModuleList()
        for i in range(4):
            in_ch = in_channels if i == 0 else final_dim // (2 * (2 ** (3 - i)))
            out_ch = final_dim // (2 ** (3 - i))

            block = nn.Sequential(
                nn.Conv3d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm3d(out_ch),
                nn.Dropout3d(dropout_rate) if i in [0, 1, 3] else nn.Identity(),
                VoxelDynamicLIF(tau=2.0, detach_reset=True),
                nn.MaxPool3d(kernel_size=3, stride=2, padding=1)
            )
            self.conv_layers.append(block)

        self.rpe_conv = nn.Conv3d(final_dim, final_dim, kernel_size=3, stride=1, padding=1, bias=False)
        self.rpe_bn = nn.BatchNorm3d(final_dim)
        self.rpe_lif = VoxelDynamicLIF(tau=2.0, detach_reset=True)

        self.adaptive_propagator = AdaptiveEventPropagation(stride=1, padding=1)
        self.pool_propagator = MaxPoolEventPropagation(kernel_size=3, stride=2, padding=1)

    def forward(self, x, event_mask=None, current_timestep=None):
        event_mask_tensor = event_mask
        if isinstance(event_mask_tensor, list):
            event_mask_tensor = torch.stack(event_mask_tensor)

        for i, conv_block in enumerate(self.conv_layers):
            conv_layer = conv_block[0]
            lif_layer = conv_block[3]
            pool_layer = conv_block[4]

            # 1. Mask 传播 (保持 Mask 维度 [B, C, D, H, W])
            if event_mask_tensor is not None:
                # 注意：Conv层权重是 [Out, In, k...], 这里 Propagator 会输出 [B, Out, D, H, W] 的 Mask
                event_mask_tensor = self.adaptive_propagator(event_mask_tensor, conv_layer.weight)

            # 2. LIF 门控
            if event_mask_tensor is not None:
                lif_layer.set_event_context(event_mask_tensor, current_timestep)

            # 3. 特征计算
            x = conv_layer(x)
            x = conv_block[1](x)
            x = conv_block[2](x)
            x = lif_layer(x)

            x_pre_pool = x
            x = pool_layer(x)

            # 4. Mask 池化
            if event_mask_tensor is not None:
                event_mask_tensor = self.pool_propagator(event_mask_tensor, x_pre_pool)

        # RPE
        x_feat = x
        if event_mask_tensor is not None:
            self.rpe_lif.set_event_context(event_mask_tensor, current_timestep)

        x = self.rpe_conv(x)
        x = self.rpe_bn(x)
        x = self.rpe_lif(x)
        x = x + x_feat

        return x, (x.shape[2], x.shape[3], x.shape[4]), event_mask_tensor


class EfficientSpikeBasdTransformer(nn.Module):
    def __init__(self,
                 img_size_d=128, img_size_h=128, img_size_w=128, patch_size=16, in_channels=1, drop_rate=0.1,
                 num_classes=2,
                 embed_dims=[64, 128, 256], num_heads=[1, 2, 4], mlp_ratios=[4, 4, 4], qkv_bias=False, qk_scale=None,
                 attn_drop_rate=0., drop_path_rate=0., norm_layer=nn.LayerNorm, T=4,
                 depths=[6, 8, 6],
                 sr_ratios=[8, 4, 2], pretrained=False, pretrained_cfg=None):
        super().__init__()
        self.num_classes = num_classes
        self.depths = depths if isinstance(depths, list) else [depths]
        self.T = T
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(self.depths))]

        self.patch_embed = EfficientSFP(
            img_size_d=img_size_d, img_size_h=img_size_h, img_size_w=img_size_w,
            patch_size=patch_size, in_channels=in_channels, embed_dims=embed_dims, dropout_rate=drop_rate,
        )

        dim = embed_dims[-1] if isinstance(embed_dims, list) else embed_dims
        heads = num_heads[-1] if isinstance(num_heads, list) else num_heads

        self.blocks = nn.ModuleList()
        for i in range(sum(self.depths)):
            self.blocks.append(EfficientBlock(
                dim=dim, num_heads=heads, mlp_ratio=mlp_ratios[0] if isinstance(mlp_ratios, list) else mlp_ratios,
                qkv_bias=qkv_bias, qk_scale=qk_scale, drop=drop_rate, attn_drop=attn_drop_rate,
                drop_path=dpr[i], norm_layer=norm_layer,
                sr_ratio=sr_ratios[0] if isinstance(sr_ratios, list) else sr_ratios
            ))

        self.head = nn.Linear(dim, num_classes) if num_classes > 0 else nn.Identity()
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward_features(self, x, event_mask=None, current_timestep=None):
        x, spatial_shape, event_mask = self.patch_embed(x, event_mask, current_timestep)


        # 修改：不再压缩 Mask 通道，保留 [B, C, D, H, W] 传入 Block
        attn = None
        for i, blk in enumerate(self.blocks):
            x, attn = blk(x, attn)

        x = x.flatten(2).mean(2)
        return x

    def forward(self, x, event_mask=None, current_timestep=None):
        outputs = self.forward_features(x, event_mask, current_timestep)
        outputs = self.head(outputs)
        return outputs


@register_model
def fmri_spike_A_B(**kwargs):
    model = EfficientSpikeBasdTransformer(**kwargs)
    model.default_cfg = _cfg()
    return model
