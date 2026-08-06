"""Vendored V-JEPA ViT encoder and attentive pooler.

Adapted from https://github.com/facebookresearch/jepa (CC-BY-NC 4.0), with masking,
training-time init, and multi-clip/multi-view aggregation removed.
"""

import math
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def get_1d_sincos_pos_embed_from_grid(embed_dim: int, pos: Tensor) -> Tensor:
    """pos: (M,) positions -> (M, embed_dim) sin/cos embedding."""
    assert embed_dim % 2 == 0
    omega = torch.arange(embed_dim // 2, dtype=torch.float64)
    omega = 1.0 / 10000 ** (omega / (embed_dim / 2.0))
    out = pos.reshape(-1)[:, None] * omega[None, :]  # (M, D/2)
    return torch.cat([out.sin(), out.cos()], dim=1)


def get_3d_sincos_pos_embed(
    embed_dim: int, grid_size: int, grid_depth: int, uniform_power: bool = False
) -> Tensor:
    """(grid_depth * grid_size * grid_size, embed_dim), indexed as [d, h, w]."""
    grid_d, grid_h, grid_w = torch.meshgrid(
        torch.arange(grid_depth, dtype=torch.float64),
        torch.arange(grid_size, dtype=torch.float64),
        torch.arange(grid_size, dtype=torch.float64),
        indexing="ij",
    )

    if uniform_power:
        d_dim = h_dim = w_dim = int(math.ceil(embed_dim / 6) * 2)
    else:
        d_dim, h_dim, w_dim = embed_dim // 2, embed_dim // 4, embed_dim // 4

    emb_d = get_1d_sincos_pos_embed_from_grid(d_dim, grid_d)
    emb_h = get_1d_sincos_pos_embed_from_grid(h_dim, grid_h)
    emb_w = get_1d_sincos_pos_embed_from_grid(w_dim, grid_w)
    return torch.cat([emb_d, emb_h, emb_w], dim=1)[:, :embed_dim]


class PatchEmbed3D(nn.Module):
    def __init__(
        self, patch_size: int = 16, tubelet_size: int = 2, in_chans: int = 3, embed_dim: int = 768
    ):
        super().__init__()
        self.proj = nn.Conv3d(
            in_chans,
            embed_dim,
            kernel_size=(tubelet_size, patch_size, patch_size),
            stride=(tubelet_size, patch_size, patch_size),
        )

    def forward(self, x: Tensor) -> Tensor:
        # (B, C, T, H, W) -> (B, T//tubelet * H//patch * W//patch, D)
        return self.proj(x).flatten(2).transpose(1, 2)


class MLP(nn.Module):
    def __init__(self, in_features: int, hidden_features: int):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, in_features)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(self.act(self.fc1(x)))


class Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 8, qkv_bias: bool = False):
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: Tensor) -> Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)  # each (B, heads, N, head_dim)
        x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(B, N, C))


class Block(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float, qkv_bias: bool, norm_layer):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias)
        self.norm2 = norm_layer(dim)
        self.mlp = MLP(dim, int(dim * mlp_ratio))

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class CrossAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 12, qkv_bias: bool = False):
        super().__init__()
        self.num_heads = num_heads
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        # Upstream defines `proj` but never applies it in forward(); the released probe was
        # trained that way, so it is kept (to load the checkpoint) and likewise unused.
        self.proj = nn.Linear(dim, dim)

    def forward(self, q: Tensor, x: Tensor) -> Tensor:
        B, n, C = q.shape
        q = self.q(q).reshape(B, n, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        N = x.shape[1]
        kv = self.kv(x).reshape(B, N, 2, self.num_heads, C // self.num_heads)
        k, v = kv.permute(2, 0, 3, 1, 4).unbind(0)
        q = F.scaled_dot_product_attention(q, k, v)
        return q.transpose(1, 2).reshape(B, n, C)


class CrossAttentionBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float, qkv_bias: bool, norm_layer):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.xattn = CrossAttention(dim, num_heads=num_heads, qkv_bias=qkv_bias)
        self.norm2 = norm_layer(dim)
        self.mlp = MLP(dim, int(dim * mlp_ratio))

    def forward(self, q: Tensor, x: Tensor) -> Tensor:
        q = q + self.xattn(q, self.norm1(x))
        return q + self.mlp(self.norm2(q))


class AttentivePooler(nn.Module):
    """Single-query attentive pooler (the `pooler` half of V-JEPA's AttentiveClassifier)."""

    def __init__(
        self,
        embed_dim: int = 768,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        norm_layer=nn.LayerNorm,
    ):
        super().__init__()
        self.query_tokens = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.cross_attention_block = CrossAttentionBlock(
            embed_dim, num_heads, mlp_ratio, qkv_bias, norm_layer
        )

    def forward(self, x: Tensor) -> Tensor:
        # (B, N, D) -> (B, 1, D)
        return self.cross_attention_block(self.query_tokens.expand(len(x), -1, -1), x)


class VisionTransformer(nn.Module):
    """V-JEPA video ViT. Input (B, C, T, H, W), output (B, num_tokens, embed_dim)."""

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        num_frames: int = 16,
        tubelet_size: int = 2,
        in_chans: int = 3,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        norm_layer=nn.LayerNorm,
        uniform_power: bool = False,
    ):
        super().__init__()
        self.num_features = self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.input_size = img_size
        self.patch_size = patch_size
        self.num_frames = num_frames
        self.tubelet_size = tubelet_size
        self.uniform_power = uniform_power

        self.patch_embed = PatchEmbed3D(patch_size, tubelet_size, in_chans, embed_dim)
        self.num_patches = (num_frames // tubelet_size) * (img_size // patch_size) ** 2

        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.num_patches, embed_dim), requires_grad=False
        )
        sincos = get_3d_sincos_pos_embed(
            embed_dim, img_size // patch_size, num_frames // tubelet_size, uniform_power
        )
        self.pos_embed.data.copy_(sincos.float().unsqueeze(0))

        self.blocks = nn.ModuleList(
            [Block(embed_dim, num_heads, mlp_ratio, qkv_bias, norm_layer) for _ in range(depth)]
        )
        self.norm = norm_layer(embed_dim)

    def interpolate_pos_encoding(self, x: Tensor) -> Tensor:
        """Trilinearly resample the pos-embed grid when input T/H/W differ from pretraining."""
        _, N, dim = self.pos_embed.shape
        _, _, T, H, W = x.shape
        if H == self.input_size and W == self.input_size and T == self.num_frames:
            return self.pos_embed

        # Measure input and pretraining grids in patches
        T, H, W = T // self.tubelet_size, H // self.patch_size, W // self.patch_size
        N_t = self.num_frames // self.tubelet_size
        N_h = N_w = self.input_size // self.patch_size
        assert N_h * N_w * N_t == N, "Positional embedding initialized incorrectly"

        pos_embed = self.pos_embed.reshape(1, N_t, N_h, N_w, dim).permute(0, 4, 1, 2, 3)
        pos_embed = F.interpolate(
            pos_embed, scale_factor=(T / N_t, H / N_h, W / N_w), mode="trilinear"
        )
        return pos_embed.permute(0, 2, 3, 4, 1).view(1, -1, dim)

    def forward(self, x: Tensor) -> Tensor:
        pos_embed = self.interpolate_pos_encoding(x)
        x = self.patch_embed(x) + pos_embed
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)


def vit_large(**kwargs) -> VisionTransformer:
    return VisionTransformer(
        patch_size=16,
        embed_dim=1024,
        depth=24,
        num_heads=16,
        mlp_ratio=4,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        **kwargs,
    )


def vit_huge(**kwargs) -> VisionTransformer:
    return VisionTransformer(
        patch_size=16,
        embed_dim=1280,
        depth=32,
        num_heads=16,
        mlp_ratio=4,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        **kwargs,
    )
