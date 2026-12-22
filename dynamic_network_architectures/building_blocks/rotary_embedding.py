from typing import Sequence

import torch
from timm.layers import build_rotary_pos_embed
from torch import nn


class RotaryEmbeddingCat(nn.Module):
    """
    Rotary position embedding (concatenated sin and cos) for a fixed feature map with any number of spatial axes.

    Same values as timm.layers.RotaryEmbeddingCat with feat_shape in timm < 1.0.23. Newer versions of that class only
    support 2D feature maps, so 3D networks such as Primus cannot use it. The embedding is a non-persistent buffer: it
    is not part of the state_dict.

    kwargs are passed to timm.layers.build_rotary_pos_embed.
    """

    def __init__(self, dim: int, feat_shape: Sequence[int], **kwargs):
        super().__init__()
        sin_emb, cos_emb = build_rotary_pos_embed(feat_shape=feat_shape, dim=dim, **kwargs)
        self.register_buffer("pos_embed", torch.cat((sin_emb, cos_emb), -1), persistent=False)

    def get_embed(self) -> torch.Tensor:
        return self.pos_embed
