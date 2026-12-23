from functools import lru_cache

import torch


@lru_cache(maxsize=None)
def rope_table(rope_dim: int, max_len: int, theta: float, device):
    """cos/sin tables, float32, shape [max_len, rope_dim // 2]."""
    inv_freq = 1.0 / theta ** (torch.arange(0, rope_dim, 2, dtype=torch.float32, device=device) / rope_dim)
    angles = torch.arange(max_len, dtype=torch.float32, device=device)[:, None] * inv_freq[None, :]
    return angles.cos(), angles.sin()


def apply_rope(x, pos, cos_t, sin_t):
    """Rotate the last `2 * cos_t.shape[-1]` channels of x.

    x:   [B, T, D] or [B, T, H, D]
    pos: LongTensor [T] or [B, T], the position of each token
    """
    r = cos_t.shape[-1] * 2
    cos, sin = cos_t[pos], sin_t[pos]  # [T, r/2] or [B, T, r/2]
    if cos.dim() == 2:
        cos, sin = cos[None], sin[None]
    extra = x.dim() - 3
    shape = (cos.shape[0], cos.shape[1], *([1] * extra), r // 2)
    cos, sin = cos.reshape(shape), sin.reshape(shape)
    xr = x[..., -r:].float()
    x1, x2 = xr[..., : r // 2], xr[..., r // 2 :]
    rot = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(x.dtype)
    return torch.cat([x[..., :-r], rot], dim=-1)
