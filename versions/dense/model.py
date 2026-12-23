"""Dense attention baseline (full causal attention, one shared KV latent).

It has the same interface as every other version, so they can be swapped and compared.
Design choices of this baseline: K = RoPE(kv), V = kv (V has no RoPE).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from csa2.rope import apply_rope, rope_table


class Attention(nn.Module):
    def __init__(self, cfg, layer_idx, mode=None):  # mode is ignored
        super().__init__()
        self.cfg, self.layer_idx = cfg, layer_idx
        H, hd, d = cfg.n_heads, cfg.head_dim, cfg.d_model
        self.q_proj = nn.Linear(d, H * hd, bias=False)
        self.kv_proj = nn.Linear(d, hd, bias=False)
        self.o_proj = nn.Linear(H * hd, d, bias=False)

    def forward(self, x, start_pos, caches):
        cfg = self.cfg
        B, T, _ = x.shape
        H, hd = cfg.n_heads, cfg.head_dim
        S = start_pos + T
        assert S <= cfg.max_seq_len
        cos, sin = rope_table(cfg.rope_dim, cfg.max_seq_len, cfg.rope_theta, x.device)
        pos = torch.arange(start_pos, S, device=x.device)

        q = apply_rope(self.q_proj(x).view(B, T, H, hd), pos, cos, sin)
        kv = self.kv_proj(x)
        k = apply_rope(kv, pos, cos, sin)

        c = caches.setdefault(self.layer_idx, {})
        if "k" not in c:
            c["k"] = x.new_zeros(B, cfg.max_seq_len, hd)
            c["v"] = x.new_zeros(B, cfg.max_seq_len, hd)
        c["k"][:, start_pos:S] = k
        c["v"][:, start_pos:S] = kv
        K = c["k"][:, :S].unsqueeze(1).expand(B, H, S, hd)
        V = c["v"][:, :S].unsqueeze(1).expand(B, H, S, hd)

        qh = q.transpose(1, 2)
        if T == 1:
            out = F.scaled_dot_product_attention(qh, K, V)
        elif start_pos == 0:
            out = F.scaled_dot_product_attention(qh, K, V, is_causal=True)
        else:
            mask = torch.arange(S, device=x.device)[None, :] <= pos[:, None]
            out = F.scaled_dot_product_attention(qh, K, V, attn_mask=mask)
        return self.o_proj(out.transpose(1, 2).reshape(B, T, H * hd))
