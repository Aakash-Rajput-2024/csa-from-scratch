"""The boring parts of the model: embedding, norm, MLP, blocks, LM head.

The attention layer is plugged in by `attn_impl`, the name of a folder in versions/
(versions/dense is the baseline written by Claude, the others are yours).
Every versions/<name>/model.py defines `Attention` with this interface:
    forward(x, start_pos, caches) -> y
  x         [B, T, d_model]
  start_pos position of x[:, 0] in the sequence (0 for prefill, then the current length for decode)
  caches    a plain dict that lives for one generation.
            Private state of a layer:  caches.setdefault(layer_idx, {})
            State shared between layers (KV, indexer K, top-k indices):  caches.setdefault("shared", {})
"""
import importlib

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import prof


def make_attn(impl, cfg, idx):
    """impl is a folder name in versions/, e.g. "dense" or "pytorch_v1"."""
    return importlib.import_module(f"versions.{impl}.model").Attention(cfg, idx, cfg.layer_modes[idx])


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (xf * self.weight.float()).to(x.dtype)


class SwiGLU(nn.Module):
    def __init__(self, d, hidden):
        super().__init__()
        self.w1 = nn.Linear(d, hidden, bias=False)
        self.w3 = nn.Linear(d, hidden, bias=False)
        self.w2 = nn.Linear(hidden, d, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, cfg, idx, attn_impl):
        super().__init__()
        self.idx, self.mode = idx, cfg.layer_modes[idx]
        self.attn_norm = RMSNorm(cfg.d_model)
        self.attn = make_attn(attn_impl, cfg, idx)
        self.mlp_norm = RMSNorm(cfg.d_model)
        self.mlp = SwiGLU(cfg.d_model, cfg.ffn_dim)

    def forward(self, x, start_pos, caches):
        with prof.region(f"attn.L{self.idx}.{self.mode}"):
            x = x + self.attn(self.attn_norm(x), start_pos, caches)
        with prof.region(f"mlp.L{self.idx}"):
            x = x + self.mlp(self.mlp_norm(x))
        return x


class MiniLM(nn.Module):
    def __init__(self, cfg, attn_impl="dense"):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg, i, attn_impl) for i in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.d_model)

    def forward(self, tokens, start_pos=0, caches=None, last_only=False):
        """tokens [B, T] -> logits [B, T, vocab] (or [B, 1, vocab] if last_only)."""
        caches = {} if caches is None else caches
        x = self.embed(tokens)
        for blk in self.blocks:
            x = blk(x, start_pos, caches)
        x = self.norm(x[:, -1:] if last_only else x)
        return F.linear(x, self.embed.weight)  # tied LM head
