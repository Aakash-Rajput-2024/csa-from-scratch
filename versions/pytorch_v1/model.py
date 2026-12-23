"""YOUR FILE: CSA2 attention, version pytorch_v1 (plain PyTorch).

Every version folder (versions/<name>/model.py) has the same interface:

    Attention(cfg, layer_idx, mode)
    forward(x, start_pos, caches) -> y          x, y: [B, T, d_model]

  mode     "swa" | "full" | "reindex" | "reuse"   (see csa2/config.py)
  start_pos  0 for prefill. For decode, T == 1 and start_pos is the current length.
  caches   a plain dict that lives for one generation.
           Your private state:   caches.setdefault(self.layer_idx, {})
           State shared by layers (main KV, indexer K, top-k indices): caches.setdefault("shared", {})
           You choose the layout. Prefill must fill the caches, decode must append to them.

Wrap your steps in `prof.region("name")` so they show up in nsys.
Run it with:  python bench.py --impl pytorch_v1      (the tests find it by folder name)

Questions to answer from the paper before you start (also in README.md):
  - how the m tokens of a block are combined into one compressed entry
  - how the indexer scores entries, and how indexer K is projected from the main KV
  - one softmax or two for (window part, compressed part)
  - where RoPE is applied
"""
import torch
import torch.nn as nn

from csa2 import prof  # noqa: F401  (use prof.region in your code)


class Attention(nn.Module):
    def __init__(self, cfg, layer_idx, mode):
        super().__init__()

        self.cfg, self.layer_idx, self.mode = cfg, layer_idx, mode
        d, H, c = cfg.d_model, cfg.n_heads, cfg.head_dim

        self.wq = nn.Linear(d, H * c, bias=False)
        self.wkw = nn.Linear(d, c, bias=False)
        self.wo = nn.Linear(H * c, d, bias=False)
        
        if mode == "full":
            self.wc = nn.Linear(d, c, bias=False)
            self.wz = nn.Linear(d, c, bias=False)
            self.bias = nn.Parameter(torch.zeros(cfg.block_size, c))
            self.wik = nn.Linear(c, cfg.idx_dim, bias=False)  # indexer keys, from the entries
        if mode in ("full", "reindex"):
            self.wiq = nn.Linear(d, cfg.idx_heads * cfg.idx_dim, bias=False)  # indexer queries
            self.ww = nn.Linear(d, cfg.idx_heads, bias=False)  # indexer head weights

    def forward(self, x, start_pos, caches):
        B, T, _ = x.shape
        H, c = self.cfg.n_heads, self.cfg.head_dim
        pos = torch.arange(start_pos, start_pos + T, device=x.device)

        q = self._rope(self.wq(x).view(B, T, H, c), pos)
        raw = self.wkw(x)
        k = self._rope(raw, pos)

        keys, values, valid = self._window(k, raw, pos, caches)

        if self.mode == "full":
            self._update_entries(x, caches)
        if self.mode in ("full", "reindex") and "ent" in caches.get("shared", {}):
            self._select(x, pos, caches)
        if self.mode != "swa" and "topk" in caches.get("shared", {}):
            ek, ev, evalid = self._entries(caches)
            keys = torch.cat([ek, keys], dim=2)
            values = torch.cat([ev, values], dim=2)
            valid = torch.cat([evalid, valid], dim=2)

        return self.wo(self._attend(q, keys, values, valid).reshape(B, T, -1))

    def _rope(self, x, pos):
        cfg = self.cfg
        r = cfg.rope_dim
        half = r // 2

        inv_freq = 1.0 / cfg.rope_theta ** (torch.arange(0, r, 2, device=x.device) / r)
        angles = pos[:, None].float() * inv_freq  # [T, half]
        shape = (1, -1, *([1] * (x.dim() - 3)), half)
        cos, sin = angles.cos().view(shape), angles.sin().view(shape)

        x1, x2 = x[..., -r:-half].float(), x[..., -half:].float()
        rotated = torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1).to(x.dtype)
        return torch.cat((x[..., :-r], rotated), dim=-1)

    def _window(self, k, v, pos, caches):
        W = self.cfg.window
        cache = caches.setdefault(self.layer_idx, {})

        cache["k"] = k if "k" not in cache else torch.cat([cache["k"], k], dim=1)
        cache["v"] = v if "v" not in cache else torch.cat([cache["v"], v], dim=1)

        offs = pos[:, None] - W + 1 + torch.arange(W, device=pos.device)

        valid = offs >= 0

        idx = offs.clamp(min=0)

        return cache["k"][:, idx], cache["v"][:, idx], valid[None].expand(k.shape[0], -1, -1)

    def _attend(self, q, keys, values, valid):
        scores = torch.einsum("bthc,btwc->bthw" , q, keys)/self.cfg.head_dim ** 0.5
        scores = scores.masked_fill(~valid[: , :, None, :] , float("-inf"))
        probs = scores.softmax(-1)
        
        return torch.einsum("bthw,btwc->bthc", probs, values)
    
    
    def _compress(self,x):
        B,T,_ = x.shape
        
        m,c = self.cfg.block_size , self.cfg.head_dim 
        
        C = self.wc(x).view(B , T//m, m, c)
        Z = self.wz(x).view(B , T//m, m, c) + self.bias
        
        return (Z.softmax(dim = 2) * C).sum(dim = 2)
    
    def _update_entries(self, x, caches):
        m = self.cfg.block_size
        shared = caches.setdefault("shared", {})

        buf = x if "pend" not in shared else torch.cat([shared["pend"], x], dim=1)
        n = buf.shape[1] // m * m

        if n > 0:
            new = self._compress(buf[:, :n])
            ik = self.wik(new)
            shared["ent"] = new if "ent" not in shared else torch.cat([shared["ent"], new], dim=1)
            shared["ik"] = ik if "ik" not in shared else torch.cat([shared["ik"], ik], dim=1)
        shared["pend"] = buf[:, n:]

    def _select(self, x, pos, caches):
        cfg = self.cfg
        B, T, _ = x.shape
        shared = caches["shared"]
        ik = shared["ik"]  # [B, nb, ci]
        nb = ik.shape[1]

        qi = self.wiq(x).view(B, T, cfg.idx_heads, cfg.idx_dim)  # [B, T, Hi, ci]
        w = self.ww(x)  # [B, T, Hi]
        dots = torch.einsum("bthd,bsd->bths", qi, ik)  # [B, T, Hi, nb]
        score = (w[..., None] * dots.relu()).sum(dim=2)  # [B, T, nb]

        visible = torch.arange(nb, device=x.device) < (pos // cfg.block_size)[:, None]  # [T, nb]
        score = score + torch.arange(nb, device=x.device) * 1e-6  # tie-break: newer entry wins
        score = score.masked_fill(~visible, float("-inf"))

        idx = score.topk(min(cfg.top_k, nb), dim=-1).indices  # [B, T, k]
        valid = visible[torch.arange(T, device=x.device)[None, :, None], idx]  # [B, T, k]
        shared["topk"] = (idx, valid)

    def _entries(self, caches):
        m = self.cfg.block_size
        shared = caches["shared"]
        idx, valid = shared["topk"]
        ent = shared["ent"]  # [B, nb, c]

        epos = torch.arange(ent.shape[1], device=ent.device) * m + (m - 1)
        ent_k = self._rope(ent, epos)  # keys get RoPE, values stay raw
        b = torch.arange(ent.shape[0], device=ent.device)[:, None, None]
        return ent_k[b, idx], ent[b, idx], valid  # [B,T,k,c], [B,T,k,c], [B,T,k]
