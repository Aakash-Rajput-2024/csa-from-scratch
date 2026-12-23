import time
from dataclasses import dataclass

import torch

from .prof import sync


@dataclass
class GenResult:
    tokens: torch.Tensor  # [B, max_new]
    ttft_s: float  # time to first token = prefill + first sample
    decode_s: float  # time for the remaining max_new - 1 tokens
    tok_per_s: float  # decode speed, tokens per second per sequence
    peak_mem_mb: float  # CUDA peak memory, 0 on other devices


@torch.no_grad()
def generate(model, prompt, max_new):
    """Greedy decoding. prompt [B, L]. Call model.eval() first."""
    assert prompt.shape[1] + max_new <= model.cfg.max_seq_len
    if prompt.is_cuda:
        torch.cuda.reset_peak_memory_stats()
    caches = {}

    sync()
    t0 = time.perf_counter()
    nxt = model(prompt, 0, caches, last_only=True)[:, -1].argmax(-1, keepdim=True)
    sync()
    t1 = time.perf_counter()

    out, pos = [nxt], prompt.shape[1]
    for _ in range(max_new - 1):
        nxt = model(nxt, pos, caches, last_only=True)[:, -1].argmax(-1, keepdim=True)
        out.append(nxt)
        pos += 1
    sync()
    t2 = time.perf_counter()

    decode_s = t2 - t1
    return GenResult(
        tokens=torch.cat(out, dim=1),
        ttft_s=t1 - t0,
        decode_s=decode_s,
        tok_per_s=(max_new - 1) / decode_s if max_new > 1 and decode_s > 0 else 0.0,
        peak_mem_mb=torch.cuda.max_memory_allocated() / 2**20 if prompt.is_cuda else 0.0,
    )
