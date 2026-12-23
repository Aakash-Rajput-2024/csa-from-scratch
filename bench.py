"""TTFT and tokens/s benchmark.   python bench.py --impl pytorch_v1 --lens 1024 4096 --new 64"""
import argparse
import statistics

import torch

from csa2.backbone import MiniLM
from csa2.config import MiniCSA2Config
from csa2.engine import generate

ap = argparse.ArgumentParser()
ap.add_argument("--impl", default="dense", help="a folder name in versions/")
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
ap.add_argument("--dtype", default="float32", choices=["float32", "float16"])
ap.add_argument("--lens", type=int, nargs="+", default=[1024, 4096])
ap.add_argument("--new", type=int, default=64)
ap.add_argument("--warmup", type=int, default=1)
ap.add_argument("--reps", type=int, default=3)
a = ap.parse_args()

torch.manual_seed(0)
cfg = MiniCSA2Config()
model = MiniLM(cfg, a.impl).to(a.device, getattr(torch, a.dtype)).eval()
print(f"impl={a.impl} device={a.device} dtype={a.dtype} params={sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")
print("| prompt_len | TTFT (ms) | tokens/s | peak mem (MB) |\n|---|---|---|---|")
for L in a.lens:
    prompt = torch.randint(0, cfg.vocab_size, (1, L), device=a.device)
    for _ in range(a.warmup):
        generate(model, prompt, a.new)
    res = [generate(model, prompt, a.new) for _ in range(a.reps)]
    print(f"| {L} | {statistics.median(r.ttft_s for r in res) * 1e3:.1f} | "
          f"{statistics.median(r.tok_per_s for r in res):.1f} | {max(r.peak_mem_mb for r in res):.0f} |")
