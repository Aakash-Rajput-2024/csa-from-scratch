# csa-from-scratch

DeepSeek-V4.1 **CSA2** attention, written from scratch: PyTorch reference first, then CUDA kernels, then profiling.
It runs inside a small "mini CSA2" model, so you can measure TTFT and tokens per second on a free Colab T4.

Paper: [DeepSeek-V4.1-Flash](https://arxiv.org/pdf/2609.19969). The real model is about 510 GB. This repo uses a mini config (about 24M parameters). All mini sizes are my own choices, not paper values.

## Layout

```
csa2/        shared infra (Claude): config, backbone, engine, rope, prof, testing, kernels loader
versions/    one folder per version. Each has model.py with class Attention.
  dense/       baseline: normal attention (Claude)
  pytorch_v1/  your PyTorch CSA2
  cuda_v1/     your CUDA kernels. bindings.cpp and smoke.cu are the starting template.
  ...          add cuda_v2, triton_v1, ... the same way: copy a folder, change it
bench.py     TTFT and tokens/s for any version:  --impl <folder name>
tests/       every folder in versions/ is tested automatically
```

A new version never changes an old one. Compare versions with `bench.py --impl <name>`.

## Quick start (Mac, CPU)

```bash
pip install -r requirements.txt
python -m pytest -q -s                                  # tests
python bench.py --impl dense --device cpu --lens 512 2048 --new 16
```

`--impl pytorch_v1` works after you write `versions/pytorch_v1/model.py`.

## Quick start (Colab T4)

1. Push this repo to GitHub, then in Colab: `!git clone <your repo url>` and `%cd csa-from-scratch`.
2. `!bash scripts/colab_setup.sh` (installs ncu, nsys, ninja)
3. Smoke test the build chain:
   ```python
   import torch
   from csa2.kernels import load_kernels
   k = load_kernels("versions/cuda_v1")
   x = torch.zeros(8, device="cuda")
   print(k.add_one(x))   # all ones
   ```
4. Benchmark: `!python bench.py --impl dense --dtype float16 --lens 1024 4096 8192 16384 --new 64`

## Profiling on Colab

```bash
# Timeline: which kernel is slow. NVTX regions show up as attn.L1.full etc.
!/opt/nvidia/nsight-systems/2025.3.2/target-linux-x64/nsys profile -t cuda,nvtx -o profiles/csa2_timeline --force-overwrite true python bench.py --impl cuda_v1 --lens 4096 --new 8 --warmup 0 --reps 1
!/opt/nvidia/nsight-systems/2025.3.2/target-linux-x64/nsys stats profiles/csa2_timeline.nsys-rep

# One kernel in detail: why it is slow. -k picks kernels by name, -c limits the count.
!/usr/local/cuda-13.0/bin/ncu --set full -k regex:compress -c 3 -o profiles/compress python bench.py --impl cuda_v1 --lens 4096 --new 8 --warmup 0 --reps 1
```

Download the `.nsys-rep` and `.ncu-rep` files and open them in the free Nsight apps on your Mac.
Time a single kernel with `csa2.prof.time_fn(lambda: ...)`.

## The attention interface

```
Attention(cfg, layer_idx, mode).forward(x, start_pos, caches) -> y     # in versions/<name>/model.py
```

- `x`, `y`: `[B, T, d_model]`. Prefill: `start_pos = 0`. Decode: `T = 1`, `start_pos` is the current length.
- `caches`: one plain dict per generation. Private state: `caches.setdefault(layer_idx, {})`. State shared by layers (main KV, indexer K, top-k indices): `caches.setdefault("shared", {})`.
- `mode`: `swa`, `full`, `reindex` or `reuse`. See `csa2/config.py`.

`tests/test_backbone.py::test_prefill_plus_decode_equals_full_forward` is your main correctness test. It starts to run when a version works. Prefill plus step-by-step decode must give the same logits as one full pass.

## Mini config

| Item | Value |
| --- | --- |
| Layers | 8: `swa, full, reuse, reuse, reindex, reuse, reuse, reuse` |
| d_model / heads / head_dim | 512 / 8 / 64, one shared KV latent |
| Block size m / top-k / window | 4 / 64 / 32 |
| Indexer heads / dim | 4 / 32 |
| Max sequence length | 16384 |
| Left out on purpose | MoE, mHC, Engram, vision, FP4 |

## Paper questions (fill this in first)

| Question | Your answer |
| --- | --- |
| How are the m tokens of one block combined into one compressed entry? | |
| How is indexer K projected from the main KV entries? | |
| How does the indexer score entries? | |
| One softmax or two for the window part and the compressed part? | |
| Where is RoPE applied (and to which channels)? | |
| What exactly do `reindex` and `reuse` layers read from the earlier layer? | |
| Input and output shape of each step | |

If the paper does not say, choose a simple option and write it in the log below.

## Design decisions log

- Dense baseline: `K = RoPE(kv)`, `V = kv`, one shared KV head, RoPE on the last `rope_dim` channels.

## Results

| Date | What | Number |
| --- | --- | --- |
| | | |

## Post log

| Milestone | Posted |
| --- | --- |
| Start | |
