"""Compile the .cu files and bindings.cpp of one version folder into a PyTorch extension.

    from csa2.kernels import load_kernels
    k = load_kernels("versions/cuda_v1")
    k.add_one(x)

The first call compiles (about a minute). Later calls use the cache.
Needs a CUDA GPU, nvcc and ninja (Colab has them).
"""
from pathlib import Path

from torch.utils.cpp_extension import load


def load_kernels(version_dir, verbose=True):
    d = Path(version_dir)
    sources = [str(d / "bindings.cpp")] + sorted(str(p) for p in d.glob("*.cu"))
    return load(
        name=f"csa2_{d.name}",
        sources=sources,
        extra_cuda_cflags=["-O3", "-lineinfo"],  # -lineinfo lets ncu show source lines
        verbose=verbose,
    )
