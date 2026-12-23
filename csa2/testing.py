import torch


def assert_close(name, got, ref, atol=1e-4, rtol=1e-3):
    """Compare two tensors, print the errors, raise if they differ."""
    got, ref = got.float(), ref.float()
    diff = (got - ref).abs()
    ok = torch.allclose(got, ref, atol=atol, rtol=rtol)
    print(f"{name}: max_abs_err={diff.max().item():.3e} mean_abs_err={diff.mean().item():.3e} {'OK' if ok else 'FAIL'}")
    assert ok, f"{name} does not match the reference"
    return diff.max().item()
