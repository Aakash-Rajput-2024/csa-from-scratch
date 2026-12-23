from pathlib import Path

import pytest
import torch

from csa2.backbone import MiniLM
from csa2.config import MiniCSA2Config
from csa2.engine import generate
from csa2.rope import apply_rope, rope_table
from csa2.testing import assert_close


# every folder in versions/ that has a model.py is tested
IMPLS = sorted(p.parent.name for p in (Path(__file__).parent.parent / "versions").glob("*/model.py"))


def tiny_cfg():
    return MiniCSA2Config(
        n_layers=4, d_model=64, n_heads=4, head_dim=16, rope_dim=8, ffn_dim=128, max_seq_len=256,
        block_size=4, top_k=8, window=8, idx_heads=2, idx_dim=8,
        layer_modes=("swa", "full", "reuse", "reindex"),
    )


@pytest.mark.parametrize("impl", IMPLS)
def test_prefill_plus_decode_equals_full_forward(impl):
    """Cache test: logits from step-by-step decoding must equal logits from one full pass."""
    torch.manual_seed(0)
    cfg = tiny_cfg()
    model = MiniLM(cfg, impl).eval()
    tokens = torch.randint(0, cfg.vocab_size, (2, 40))
    split = 25
    try:
        with torch.no_grad():
            full = model(tokens)
            caches = {}
            parts = [model(tokens[:, :split], 0, caches)]
            for t in range(split, tokens.shape[1]):
                parts.append(model(tokens[:, t : t + 1], t, caches))
    except NotImplementedError:
        pytest.skip(f"{impl} is not written yet")
    assert_close(f"{impl} cache consistency", torch.cat(parts, dim=1), full, atol=1e-4)


def test_generate_reports_timings():
    cfg = tiny_cfg()
    model = MiniLM(cfg, "dense").eval()
    prompt = torch.randint(0, cfg.vocab_size, (1, 16))
    r = generate(model, prompt, 8)
    assert r.tokens.shape == (1, 8)
    assert r.ttft_s > 0 and r.decode_s > 0 and r.tok_per_s > 0


def test_rope_keeps_norm_and_position_zero_is_identity():
    cos, sin = rope_table(8, 64, 10000.0, "cpu")
    x = torch.randn(2, 5, 3, 16)
    pos = torch.arange(5)
    y = apply_rope(x, pos, cos, sin)
    assert_close("rope norm", y.norm(dim=-1), x.norm(dim=-1), atol=1e-5)
    assert_close("rope pos 0", y[:, 0], x[:, 0], atol=1e-6)
    assert_close("rope untouched channels", y[..., :8], x[..., :8], atol=0)


def test_config_rejects_bad_modes():
    with pytest.raises(AssertionError):
        MiniCSA2Config(n_layers=2, layer_modes=("reuse", "full"))
