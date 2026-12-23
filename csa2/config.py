from dataclasses import dataclass

MODES = ("swa", "full", "reindex", "reuse")


@dataclass
class MiniCSA2Config:
    # backbone
    vocab_size: int = 256  # byte-level tokenizer
    n_layers: int = 8
    d_model: int = 512
    n_heads: int = 8
    head_dim: int = 64
    rope_dim: int = 32  # the last rope_dim channels of each head get RoPE
    rope_theta: float = 10000.0
    ffn_dim: int = 1536
    max_seq_len: int = 16384

    # CSA2 attention (all values are mini-model choices, not paper values)
    block_size: int = 4  # m: tokens per compressed entry
    top_k: int = 64  # compressed entries kept per query
    window: int = 32  # sliding-window length
    idx_heads: int = 4  # indexer query heads
    idx_dim: int = 32  # indexer head dim

    # One mode per layer:
    #   swa     = sliding window only
    #   full    = own KV, runs the indexer, picks fresh top-k
    #   reindex = reuses KV and indexer K of an earlier layer, picks fresh top-k
    #   reuse   = reuses KV and top-k indices of an earlier layer
    layer_modes: tuple = ("swa", "full", "reuse", "reuse", "reindex", "reuse", "reuse", "reuse")

    def __post_init__(self):
        assert len(self.layer_modes) == self.n_layers, "need one mode per layer"
        assert all(m in MODES for m in self.layer_modes), f"modes must be in {MODES}"
        assert self.rope_dim <= self.head_dim and self.rope_dim % 2 == 0
        csa = [m for m in self.layer_modes if m != "swa"]
        assert not csa or csa[0] == "full", "first CSA2 layer must be 'full'"
