# CSA2 notes (for coding)

Written in simple English. Each sentence has one idea.
Tags: **[paper]** = the paper says it. **[choice]** = the paper is silent, or the mini model needs it. We chose it. Change it if you want, and write the change in the design log of README.md.

## 1. What CSA2 does

A normal attention layer lets each query read all earlier tokens. That cost grows with the length of the text.
CSA2 lets each query read only a fixed number of things:
- the `k` best compressed entries, and
- the last `W` tokens (the window).

A compressed entry is one summary vector for `m` tokens.
A small indexer picks the `k` best entries for each query.
So the cost for one query is `k + W` reads. It does not grow with the text.

## 2. Symbols and mini-model values

| Symbol | Meaning | Mini value |
| --- | --- | --- |
| B | batch size | any |
| T | tokens in this call (prefill: prompt length, decode: 1) | any |
| P | `start_pos`: tokens before this call | any |
| S | P + T: tokens after this call | any |
| d | model width | 512 |
| H | query heads | 8 |
| c | head size (and size of one KV entry) | 64 |
| r | RoPE channels (the last r channels of c) | 32 |
| m | block size: tokens per compressed entry | 4 |
| nb | completed blocks after this call = S // m | S // 4 |
| k | entries kept per query | 64 |
| W | window length | 32 |
| Hi | indexer heads | 4 |
| ci | indexer head size | 32 |

All mini values are **[choice]**. The paper values are much larger.

## 3. Data flow of one layer (mode `full`)

```
x [B,T,d]
 |-- Wq ----------------------> q        [B,T,H,c]   + RoPE
 |-- Wkw ---------------------> win_kv   [B,T,c]     + RoPE  -> window cache
 |-- Wc, Wz ------------------> C, Z     [B,T,c]
 |       (join with pending tokens, cut into blocks of m)
 |       compress ------------> comp     [B,nb,c]            -> shared state
 |       Wik -----------------> ik       [B,nb,ci]           -> shared state
 |-- Wiq, Ww -----------------> q_I [B,T,Hi,ci],  w [B,T,Hi]
 |       score = sum_h  w * relu(q_I . ik)          [B,T,nb]
 |       mask, top-k ---------> idx      [B,T,k]             -> shared state
 |
 |  gather comp[idx]  [B,T,k,c]   gather window  [B,T,W,c]
 |  join both on the key axis     keys [B,T,k+W,c]
 |  softmax(q . keys / sqrt(c)) . keys  --> o [B,T,H,c]
 |-- Wo ----------------------> y        [B,T,d]
```

## 4. Parameters of each mode

PyTorch `Linear(a -> b)` has a weight of shape `[b, a]`.

| Parameter | swa | full | reindex | reuse |
| --- | --- | --- | --- | --- |
| Wq: Linear(d -> H*c) | yes | yes | yes | yes |
| Wkw: Linear(d -> c), window KV | yes | yes | yes | yes |
| Wo: Linear(H*c -> d) | yes | yes | yes | yes |
| Wc: Linear(d -> c), compress values | no | yes | no | no |
| Wz: Linear(d -> c), compress weights | no | yes | no | no |
| Bpos: Parameter [m, c], position bias | no | yes | no | no |
| Wik: Linear(c -> ci), indexer keys | no | yes | no | no |
| Wiq: Linear(d -> Hi*ci), indexer query | no | yes | yes | no |
| Ww: Linear(d -> Hi), head weights | no | yes | yes | no |

**[choice]** The paper shares one query latent between the main query and the indexer query. The mini model does not. Wq and Wiq both read x directly.
**[choice]** The paper uses a grouped output projection. The mini model uses one Wo.

## 5. State you keep in `caches`

| Where | Name | Shape | Lives |
| --- | --- | --- | --- |
| `caches[layer_idx]` | `win` | [B, S, c] window KV after RoPE | all calls |
| `caches["shared"]` | `comp` | [B, nb, c] compressed entries, no RoPE | all calls |
| `caches["shared"]` | `ik` | [B, nb, ci] indexer keys | all calls |
| `caches["shared"]` | `pend_c`, `pend_z` | [B, j, c] with j < m: tokens of the unfinished block | all calls |
| `caches["shared"]` | `topk` = (idx, valid) | [B, T, k_eff] and bool [B, T, k_eff] | this call only |

- `comp`, `ik`, `pend_*` are written only by a `full` layer.
- `topk` is written by `full` and `reindex` layers. A `reuse` layer reads it.
- Layers run in order, so a `reuse` layer always reads the latest values.
- `k_eff = min(k, nb)`.
- To save memory later, `win` can keep only the last W rows. Start with all rows.

## 6. The steps, with shapes

Use the same code for prefill and decode. Only T and P change.
Absolute position of token t in this call: `p = P + t`.

### Step A: query and window KV (all modes)
1. `q = Wq(x).view(B,T,H,c)`. Apply RoPE to the last r channels. Positions: P ... P+T-1.
2. `kv = Wkw(x)`: [B,T,c]. Apply RoPE (same positions). Append to `win`.

### Step B: compress (mode `full` only)
1. `C = Wc(x)`, `Z = Wz(x)`: both [B,T,c].
2. Join with `pend_c`, `pend_z`. Length is now L.
3. `nfull = L // m`. Cut the first `nfull*m` rows. Keep the rest as the new `pend_*`.
4. Reshape to `[B,nfull,m,c]`.
5. `weights = softmax(Z_blocks + Bpos, dim=2)` — softmax over the m tokens of one block, for each channel separately.
6. `entry = (weights * C_blocks).sum(dim=2)`: [B,nfull,c].
7. Append `entry` to `comp`. Append `entry @ Wik` to `ik`.

**[paper]** weighted sum with a learned bias. **[paper]** no overlap in CSA2.
**[choice]** the exact form above for CSA2. The V4.1 paper gives no equation. The V4 paper (with overlap) is the model for it.

### Step C: score and select (modes `full` and `reindex`)
1. `q_I = Wiq(x).view(B,T,Hi,ci)`. `w = Ww(x)`: [B,T,Hi].
2. `dots = einsum('bthd,bsd->bths', q_I, ik)`: [B,T,Hi,nb].
3. `score = (w[...,None] * relu(dots)).sum(dim=2)`: [B,T,nb]. **[paper]** No softmax here.
4. Visible entries: entry s is visible to token t only if `s < p // m`. **[paper]**
   Mask the rest with `-inf`. The query cannot see its own block.
5. `idx = score.topk(k_eff, dim=-1).indices`: [B,T,k_eff].
6. `valid = gather(visible, idx)`: bool. An index can point to a masked entry when fewer than k_eff entries are visible. Keep `valid` to mask these later.
7. Save `(idx, valid)` in `shared["topk"]`.
If `nb == 0`, skip steps C and D. Use the window only.

### Step D: gather the compressed entries (modes `full`, `reindex`, `reuse`)
1. `E = comp[idx]`: [B,T,k_eff,c]. Use `torch.gather` or advanced indexing.
2. Apply RoPE to E. Position of entry s: `s*m + (m-1)` (the last token of its block). **[choice]**

### Step E: gather the window (all modes)
1. For query t and slot j in 0 ... W-1: `pos = p - W + 1 + j`.
2. `valid_w = pos >= 0`. Clamp pos to 0 before the gather.
3. `Kw = win[:, pos]`: [B,T,W,c]. The window includes the current token. **[choice]**

### Step F: attention (all modes)
1. `keys = cat([E, Kw], dim=2)`: [B,T,k_eff+W,c]. `valid = cat([valid, valid_w], dim=2)`.
2. `logits = einsum('bthc,btjc->bthj', q, keys) / sqrt(c)`: [B,T,H,J].
3. `logits.masked_fill(~valid[:,:,None,:], -inf)`. Then `softmax(dim=-1)`.
4. Version 1: values are the keys without RoPE. For this, keep `E` and `Kw` before RoPE for the value path. **[choice]**
5. `o = einsum('bthj,btjc->bthc', probs, values)`: [B,T,H,c].
6. `y = Wo(o.reshape(B,T,H*c))`: [B,T,d].

The window always holds the current token, so the softmax never has all `-inf`.

## 7. The four modes

| Mode | Steps | Reads from shared state |
| --- | --- | --- |
| `swa` | A, E, F (window only) | nothing |
| `full` | A, B, C, D, E, F | writes `comp`, `ik`, `topk` |
| `reindex` | A, C, D, E, F | reads `comp`, `ik`. Writes `topk`. |
| `reuse` | A, D, E, F | reads `comp`, `topk` |

Mini model layers: `swa, full, reuse, reuse, reindex, reuse, reuse, reuse`.
A layer writes the keys and values it needs for its own window. Every layer has its own Wq, Wkw and Wo.

## 8. Prefill and decode

| | Prefill | Decode |
| --- | --- | --- |
| T | prompt length | 1 |
| P | 0 | tokens so far |
| Step B | many blocks at once | adds a block only when `S % m == 0` |
| Step C | scores [B,T,nb] | scores [B,1,nb] |

If your code is right, the test `test_prefill_plus_decode_equals_full_forward` passes.

## 9. Upgrades from the paper (do these after version 1 works)

1. RMSNorm on each query head and on the KV entries before attention. **[paper]**
2. A learned sink logit per head. Add `exp(sink)` to the softmax denominator only. **[paper]**
3. Values = keys with RoPE, then inverse RoPE on `o` (rotate by `-p`). **[paper]** Needs an `inverse` option in `csa2/rope.py`.
4. Grouped output projection. **[paper]**
5. The shared query latent between the main query and the indexer query. **[paper]**

Add one upgrade at a time. Run the tests after each one.

## 10. Build order and checks

| # | Build | Check |
| --- | --- | --- |
| 1 | `swa` mode (steps A, E, F) | Copy weights from `versions/dense`: `q_proj` to Wq, `kv_proj` to Wkw, `o_proj` to Wo. Set `W >= S`. Output must equal dense. |
| 2 | Step B | Do one block by hand with m = 2. Compare. |
| 3 | Steps C and D | Set `k >= nb`. Then no entry is dropped. |
| 4 | Whole `full` mode | **Strong test:** m = 1, W = 1, k >= S, and Wc equal to Wkw (copy it). Then the layer must equal dense attention. |
| 5 | `reindex` and `reuse` | Cache test. |
| 6 | Whole model | `test_prefill_plus_decode_equals_full_forward` |

In test 4 with m = 1, one entry is one token, and the softmax over one row is 1. So the entry equals C. The window holds only the current token. The entries cover all earlier tokens. The sum is dense causal attention.

## 11. Why CUDA kernels help (look ahead)

The simple PyTorch version builds big temporary tensors.
For T = 16384, B = 1, fp32:

| Tensor | Size |
| --- | --- |
| `dots` [B,T,Hi,nb] with nb = 4096 | about 1 GB |
| gathered keys [B,T,k+W,c] | about 0.4 GB |

CUDA kernels can avoid these tensors. This is the work of the project:
1. **Kernel 1:** compress (step B). Input `C, Z` in blocks. Output `entry`.
2. **Kernel 2:** score and top-k (step C), without the full `dots` tensor.
3. **Kernel 3:** gather and attend (steps D, E, F), without the gathered keys tensor.
