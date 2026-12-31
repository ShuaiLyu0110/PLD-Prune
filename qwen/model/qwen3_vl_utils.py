"""Qwen3-VL-specific VE-stage helpers.

Qwen3-VL differs from Qwen2.5-VL in two ways that matter for VE-stage token
pruning:

1. **DeepStack.** The SigLIP2 vision encoder injects several extra sets of
   multi-level features (``deepstack_visual_indexes``, default ``[8, 16, 24]``)
   back into the *visual token positions* at the first decoder layers. When we
   prune / merge visual tokens we must apply the **same** keep-set and merge
   assignment to the main visual embeds *and* every DeepStack feature set, or
   the residual add ``hidden[visual_pos] += deepstack[i]`` will shape-mismatch.

2. **Attention not exposed.** The vision blocks discard their attention
   weights. The saliency side-channel is computed in :mod:`qwen3_vl_custom`
   directly from a block's normed input; this module only hosts the helpers
   that operate on the resulting features.

The window-CLS local scan (``window_selection``) and the cosine token-merge
(``token_merging``) are reused unchanged from :mod:`qwen.model.qwen2_5_vl_utils`
since Qwen3-VL keeps ``spatial_merge_size = 2`` (post-merge grid ``H/2 x W/2``).
"""
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F


@anonymous.edu_grad()
def vision_block_token_saliency(
    block: torch.nn.Module,
    hidden_states: torch.Tensor,
    cu_seqlens: torch.Tensor,
    position_embeddings: Tuple[torch.Tensor, torch.Tensor],
    apply_rotary_pos_emb_vision,
) -> torch.Tensor:
    """Per-(pre-merge)-token received-attention saliency from one ViT block.

    Computed as a side-channel: it re-derives Q/K from the block's normed input
    using the block's own ``qkv`` weights and runs an *eager* attention purely
    to read out how much attention each key token receives. The block's actual
    forward pass is left untouched (flash/sdpa), so the model output is
    numerically identical to the stock model.

    Saliency aggregation matches the Qwen2.5-VL path: for each attention map
    ``[heads, q, k]`` we sum over heads then average over queries, giving a
    per-key score. Attention is restricted to each image's own token span via
    ``cu_seqlens`` (block-diagonal), so tokens never receive credit across
    images.

    Args:
        block: A ``Qwen3VLVisionBlock`` (has ``norm1`` and ``attn``).
        hidden_states: Block input, shape ``(seq_len, hidden)``.
        cu_seqlens: Cumulative sequence lengths, shape ``(num_images + 1,)``.
        position_embeddings: ``(cos, sin)`` rotary tables for the full sequence.
        apply_rotary_pos_emb_vision: Rotary application fn (passed in to avoid a
            hard import cycle with the modeling module).

    Returns:
        FloatTensor of shape ``(seq_len,)`` with per-pre-merge-token saliency.
    """
    attn = block.attn
    x = block.norm1(hidden_states)
    seq_length = x.shape[0]

    qkv = attn.qkv(x).reshape(seq_length, 3, attn.num_heads, -1).permute(1, 0, 2, 3)
    query_states, key_states, _ = qkv.unbind(0)              # each (seq, heads, head_dim)

    cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb_vision(query_states, key_states, cos, sin)

    query_states = query_states.transpose(0, 1)              # (heads, seq, head_dim)
    key_states = key_states.transpose(0, 1)

    saliency = torch.zeros(seq_length, device=hidden_states.device, dtype=torch.float32)
    lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
    start = 0
    for length in lengths:
        if length <= 0:
            continue
        sl = slice(start, start + length)
        q = query_states[:, sl].float()                      # (heads, L, head_dim)
        k = key_states[:, sl].float()
        scores = torch.matmul(q, k.transpose(-1, -2)) * attn.scaling   # (heads, L, L)
        probs = scores.softmax(dim=-1)
        # sum over heads, mean over queries -> received attention per key token
        saliency[sl] = probs.sum(dim=0).mean(dim=0)
        start += length

    return saliency


@anonymous.edu_grad()
def token_merging_shared(
    main_embeds: torch.Tensor,
    keep_indices: torch.Tensor,
    extra_embeds_list: Optional[List[torch.Tensor]] = None,
    scaling: float = 1.0,
) -> Tuple[torch.Tensor, Optional[List[torch.Tensor]]]:
    """Cosine-NN token merge with a shared assignment for DeepStack features.

    The non-kept tokens are assigned to their cosine-nearest kept token using
    the **main** visual embeddings, and the resulting averaging is applied to
    the main embeds *and* every tensor in ``extra_embeds_list`` (the DeepStack
    feature sets) with the identical assignment. This keeps the main tokens and
    all DeepStack tokens row-aligned after pruning.

    Kept tokens are returned in ascending original-index order (boolean-mask
    order), matching ``masked_scatter`` placement downstream; pass a sorted
    ``keep_indices`` so the row order is deterministic.

    Args:
        main_embeds: ``(N, D)`` projected visual tokens (LLM space).
        keep_indices: ``(T,)`` indices of tokens to keep (sorted ascending).
        extra_embeds_list: Optional list of ``(N, D)`` DeepStack feature sets.
        scaling: Weight of the kept token relative to merged-in neighbours.

    Returns:
        ``(merged_main, merged_extras)`` where ``merged_main`` is ``(T, D)`` and
        ``merged_extras`` is a list of ``(T, D)`` (or ``None``).
    """
    N, _ = main_embeds.shape
    T = int(keep_indices.numel())

    keep_mask = torch.zeros(N, dtype=torch.bool, device=main_embeds.device)
    keep_mask[keep_indices] = True

    retained = main_embeds[keep_mask]                        # (T, D)
    non_retained = main_embeds[~keep_mask]                   # (N - T, D)

    # Nearest kept token for each dropped token, by cosine similarity on main.
    retained_norm = F.normalize(retained.float(), p=2, dim=-1)
    non_retained_norm = F.normalize(non_retained.float(), p=2, dim=-1)
    nn_idx = torch.matmul(non_retained_norm, retained_norm.transpose(-2, -1)).argmax(dim=1)  # (N - T,)

    merge_count = torch.zeros(T, device=main_embeds.device, dtype=torch.float32)
    merge_count.scatter_add_(0, nn_idx, torch.ones_like(nn_idx, dtype=torch.float32))
    denom = (scaling + merge_count).unsqueeze(1)

    def _apply(emb: torch.Tensor) -> torch.Tensor:
        ret = emb[keep_mask]
        nonret = emb[~keep_mask]
        merged = ret * scaling
        merged = merged.index_add(0, nn_idx, nonret.to(merged.dtype))
        return merged / denom.to(merged.dtype)

    merged_main = _apply(main_embeds)
    merged_extras = [_apply(e) for e in extra_embeds_list] if extra_embeds_list else None
    return merged_main, merged_extras
