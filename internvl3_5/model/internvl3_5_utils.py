"""InternVL3.5 VE-stage helpers.

InternViT is simpler than Qwen3-VL's SigLIP2 encoder:

* Blocks are ``InternVisionEncoderLayer`` — plain pre-norm attention with an
  ``InternAttention`` module. There is no rotary position embedding on the
  vision side (positions come from a learned ``position_embedding`` added at
  the embedding layer), so the saliency side-channel does not need to apply
  rotary rotations before computing Q/K similarities.
* Tokens are batched per-tile: ``hidden_states`` has shape
  ``(num_tiles, 1025, hidden)`` (1024 patches + 1 CLS at position 0). Attention
  is naturally block-diagonal across tiles by virtue of the batch dim; there
  is no ``cu_seqlens`` construction needed.
* There is no DeepStack; the model only reads the last-layer hidden state
  (``select_layer == -1``) and projects via ``pixel_shuffle(0.5) + mlp1``.

The helpers here (``vision_block_token_saliency_internvit``,
``aggregate_pre_ps_saliency``) let :mod:`.internvl3_5_custom` compute per-token
saliency at any block without altering the block's own forward. The
``window_selection`` and ``token_merging`` primitives are reused from
:mod:`qwen.model.qwen2_5_vl_utils` since they are grid-agnostic.
"""
from typing import Tuple

import torch


@anonymous.edu_grad()
def vision_block_token_saliency_internvit(
    block: torch.nn.Module,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    """Per-(pre-PS)-token received-attention saliency from one InternViT block.

    Recomputes Q/K from the block's own normed input using ``block.attn.qkv``
    and runs an *eager* attention purely to read out per-key attention. The
    block's actual forward is left untouched (flash / naive path chosen by the
    stock code), so the model output is numerically identical to the stock
    InternVL3.5.

    Saliency aggregation follows the Qwen2.5-VL path: for each attention map
    ``[heads, q, k]`` we sum over heads then average over queries, giving a
    per-key received-attention score. The CLS token (index 0) is included so
    the returned tensor has shape ``(batch, seq_len)``; callers should strip
    the CLS column before aggregating to post-PS tokens.

    Args:
        block: An ``InternVisionEncoderLayer`` (has ``norm1`` and ``attn``).
        hidden_states: Block input, shape ``(batch=num_tiles, seq_len, hidden)``.

    Returns:
        FloatTensor ``(batch, seq_len)`` of per-token saliency.
    """
    attn = block.attn
    x = block.norm1(hidden_states)  # (B, N, D)
    B, N, D = x.shape
    num_heads = attn.num_heads
    head_dim = D // num_heads

    # qkv: (B, N, 3*D); qk_normalization is a no-op in InternVL3.5 (config sets
    # ``qk_normalization=False``), so we skip the norm branch to keep the
    # saliency computation minimal.
    qkv = attn.qkv(x).reshape(B, N, 3, num_heads, head_dim).permute(2, 0, 3, 1, 4)
    q, k, _ = qkv.unbind(0)  # each (B, heads, N, head_dim)

    if attn.qk_normalization:
        # Match the block's normalization exactly.
        q = attn.q_norm(q.transpose(1, 2).flatten(-2, -1)).view(B, N, num_heads, head_dim).transpose(1, 2)
        k = attn.k_norm(k.transpose(1, 2).flatten(-2, -1)).view(B, N, num_heads, head_dim).transpose(1, 2)

    scores = torch.matmul(q.float() * attn.scale, k.float().transpose(-1, -2))  # (B, heads, N, N)
    probs = scores.softmax(dim=-1)
    # sum over heads, take CLS query (row 0) -> per-key CLS attention (matches LLaVA/Qwen)
    saliency = probs.sum(dim=1)[:, 0, :]  # (B, N)
    return saliency.to(hidden_states.dtype)


def aggregate_pre_ps_saliency(
    saliency: torch.Tensor,
    tile_grid_side: int = 32,
    ps_scale: int = 2,
) -> torch.Tensor:
    """Aggregate pre-PS per-patch saliency to post-PS tokens.

    InternVL3.5 pixel_shuffle merges every ``ps_scale x ps_scale`` block of
    pre-PS patches into one post-PS token. We aggregate saliency by averaging
    over each such block, matching how Qwen2.5-VL aggregates pre-merge
    saliency across the ``spatial_merge_unit``.

    Args:
        saliency: ``(num_tiles, tile_grid_side ** 2)`` post-CLS-strip saliency.
        tile_grid_side: pre-PS grid side (default 32 for 448/14).
        ps_scale: pixel_shuffle scale factor's reciprocal (default 2 for 0.5).

    Returns:
        ``(num_tiles * (tile_grid_side // ps_scale) ** 2,)`` flat saliency
        aligned with the post-PS visual embeddings.
    """
    num_tiles = saliency.shape[0]
    assert saliency.shape[1] == tile_grid_side * tile_grid_side, (
        f"Expected {tile_grid_side ** 2} pre-PS tokens per tile, got {saliency.shape[1]}"
    )
    post_side = tile_grid_side // ps_scale
    # (num_tiles, H, W) -> (num_tiles, H//ps, ps, W//ps, ps) -> mean over the two ps dims
    sal = saliency.view(num_tiles, tile_grid_side, tile_grid_side)
    sal = sal.view(num_tiles, post_side, ps_scale, post_side, ps_scale).mean(dim=(2, 4))
    return sal.reshape(num_tiles * post_side * post_side)


def make_grid_thw(num_tiles: int, post_side: int = 16) -> torch.Tensor:
    """Fake ``image_grid_thw`` for ``window_selection``.

    ``window_selection`` reads ``image_grid_thw[0, 1] // 2`` and
    ``[0, 2] // 2`` as the post-merge ``(token_h, token_w)``. We stack tiles
    vertically to make a single ``(num_tiles * post_side, post_side)`` grid,
    then multiply back by 2 to match the ``// 2`` inside the function.

    Args:
        num_tiles: Number of dynamic-tile crops passed through the ViT.
        post_side: Post-PS grid side per tile (default 16 for 448 / 14 / 2).

    Returns:
        ``(1, 3)`` int tensor ``[1, 2 * num_tiles * post_side, 2 * post_side]``.
    """
    return torch.tensor(
        [[1, 2 * num_tiles * post_side, 2 * post_side]],
        dtype=torch.long,
    )
