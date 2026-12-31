import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Any, Optional, Tuple, Union, List

try:
    from flash_attn.layers.rotary import apply_rotary_emb  # noqa
except Exception:
    apply_rotary_emb = None  # flash_attn unavailable; only needed for FA2 path

import time

def apply_rotary_pos_emb_vision(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    orig_q_dtype = q.dtype
    orig_k_dtype = k.dtype
    q, k = q.float(), k.float()
    cos, sin = cos.unsqueeze(-2).float(), sin.unsqueeze(-2).float()
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    q_embed = q_embed.to(orig_q_dtype)
    k_embed = k_embed.to(orig_k_dtype)
    return q_embed, k_embed

def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)

def apply_rotary_pos_emb_flashatt(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    cos = cos.chunk(2, dim=-1)[0].contiguous()
    sin = sin.chunk(2, dim=-1)[0].contiguous()
    q_embed = apply_rotary_emb(q.float(), cos.float(), sin.float()).type_as(q)
    k_embed = apply_rotary_emb(k.float(), cos.float(), sin.float()).type_as(k)
    return q_embed, k_embed

def apply_multimodal_rotary_pos_emb(q, k, cos, sin, mrope_section, unsqueeze_dim=1):
    """Applies Rotary Position Embedding with Multimodal Sections to the query and key tensors (https://qwenlm.github.io/blog/qwen2-vl/).

    Explanation:
        Multimodal 3D rotary position embedding is an extension to 1D rotary position embedding. The input embedding
        sequence contains vision (images / videos) embedding and text embedding or just contains text embedding. For
        vision embedding part, we apply rotary position embedding on temporal, height and width dimension separately.
        Here we split the channel dimension to 3 chunks for the temporal, height and width rotary position embedding.
        For text embedding part, we just apply 1D rotary position embedding. The three rotary position index (temporal,
        height and width) of text embedding is always the same, so the text embedding rotary position embedding has no
        difference with modern LLMs.

    Args:
        q (`torch.Tensor`): The query tensor.
        k (`torch.Tensor`): The key tensor.
        cos (`torch.Tensor`): The cosine part of the rotary embedding.
        sin (`torch.Tensor`): The sine part of the rotary embedding.
        position_ids (`torch.Tensor`):
            The position indices of the tokens corresponding to the query and key tensors. For example, this can be
            used to pass offsetted position ids when working with a KV-cache.
        mrope_section(`List(int)`):
            Multimodal rope section is for channel dimension of temporal, height and width in rope calculation.
        unsqueeze_dim (`int`, *optional*, defaults to 1):
            The 'unsqueeze_dim' argument specifies the dimension along which to unsqueeze cos[position_ids] and
            sin[position_ids] so that they can be properly broadcasted to the dimensions of q and k. For example, note
            that cos[position_ids] and sin[position_ids] have the shape [batch_size, seq_len, head_dim]. Then, if q and
            k have the shape [batch_size, heads, seq_len, head_dim], then setting unsqueeze_dim=1 makes
            cos[position_ids] and sin[position_ids] broadcastable to the shapes of q and k. Similarly, if q and k have
            the shape [batch_size, seq_len, heads, head_dim], then set unsqueeze_dim=2.
    Returns:
        `tuple(torch.Tensor)` comprising of the query and key tensors rotated using the Rotary Position Embedding.
    """
    mrope_section = mrope_section * 2
    cos = torch.cat([m[i % 3] for i, m in enumerate(cos.split(mrope_section, dim=-1))], dim=-1).unsqueeze(
        unsqueeze_dim
    )
    sin = torch.cat([m[i % 3] for i, m in enumerate(sin.split(mrope_section, dim=-1))], dim=-1).unsqueeze(
        unsqueeze_dim
    )
    
    cos = cos.to(q.device)
    sin = sin.to(q.device)

    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed

def token_merging(image_embeds, keep_indices, scaling=1):
    """
    Merges non-retained tokens with their nearest retained tokens based on cosine similarity.

    Args:
        image_embeds (Tensor): Tensor of shape (N, D) where N is the number of tokens, and D is the feature dimension.
        keep_indices (Tensor): Tensor of shape (T, ), where T is the number of retained tokens.

    Returns:
        merged_features (Tensor): Tensor of shape (T, D) where T is the number of retained tokens
                                and D is the feature dimension. The merged features are
                                the average of the retained token and the non-retained tokens.
    """
    N, D = image_embeds.shape
    T = len(keep_indices)
    
    keep_index_mask = torch.zeros(N, dtype=torch.bool, device=image_embeds.device)
    keep_index_mask[keep_indices] = True
    
    retained_tokens = image_embeds[keep_index_mask, :] # [T, D]
    non_retained_tokens = image_embeds[~keep_index_mask, :] # [N - T, D]
    # print(retained_tokens.shape, non_retained_tokens.shape)
    
    # ================= OLD (报错的代码) =================
# cosine_sim = F.cosine_similarity(non_retained_tokens.unsqueeze(1), retained_tokens.unsqueeze(0), dim=2)

    # ================= NEW (优化后的代码) =================
    # 1. 先对最后维度做归一化
    non_retained_norm = F.normalize(non_retained_tokens, p=2, dim=-1)
    retained_norm = F.normalize(retained_tokens, p=2, dim=-1)

    # 2. 使用矩阵乘法 (MatMul) 直接算出相似度矩阵
    # 形状变化: (N, D) @ (D, M) -> (N, M)
    cosine_sim = torch.matmul(non_retained_norm, retained_norm.transpose(-2, -1))
    nearest_token_indices = cosine_sim.argmax(dim=1) # [N - T]
    # print(nearest_token_indices)
    
    merged_features = torch.zeros_like(retained_tokens) # [T, D]
    merged_features += retained_tokens * scaling
    
    expanded_indices = nearest_token_indices # [N - T]
    merged_features.scatter_add_(0, expanded_indices.unsqueeze(-1).expand(-1, D), non_retained_tokens)
    
    merge_count = torch.zeros(T, device=image_embeds.device, dtype=torch.int) # [T]
    merge_count.scatter_add_(0, expanded_indices, torch.ones_like(expanded_indices, dtype=merge_count.dtype))
    merged_features /= (scaling + merge_count.unsqueeze(1))
    
    return merged_features

def window_selection(attn_weights, num_keep_tokens, image_grid_thw, window_size=4):
    """
    Selects num_keep_tokens tokens from non-overlapping window_size x window_size windows.

    Content-adaptive budget: each window's token quota is proportional to its summed
    attention (floor + largest-remainder), so denser windows keep more tokens while
    near-empty windows keep fewer. Trailing rows/cols beyond the last full window are
    folded into the last row/column window. Within each window, the highest-attention
    tokens are kept up to its quota.

    Args:
        attn_weights (Tensor): (N,) per-token attention scores.
        num_keep_tokens (int): total number of tokens to keep.
        image_grid_thw (Tensor): (1, 3) grid (t, H_pre, W_pre); post-merge grid is (H_pre//2, W_pre//2).
        window_size (int): square window side length.
    """
    device = attn_weights.device
    token_h = int((image_grid_thw[0, 1] // 2).item())
    token_w = int((image_grid_thw[0, 2] // 2).item())
    assert token_h * token_w == attn_weights.shape[0], \
        "Token count does not match the post-merge grid"

    num_keep_tokens = int(num_keep_tokens)
    num_windows_h = max(1, token_h // window_size)
    num_windows_w = max(1, token_w // window_size)
    num_windows = num_windows_h * num_windows_w

    # Window id per token; trailing rows/cols fold into the last row/column window.
    token_idx = torch.arange(token_h * token_w, device=device)
    row = token_idx // token_w
    col = token_idx % token_w
    wx = (row // window_size).clamp(max=num_windows_h - 1)
    wy = (col // window_size).clamp(max=num_windows_w - 1)
    win_flat = (wx * num_windows_w + wy).long()  # (N,)

    # Adaptive budget proportional to per-window summed attention.
    win_sums = torch.zeros(num_windows, device=device, dtype=torch.float32)
    win_sums.scatter_add_(0, win_flat, attn_weights.float())
    raw = win_sums / win_sums.sum().clamp_min(1e-9) * num_keep_tokens
    budgets = raw.floor().long()
    remainder = int(num_keep_tokens - budgets.sum().item())
    if remainder > 0:
        _, top_idx = torch.topk(raw - budgets.float(), remainder)
        budgets[top_idx] += 1

    # Greedy: highest-attention first, capped by each window's quota.
    sorted_idx = torch.argsort(attn_weights, dim=0, descending=True).tolist()
    win_flat_l = win_flat.tolist()
    budgets_l = budgets.tolist()
    counter = [0] * num_windows
    keep_list, leftover = [], []
    for idx in sorted_idx:
        w = win_flat_l[idx]
        if counter[w] < budgets_l[w]:
            counter[w] += 1
            keep_list.append(idx)
            if len(keep_list) >= num_keep_tokens:
                break
        else:
            leftover.append(idx)
    # Fallback: if some window's quota exceeds its token capacity, fill the
    # deficit with the highest-attention tokens that were rejected.
    if len(keep_list) < num_keep_tokens:
        keep_list.extend(leftover[: num_keep_tokens - len(keep_list)])

    keep_indices = torch.tensor(keep_list, device=device, dtype=torch.int)
    assert keep_indices.shape[0] == num_keep_tokens, \
        f"selected {keep_indices.shape[0]} != requested {num_keep_tokens}"
    return keep_indices
    
    
    
    
    
    
    
