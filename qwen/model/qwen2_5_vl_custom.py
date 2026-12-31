from dataclasses import dataclass
from typing import List, Optional, Tuple, Union

import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from torch.nn import CrossEntropyLoss
import numpy as np

from transformers.models.qwen2_vl.configuration_qwen2_vl import Qwen2VLConfig
from transformers.models.qwen2_vl.modeling_qwen2_vl import (
    PatchEmbed,
    PatchMerger,
    Qwen2RMSNorm,
    Qwen2VLCausalLMOutputWithPast,
    Qwen2VLForConditionalGeneration,
    Qwen2VLModel,
    Qwen2VLPreTrainedModel,
    VisionAttention,
    VisionRotaryEmbedding,
)
from transformers.modeling_outputs import BaseModelOutputWithPast

from qwen.model.qwen2_5_vl_utils import apply_rotary_pos_emb_vision, rotate_half, token_merging, window_selection, repeat_kv, apply_multimodal_rotary_pos_emb, apply_rotary_pos_emb_flashatt

from flash_attn import flash_attn_func, flash_attn_varlen_func
    
import sys
import time
import os
import json
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn.functional as F

from transformers.cache_utils import Cache, DynamicCache
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.utils import logging

logger = logging.get_logger(__name__)


# ============================================================
# Qwen-side PIO helpers (Saliency-R1 logit decomposition +
# Evidence-Embedded FPS; legacy SB-FPS kept for ablation)
# ============================================================
def _qwen_pio_saliency_logit_decomp(
    pre_hidden_states,
    features,
    attn_weights,
    decoder_layer,
    final_norm,
    lm_head,
    visual_indices,
    tail_window_size=4,
):
    """
    Compute layer-local saliency for visual tokens via Saliency-R1 logit decomposition.

    Args:
        pre_hidden_states: [B, S, d] residual-stream input to the pruning layer (h^{l-1}).
        features:          [B, S, d] residual-stream output of the pruning layer (h^l).
        attn_weights:      [B, num_heads, S, S] attention weights from the pruning layer.
        decoder_layer:     Qwen2_5_VLDecoderLayer module.
        final_norm:        Qwen2RMSNorm of the LM (used for layer-local prediction).
        lm_head:           Unembedding head (Linear) of Qwen2_5_VLForConditionalGeneration.
        visual_indices:    [N_v] visual-token positions in the current sequence.
        tail_window_size:  K_pos for tail-window aggregation.

    Returns:
        saliency: [B, N_v] per-visual-token saliency scores (float32).
    """
    B, S, d = features.shape
    device = features.device
    self_attn = decoder_layer.self_attn
    num_heads = getattr(self_attn, "num_heads", None) or self_attn.config.num_attention_heads
    num_kv_heads = getattr(self_attn, "num_key_value_heads", num_heads)
    head_dim = getattr(self_attn, "head_dim", None) or (d // num_heads)

    K_pos = max(1, min(int(tail_window_size), S))
    N_v = int(visual_indices.shape[0])

    # 1) Recompute V from h^{l-1}: V = v_proj(LN(h^{l-1}))
    h_normed = decoder_layer.input_layernorm(pre_hidden_states)
    v = self_attn.v_proj(h_normed)  # [B, S, num_kv_heads * head_dim]
    v = v.view(B, S, num_kv_heads, head_dim).transpose(1, 2)  # [B, num_kv_heads, S, head_dim]

    # GQA: repeat V to match query-head count (Qwen2.5-VL 7B is 28:4 GQA).
    n_rep = num_heads // num_kv_heads
    if n_rep > 1:
        v = v.unsqueeze(2).expand(B, num_kv_heads, n_rep, S, head_dim).reshape(B, num_heads, S, head_dim)

    # 2) Slice V to visual tokens
    v_visual = v.index_select(2, visual_indices)  # [B, num_heads, N_v, head_dim]

    # 3) Tail-window: last K_pos positions
    tail_idx = torch.arange(S - K_pos, S, device=device)
    attn_tail = attn_weights.index_select(2, tail_idx)  # [B, H, K_pos, S]
    attn_visual = attn_tail.index_select(3, visual_indices)  # [B, H, K_pos, N_v]

    # 4) Pseudo-labels via layer-local prediction head
    H_tail = features.index_select(1, tail_idx)  # [B, K_pos, d]
    H_tail_normed = final_norm(H_tail)
    logits_tail = lm_head(H_tail_normed)  # [B, K_pos, |V|]
    y_hat = logits_tail.argmax(dim=-1)  # [B, K_pos]

    # 5) Pseudo-label embedding row of E_u
    e_y = lm_head.weight.index_select(0, y_hat.reshape(-1)).reshape(B, K_pos, d)

    # 6) Efficient score: avoid materializing [B, K_pos, N_v, d] contributions.
    W_o = self_attn.o_proj.weight  # [d, num_heads * head_dim]
    W_o_per_head = W_o.view(d, num_heads, head_dim)

    work_dtype = v_visual.dtype
    e_y = e_y.to(work_dtype)
    W_o_per_head_w = W_o_per_head.to(work_dtype)
    attn_visual = attn_visual.to(work_dtype)

    # W_o_h_inner[b, i, h, k] = sum_d e_y[b, i, d] * W_o_per_head[d, h, k]
    W_o_h_inner = torch.einsum("bid,dhk->bihk", e_y, W_o_per_head_w)
    # inner_h[b, i, h, p] = <W_o_h_inner[b, i, h], v_visual[b, h, p]>
    inner_h = torch.einsum("bihk,bhpk->bihp", W_o_h_inner, v_visual)
    # score[b, i, p] = sum_h attn_visual[b, h, i, p] * inner_h[b, i, h, p]
    score = torch.einsum("bhip,bihp->bip", attn_visual, inner_h)
    score = F.relu(score)

    # 7) Aggregate over tail-window
    saliency = score.sum(dim=1)  # [B, N_v]
    return saliency.float()


def _qwen_sb_fps_select(saliency, visual_features, K, lam=1.0):
    """
    Saliency-Biased Farthest Point Sampling over visual tokens.

    Distance metric (plan2.md §4.2):
        d'(i, j) = (1 - cos(v_i, v_j)) / (1 + lam * s_j)
    where v_p is the L2-normalized current-layer hidden state of token p and s_j
    is its saliency. High-saliency tokens "cover" a larger neighborhood, so
    nearby low-saliency tokens are unlikely to be picked again. The first center
    is the highest-saliency token; subsequent centers maximize their minimum
    weighted distance to the already-selected set.

    Args:
        saliency:        [B, N_v] saliency scores (assumed non-negative).
        visual_features: [B, N_v, d] hidden-state rows for visual tokens.
        K:               target number of tokens to keep.
        lam:             saliency scaling hyperparameter (default 1.0).

    Returns:
        selected: [B, K] indices into [0, N_v).
    """
    B, N_v, _ = visual_features.shape
    device = saliency.device
    K = int(K)

    if K >= N_v:
        return torch.arange(N_v, device=device, dtype=torch.long).unsqueeze(0).expand(B, -1).contiguous()
    if K <= 0:
        return torch.zeros(B, 0, device=device, dtype=torch.long)

    NEG_INF = torch.finfo(torch.float32).min
    selected_per_batch = []
    for b in range(B):
        s = saliency[b].float()  # [N_v]
        u = F.normalize(visual_features[b].float(), p=2, dim=-1)  # [N_v, d]
        denom = 1.0 + lam * s  # [N_v]; saliency factor of each candidate-as-center

        # ① initial pick: highest-saliency token
        p_star = int(torch.argmax(s).item())
        selected = [p_star]

        # δ_p = d'(p, p*) = (1 - cos(v_p, v_{p*})) / (1 + lam * s_{p*})
        cos_to_center = u @ u[p_star]  # [N_v]
        delta = (1.0 - cos_to_center) / denom[p_star]
        delta[p_star] = NEG_INF

        # ② iterate K-1 times: pick max-δ point, refresh distances
        for _ in range(K - 1):
            p_star = int(torch.argmax(delta).item())
            selected.append(p_star)
            cos_to_center = u @ u[p_star]
            new_d = (1.0 - cos_to_center) / denom[p_star]
            delta = torch.minimum(delta, new_d)
            delta[p_star] = NEG_INF

        selected_per_batch.append(
            torch.tensor(selected, device=device, dtype=torch.long)
        )

    return torch.stack(selected_per_batch, dim=0)


def _qwen_evidence_fps_select(saliency, visual_features, K):
    """
    Evidence-Embedded Space FPS.

    Each anchor is embedded into a task-weighted evidence space:
        z_i = f(s_i) * x_i^vis,    f(s) = 1 + ln(1 + s)
    so that low-saliency anchors keep their original hidden-state direction
    (f(0)=1, no collapse) while high-saliency anchors are amplified along
    that direction. Selection then runs Euclidean FPS in z-space, starting
    from the largest-norm anchor:
        i_1     = argmax_i ||z_i||_2
        i_{t+1} = argmax_{j \notin V_t} min_{i \in V_t} ||z_i - z_j||_2
    The Euclidean distance simultaneously couples task-contribution
    magnitudes (f(s_i), f(s_j)) and layer-l semantic similarity
    <x_i^vis, x_j^vis>, so anchors that are both task-relevant and
    semantically near already-picked ones get suppressed as redundant
    evidence.

    Args:
        saliency:        [B, N_v] non-negative saliency scores.
        visual_features: [B, N_v, d] hidden-state rows for visual tokens.
        K:               target number of tokens to keep.

    Returns:
        selected: [B, K] indices into [0, N_v).
    """
    B, N_v, _ = visual_features.shape
    device = saliency.device
    K = int(K)

    if K >= N_v:
        return torch.arange(N_v, device=device, dtype=torch.long).unsqueeze(0).expand(B, -1).contiguous()
    if K <= 0:
        return torch.zeros(B, 0, device=device, dtype=torch.long)

    NEG_INF = torch.finfo(torch.float32).min
    selected_per_batch = []
    for b in range(B):
        s = saliency[b].float().clamp_min(0.0)         # [N_v]
        x = visual_features[b].float()                  # [N_v, d]

        # Evidence embedding: z_i = (1 + ln(1+s_i)) * x_i^vis
        f = 1.0 + torch.log1p(s)                        # [N_v]; f(0) = 1
        z = f.unsqueeze(-1) * x                         # [N_v, d]

        # Precompute ||z_i||_2^2 once.
        z_norm_sq = (z * z).sum(dim=-1)                 # [N_v]

        # (1) initial center: norm-largest anchor in z-space.
        p_star = int(torch.argmax(z_norm_sq).item())
        selected = [p_star]

        # min_d2[p] = min_{i \in selected} ||z_i - z_p||_2^2
        inner = z @ z[p_star]                           # [N_v]
        min_d2 = (z_norm_sq + z_norm_sq[p_star] - 2.0 * inner).clamp_min(0.0)
        min_d2[p_star] = NEG_INF

        # (2) iterate K-1 times: pick the anchor farthest from selected set.
        for _ in range(K - 1):
            p_star = int(torch.argmax(min_d2).item())
            selected.append(p_star)
            inner = z @ z[p_star]
            new_d2 = (z_norm_sq + z_norm_sq[p_star] - 2.0 * inner).clamp_min(0.0)
            min_d2 = torch.minimum(min_d2, new_d2)
            min_d2[p_star] = NEG_INF

        selected_per_batch.append(
            torch.tensor(selected, device=device, dtype=torch.long)
        )

    return torch.stack(selected_per_batch, dim=0)


def _qwen_saliency_topk_select(saliency, visual_features, K):
    """
    Plain top-K by Saliency-R1 score (no de-redundancy step).

    Drop-in replacement for `_qwen_evidence_fps_select` with the same
    [B, N_v] saliency input and the same `[B, K]` long-tensor output of
    visual-token local indices. `visual_features` is accepted for signature
    compatibility but unused.
    """
    B, N_v = saliency.shape
    device = saliency.device
    K = int(K)

    if K >= N_v:
        return torch.arange(N_v, device=device, dtype=torch.long).unsqueeze(0).expand(B, -1).contiguous()
    if K <= 0:
        return torch.zeros(B, 0, device=device, dtype=torch.long)

    s = saliency.float()
    topk_idx = torch.topk(s, k=K, dim=1).indices
    return torch.sort(topk_idx, dim=1).values.to(torch.long)


# ============================================================
# Qwen-side Stage 1 (Anchor + Bypass-Merge, in-LLM compression)
# ============================================================
def _qwen_stage1_cluster_tokens(H_bypass, n_merge, n_iters=2):
    """
    Cluster bypass tokens into `n_merge` groups via K-means with FPS init.
    Distance is **squared L2 in the original feature space** — matching the
    paper's intra-group hidden-state variance objective
        \\sum_g \\sum_{i\\in G_g} \\| h^{(p)}_i - \\mu^{(p)}_g \\|_2^2.
    Returns merged tokens in the *original* feature space (group means) and
    per-token group assignment.

    Args:
        H_bypass: [D, d] hidden states of bypass tokens.
        n_merge:  target number of merged tokens.
        n_iters:  K-means refinement iterations.

    Returns:
        merged:    [n_merge, d] group-mean features (in original space).
        group_idx: [D] long tensor of group ids in [0, n_merge).
    """
    D, d = H_bypass.shape
    device = H_bypass.device
    out_dtype = H_bypass.dtype

    if n_merge >= D:
        return H_bypass.clone(), torch.arange(D, device=device, dtype=torch.long)
    if n_merge <= 0:
        return (
            H_bypass.mean(dim=0, keepdim=True),
            torch.zeros(D, device=device, dtype=torch.long),
        )

    H_f = H_bypass.float()
    norms_sq = (H_f * H_f).sum(dim=-1)  # [D] — ||h_i||_2^2, reused below.

    # FPS init in ORIGINAL space (squared-Euclidean farthest point).
    # First pick = largest-norm token (preserved from before for determinism).
    first = int(torch.argmax(norms_sq).item())
    sel_idx = torch.empty(n_merge, dtype=torch.long, device=device)
    sel_idx[0] = first
    diff = H_f - H_f[first]
    min_d = (diff * diff).sum(dim=-1)  # squared-Euclidean dist to first center
    min_d[first] = -1.0
    for k in range(1, n_merge):
        nxt = int(torch.argmax(min_d).item())
        sel_idx[k] = nxt
        diff = H_f - H_f[nxt]
        new_d = (diff * diff).sum(dim=-1)
        min_d = torch.minimum(min_d, new_d)
        min_d[nxt] = -1.0
    centroids = H_f[sel_idx].clone()  # [n_merge, d] in ORIGINAL space

    for _ in range(max(0, n_iters)):
        # Assignment by argmin ||h_i - μ_g||^2.
        # Expand only the cheap part: ||μ||^2 - 2·h·μᵀ (||h||^2 is row-constant).
        c_norms_sq = (centroids * centroids).sum(dim=-1)               # [n_merge]
        score = c_norms_sq.unsqueeze(0) - 2.0 * (H_f @ centroids.T)    # [D, n_merge]
        group_idx = score.argmin(dim=1)                                # [D]
        ohe = F.one_hot(group_idx, num_classes=n_merge).to(H_f.dtype)  # [D, n_merge]
        counts = ohe.sum(dim=0)                                        # [n_merge]
        sums = ohe.T @ H_f                                             # [n_merge, d]
        new_centroids = sums / counts.unsqueeze(-1).clamp_min(1e-6)
        empty = counts == 0
        if empty.any():
            new_centroids[empty] = centroids[empty]
        centroids = new_centroids

    # Final assignment + means in the ORIGINAL feature space (fp32 for portability).
    c_norms_sq = (centroids * centroids).sum(dim=-1)
    score = c_norms_sq.unsqueeze(0) - 2.0 * (H_f @ centroids.T)
    group_idx = score.argmin(dim=1)
    ohe_f = F.one_hot(group_idx, num_classes=n_merge).float()
    counts = ohe_f.sum(dim=0)
    sums = ohe_f.T @ H_f
    merged = (sums / counts.unsqueeze(-1).clamp_min(1.0)).to(out_dtype)
    empty = counts == 0
    if empty.any() and (~empty).any():
        merged[empty] = merged[~empty].mean(dim=0, keepdim=True)
    return merged, group_idx


@dataclass
class Qwen2_5_VLCausalLMOutputWithPast(Qwen2VLCausalLMOutputWithPast):
    pass

class Qwen2_5_VLForConditionalGeneration_X(Qwen2VLForConditionalGeneration):
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        pixel_values: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.FloatTensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        video_grid_thw: Optional[torch.LongTensor] = None,
        rope_deltas: Optional[torch.LongTensor] = None,
        cache_position: Optional[torch.LongTensor] = None,
        second_per_grid_ts: Optional[torch.Tensor] = None,
    ) -> Union[Tuple, Qwen2_5_VLCausalLMOutputWithPast]:
        r"""
            labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
                Labels for computing the masked language modeling loss. Indices should either be in `[0, ...,
                config.vocab_size]` or -100 (see `input_ids` docstring). Tokens with indices set to `-100` are ignored
                (masked), the loss is only computed for the tokens with labels in `[0, ..., config.vocab_size]`.

        Returns:

        Example:

        ```python
        >>> from PIL import Image
        >>> import requests
        >>> from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        >>> model = Qwen2_5_VLForConditionalGeneration.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")
        >>> processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")

        >>> messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": "What is shown in this image?"},
                ],
            },
        ]
        >>> url = "https://www.ilankelman.org/stopsigns/australia.jpg"
        >>> image = Image.open(requests.get(url, stream=True).raw)

        >>> text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        >>> inputs = processor(text=[text], images=[image], vision_infos=[vision_infos])

        >>> # Generate
        >>> generate_ids = model.generate(inputs.input_ids, max_length=30)
        >>> tokenizer.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        "The image shows a street scene with a red stop sign in the foreground. In the background, there is a large red gate with Chinese characters ..."
        ```"""

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        

        # RoPE for pre-fill stage
        if position_ids is None and (attention_mask is None or attention_mask.ndim == 2):
            if (
                (cache_position is not None and cache_position[0] == 0)
                or self.rope_deltas is None
                or (past_key_values is None or past_key_values.get_seq_length() == 0)
            ):
                position_ids, rope_deltas = self.get_rope_index(
                    input_ids,
                    image_grid_thw,
                    video_grid_thw,
                    second_per_grid_ts,
                    attention_mask,
                )
                self.rope_deltas = rope_deltas
            else:
                pass

        if inputs_embeds is None:
            if pixel_values is not None:
                pixel_values = pixel_values.type(self.visual.dtype)
                image_embeds, attn_weights_local, attn_weights_global = self.visual(pixel_values, grid_thw=image_grid_thw)
                n_image_tokens = (input_ids == self.config.image_token_id).sum().item()
                n_image_features = image_embeds.shape[0] # [n, 3584]
                if n_image_tokens != n_image_features:
                    raise ValueError(
                        f"Image features and image tokens do not match: tokens: {n_image_tokens}, features {n_image_features}"
                    )

                mask = (input_ids == self.config.image_token_id)
                # print(n_image_tokens)

                # print(position_ids.shape)
                # print("x1:", position_ids[0,0,:])
                # print("x2:", position_ids[1,0,:])
                # print("x3:", position_ids[2,0,:])

                self.model.keep_indices = None
                self.model.image_grid_thw = image_grid_thw
                visual_token_ratio = self.image_token_ratio
                if visual_token_ratio != 1:
                    indices = torch.nonzero(mask)

                    if getattr(self, "use_spatial_anchor", False):
                        # ---- VE-stage spatial anchor + local-evidence closure ----
                        # Qwen's visual encoder spatially merges 2x2 patches, so
                        # the post-merger grid is (T, H/2, W/2). For images T=1.
                        from qwen.model.spatial_anchor_qwen import spatial_anchor_aggregate_qwen
                        _, H_pre, W_pre = image_grid_thw[0].tolist()
                        h_post, w_post = H_pre // 2, W_pre // 2
                        assert image_embeds.shape[0] == h_post * w_post, \
                            f"Token/grid mismatch: {image_embeds.shape[0]} vs {h_post*w_post}"

                        radius_ratio = getattr(self, "locality_radius_ratio", 0.8)
                        # attn from the last full-attn block is used as the saliency
                        aggregated, keep_indices = spatial_anchor_aggregate_qwen(
                            image_embeds=image_embeds,
                            saliency=attn_weights_global,
                            h_post=h_post,
                            w_post=w_post,
                            keep_ratio=visual_token_ratio,
                            locality_radius_ratio=radius_ratio,
                        )
                        # In-sequence replacement below drops the non-kept positions,
                        # so we only need to keep the aggregated tokens (one per kept slot).
                        image_embeds = aggregated
                    else:
                        # VScan-style local + global scan with D(F) feature-coverage-gap
                        # global scoring (mirrors LLaVA encode_images).
                        global_scoring = getattr(self, "global_scoring", "spatial")  # spatial|feat|siglip|siglip_cov
                        global_only = getattr(self, "global_only", False)
                        num_keep_tokens = int(visual_token_ratio * n_image_tokens)

                        # External SigLIP question-relevance prior (set per-sample by
                        # the eval loader as a 1-D (N,) map over the post-merge grid).
                        question_rel = getattr(self, "_question_relevance", None)
                        siglip_weight = float(getattr(self, "siglip_weight", 1.0))
                        has_rel = question_rel is not None and question_rel.numel() == n_image_tokens
                        if has_rel:
                            question_rel = question_rel.to(image_embeds.device).float()
                        pure_siglip = (global_scoring == "siglip") and has_rel
                        cov_siglip = (global_scoring == "siglip_cov") and has_rel
                        _siglip_mode = global_scoring in ("siglip", "siglip_cov")
                        rel_mod = (1.0 + siglip_weight * question_rel) if (has_rel and not _siglip_mode) else None

                        if global_only:
                            # Skip local scan; full budget to global scoring.
                            if pure_siglip:
                                global_score = question_rel.clone()
                            elif cov_siglip:
                                feat_norm = F.normalize(image_embeds.float(), dim=-1)
                                seed_idx = question_rel.argmax().unsqueeze(0)
                                seed_feat = feat_norm[seed_idx]
                                max_cos = (feat_norm @ seed_feat.T).max(dim=-1).values
                                global_score = question_rel * (1.0 - max_cos)
                            else:
                                global_score = attn_weights_global.clone()
                                if global_scoring == "feat":
                                    feat_norm = F.normalize(image_embeds.float(), dim=-1)
                                    seed_idx = attn_weights_global.argmax().unsqueeze(0)
                                    seed_feat = feat_norm[seed_idx]
                                    max_cos = (feat_norm @ seed_feat.T).max(dim=-1).values
                                    global_score = attn_weights_global * (1.0 - max_cos)
                                if rel_mod is not None:
                                    global_score = global_score * rel_mod
                            keep_indices = torch.topk(global_score, num_keep_tokens).indices
                        else:
                            local_budget = num_keep_tokens // 2
                            global_budget = num_keep_tokens - local_budget

                            # Local: adaptive-window top-k on shallow full-attn block attention.
                            keep_indices_local = window_selection(
                                attn_weights_local, local_budget, image_grid_thw, window_size=4
                            )

                            attn_residual = attn_weights_global.clone()
                            attn_residual[keep_indices_local] = 0  # avoid repetition

                            if pure_siglip:
                                # Pure question-alignment; exclude already-picked local tokens.
                                global_score = question_rel.clone()
                                global_score[keep_indices_local] = 0
                            elif cov_siglip:
                                # align x coverage_gap: question-relevant AND non-redundant.
                                feat_norm = F.normalize(image_embeds.float(), dim=-1)
                                local_feat = feat_norm[keep_indices_local]
                                max_cos = (feat_norm @ local_feat.T).max(dim=-1).values
                                global_score = question_rel * (1.0 - max_cos)
                                global_score[keep_indices_local] = 0
                            elif global_scoring == "feat":
                                # D(F): deep saliency x feature coverage gap (1 - max_cos to local set).
                                feat_norm = F.normalize(image_embeds.float(), dim=-1)        # (N, D)
                                local_feat = feat_norm[keep_indices_local]                   # (n_local, D)
                                max_cos = (feat_norm @ local_feat.T).max(dim=-1).values      # (N,)
                                global_score = attn_residual * (1.0 - max_cos)
                            else:
                                # Spatial: deep saliency x min grid-distance to nearest local patch.
                                token_h = int((image_grid_thw[0, 1] // 2).item())
                                token_w = int((image_grid_thw[0, 2] // 2).item())
                                rows = torch.arange(token_h, device=image_embeds.device).repeat_interleave(token_w).float()
                                cols = torch.arange(token_w, device=image_embeds.device).repeat(token_h).float()
                                coords = torch.stack([rows / token_h, cols / token_w], dim=-1)  # (N, 2)
                                local_coords = coords[keep_indices_local]
                                dist_to_local = torch.cdist(
                                    coords.unsqueeze(0), local_coords.unsqueeze(0)
                                ).squeeze(0).min(dim=-1).values                                 # (N,)
                                global_score = attn_residual * dist_to_local

                            # feat/spatial: optional SigLIP reweight (siglip* modes already pure).
                            if rel_mod is not None:
                                global_score = global_score * rel_mod

                            keep_indices_global = torch.topk(global_score, global_budget).indices
                            keep_indices = torch.cat((keep_indices_local, keep_indices_global), dim=0)

                        keep_indices = torch.sort(keep_indices, dim=0)[0]

                        # Directly drop other tokens
                        # image_embeds = image_embeds[keep_indices, :]
                        # Token merging
                        image_embeds = token_merging(image_embeds, keep_indices, scaling=1)
                    self.model.keep_indices = keep_indices
                    
                    # Select the tokens with the lowest attention weights to remove
                    all_indices = torch.arange(n_image_tokens).to(keep_indices.device)
                    remove_indices = all_indices[~torch.isin(all_indices, keep_indices)]
                    indices_to_remove = indices[remove_indices]
                    # indices_to_remove = indices[:num_remove_tokens]
                    remove_mask = torch.ones_like(input_ids, dtype=torch.bool)
                    for index in indices_to_remove:
                        remove_mask[index[0], index[1]] = False
                    input_ids = input_ids[remove_mask].reshape(input_ids.shape[0], -1)
                    # Correctly apply the mask for position ids across all heads
                    position_ids = position_ids[remove_mask.unsqueeze(0).expand(position_ids.shape[0], -1, -1)].reshape(position_ids.shape[0], position_ids.shape[1], -1)

                n_image_tokens_after = (input_ids == self.config.image_token_id).sum().item()
                n_image_features_after = image_embeds.shape[0]
                self.model.n_image_tokens = n_image_tokens_after
                self.model.image_start_index = torch.nonzero(mask)[0, 1]
                if n_image_tokens_after != n_image_features_after:
                    raise ValueError(
                        f"Image features and image tokens do not match after pruning: tokens: {n_image_tokens_after}, features {n_image_features_after}"
                    )
                inputs_embeds = self.model.embed_tokens(input_ids)
                image_mask = (input_ids == self.config.image_token_id).unsqueeze(-1).expand_as(inputs_embeds)
                image_mask = image_mask.to(inputs_embeds.device)
                image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
                inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)
            else:
                inputs_embeds = self.model.embed_tokens(input_ids)
                self.model.n_image_tokens = 0

            if pixel_values_videos is not None:
                pixel_values_videos = pixel_values_videos.type(self.visual.dtype)
                video_embeds, attn_weights = self.visual(pixel_values_videos, grid_thw=video_grid_thw)
                n_video_tokens = (input_ids == self.config.video_token_id).sum().item()
                n_video_features = video_embeds.shape[0]
                if n_video_tokens != n_video_features:
                    raise ValueError(
                        f"Video features and video tokens do not match: tokens: {n_video_tokens}, features {n_video_features}"
                    )

                mask = input_ids == self.config.video_token_id
                mask_unsqueezed = mask.unsqueeze(-1)
                mask_expanded = mask_unsqueezed.expand_as(inputs_embeds)
                video_mask = mask_expanded.to(inputs_embeds.device)

                video_embeds = video_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
                inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)

            if attention_mask is not None:
                attention_mask = attention_mask.to(inputs_embeds.device)

        # if we get 4D attention mask we cannot calculate rope deltas anymore. TODO @raushan fixme
        if position_ids is None and (attention_mask is None or attention_mask.ndim == 2):
            # calculate RoPE index once per generation in the pre-fill stage only
            if (
                (cache_position is not None and cache_position[0] == 0)
                or self.rope_deltas is None
                or (past_key_values is None or past_key_values.get_seq_length() == 0)
            ):
                pass
            # then use the prev pre-calculated rope-deltas to get the correct position ids
            else:
                batch_size, seq_length, _ = inputs_embeds.shape
                delta = (
                    (cache_position[0] + self.rope_deltas).to(inputs_embeds.device)
                    if cache_position is not None
                    else 0
                )
                position_ids = torch.arange(seq_length, device=inputs_embeds.device)
                position_ids = position_ids.view(1, -1).expand(batch_size, -1)
                if cache_position is not None:  # otherwise `deltas` is an int `0`
                    delta = delta.repeat_interleave(batch_size // delta.shape[0], dim=0)
                position_ids = position_ids.add(delta)
                position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)
                
        # ================= [修改位置：打印进入 LLM 前的 Image Token 数] =================
        # self.model.n_image_tokens 在上方的逻辑中（约第483行）已经被更新为
        # 经过 window_selection 和 token_merging 后的最终数量
        
        # =========================================================================

        # PIO: expose lm_head & final norm to the LLM model so layer_prune can compute
        # layer-local pseudo-labels (Saliency-R1 logit decomposition).
        self.model._output_head_for_prune = self.lm_head

        outputs = self.model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            cache_position=cache_position,
        )

        hidden_states = outputs[0]
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            # Upcast to float if we need to compute the loss to avoid potential precision issues
            logits = logits.float()
            # Shift so that tokens < n predict n
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            # Flatten the tokens
            loss_fct = CrossEntropyLoss()
            shift_logits = shift_logits.view(-1, self.config.vocab_size)
            shift_labels = shift_labels.view(-1)
            # Enable model parallelism
            shift_labels = shift_labels.to(shift_logits.device)
            loss = loss_fct(shift_logits, shift_labels)

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return Qwen2_5_VLCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            rope_deltas=self.rope_deltas,
        )
        
class Qwen2_5_VisionPatchEmbed_X(nn.Module):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        target_dtype = self.proj.weight.dtype
        hidden_states = hidden_states.view(
            -1, self.in_channels, self.temporal_patch_size, self.patch_size, self.patch_size
        )
        hidden_states = self.proj(hidden_states.to(dtype=target_dtype)).view(-1, self.embed_dim)
        return hidden_states

class Qwen2_5_VLPreTrainedModel(Qwen2VLPreTrainedModel):
    pass

class Qwen2_5_VisionTransformerPretrainedModel_X(Qwen2_5_VLPreTrainedModel):
    def forward(self, hidden_states: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        """
        Args:
            hidden_states (`torch.Tensor` of shape `(seq_len, hidden_size)`):
                The final hidden states of the model.
            grid_thw (`torch.Tensor` of shape `(num_images_or_videos, 3)`):
                The temporal, height and width of feature shape of each image in LLM.

        Returns:
            `torch.Tensor`: hidden_states.
        """
        hidden_states = self.patch_embed(hidden_states) # [3552, 1176] -> [3552, 1280]
        rotary_pos_emb = self.rot_pos_emb(grid_thw) # [3552, 40]
        window_index, cu_window_seqlens = self.get_window_index(grid_thw)
        cu_window_seqlens = torch.tensor(
            cu_window_seqlens,
            device=hidden_states.device,
            dtype=grid_thw.dtype if torch.jit.is_tracing() else torch.int32,
        )
        cu_window_seqlens = torch.unique_consecutive(cu_window_seqlens)
        
        seq_len, _ = hidden_states.size() # [3552, 1280]
        hidden_states = hidden_states.reshape(seq_len // self.spatial_merge_unit, self.spatial_merge_unit, -1) # [888, 4, 1280]
        hidden_states = hidden_states[window_index, :, :] # [888, 4, 1280]
        hidden_states = hidden_states.reshape(seq_len, -1) # [3552, 1280]
        rotary_pos_emb = rotary_pos_emb.reshape(seq_len // self.spatial_merge_unit, self.spatial_merge_unit, -1)
        rotary_pos_emb = rotary_pos_emb[window_index, :, :]
        rotary_pos_emb = rotary_pos_emb.reshape(seq_len, -1)
        emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
        position_embeddings = (emb.cos(), emb.sin())

        cu_seqlens = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]).cumsum(
            dim=0,
            # Select dtype based on the following factors:
            #  - FA2 requires that cu_seqlens_q must have dtype int32
            #  - torch.onnx.export requires that cu_seqlens_q must have same dtype as grid_thw
            # See https://github.com/huggingface/transformers/pull/34852 for more information
            dtype=grid_thw.dtype if torch.jit.is_tracing() else torch.int32,
        )
        cu_seqlens = F.pad(cu_seqlens, (1, 0), value=0)

        self.gradient_checkpointing = False
        
        # We select a full attention layer here to get the attention weights
        attn_weights_all = []
        # selected_layer = 22
        num_blocks = len(self.blocks)
        selected_layer_local = self.fullatt_block_indexes[0]
        selected_layer_global = num_blocks - 1
        # print(self.fullatt_block_indexes) # [7, 15, 23, 31]
        for layer_num, blk in enumerate(self.blocks):
            if layer_num in self.fullatt_block_indexes:
                cu_seqlens_now = cu_seqlens
            else:
                cu_seqlens_now = cu_window_seqlens
            if self.gradient_checkpointing and self.training:
                hidden_states = self._gradient_checkpointing_func(
                    blk.__call__, hidden_states, cu_seqlens_now, None, position_embeddings
                )
            else:
                if layer_num == selected_layer_local:
                    hidden_states, attn_weights_local = blk(hidden_states, cu_seqlens=cu_seqlens_now, position_embeddings=position_embeddings, output_attentions=True)
                elif layer_num == selected_layer_global:
                    hidden_states, attn_weights_global = blk(hidden_states, cu_seqlens=cu_seqlens_now, position_embeddings=position_embeddings, output_attentions=True)
                    attn_weights_all.append(attn_weights_global)
                else:
                    hidden_states, _ = blk(hidden_states, cu_seqlens=cu_seqlens_now, position_embeddings=position_embeddings, output_attentions=False)

        # Sum across heads
        attn_weights_local = torch.sum(attn_weights_local, dim=0) # [3552, 3552]
        # Sum across different tokens
        attn_weights_local = torch.mean(attn_weights_local, dim=0) # [3552]
        # Reshape to [-1, 4]
        attn_weights_local = attn_weights_local.view(-1, self.spatial_merge_unit) # [888, 4]
        attn_weights_local = torch.mean(attn_weights_local, dim=1) # [888]
        
        # Sum across heads
        attn_weights_global = torch.sum(attn_weights_global, dim=0) # [3552, 3552]
        # Sum across different tokens
        attn_weights_global = torch.mean(attn_weights_global, dim=0) # [3552]
        # Reshape to [-1, 4]
        attn_weights_global = attn_weights_global.view(-1, self.spatial_merge_unit) # [888, 4]
        attn_weights_global = torch.mean(attn_weights_global, dim=1) # [888]
        
        # Sum across heads
        # attn_weights = torch.sum(attn_weights, dim=1) # [3552, 3552]
        # # Sum across different tokens
        # attn_weights = torch.mean(attn_weights, dim=1) # [3552]
        # # Reshape to [-1, 4]
        # attn_weights = attn_weights.view(attn_weights.shape[0], -1, self.spatial_merge_unit) # [888, 4]
        # attn_weights = torch.mean(attn_weights, dim=2) # [888]
        
        hidden_states = self.merger(hidden_states) # [3552, 1280] -> [888, 3584]
        reverse_indices = torch.argsort(window_index)
        hidden_states = hidden_states[reverse_indices, :] # [888, 3584]
        attn_weights_local = attn_weights_local[reverse_indices] # [888]
        attn_weights_global = attn_weights_global[reverse_indices] # [888]
        return hidden_states, attn_weights_local, attn_weights_global
    
class Qwen2_5_VLVisionBlock_X(nn.Module):
    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        rotary_pos_emb: Optional[torch.Tensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        output_attentions: Optional[bool] = None,
    ) -> torch.Tensor:
        
        attn_output, attn_weights = self.attn(
            self.norm1(hidden_states),
            cu_seqlens=cu_seqlens,
            rotary_pos_emb=rotary_pos_emb,
            position_embeddings=position_embeddings,
            output_attentions=output_attentions,
        )
        hidden_states = hidden_states + attn_output
        hidden_states = hidden_states + self.mlp(self.norm2(hidden_states))
        return hidden_states, attn_weights

class Qwen2_5_VLVisionFlashAttention2_X(nn.Module):
    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        rotary_pos_emb: Optional[torch.Tensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        output_attentions: Optional[bool] = None,
    ) -> torch.Tensor:
        seq_length = hidden_states.shape[0]
        q, k, v = self.qkv(hidden_states).reshape(seq_length, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        if position_embeddings is None:
            logger.warning_once(
                "The attention layers in this model are transitioning from computing the RoPE embeddings internally "
                "through `rotary_pos_emb` (2D tensor of RoPE theta values), to using externally computed "
                "`position_embeddings` (Tuple of tensors, containing cos and sin). In v4.54 `rotary_pos_emb` will be "
                "removed and `position_embeddings` will be mandatory."
            )
            emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
            cos = emb.cos()
            sin = emb.sin()
        else:
            cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb_flashatt(q.unsqueeze(0), k.unsqueeze(0), cos, sin)
        q = q.squeeze(0)
        k = k.squeeze(0)

        max_seqlen = (cu_seqlens[1:] - cu_seqlens[:-1]).max().item()
        attn_output = flash_attn_varlen_func(q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen).reshape(
            seq_length, -1
        )
        attn_output = self.proj(attn_output)
        
        attn_weights = None
        if output_attentions:
            q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)
            q = q.transpose(0, 1)
            k = k.transpose(0, 1)
            v = v.transpose(0, 1)
            attention_mask_X = torch.full(
                [1, seq_length, seq_length], torch.finfo(q.dtype).min, device=q.device, dtype=q.dtype
            )
            for i in range(1, len(cu_seqlens)):
                attention_mask_X[..., cu_seqlens[i - 1] : cu_seqlens[i], cu_seqlens[i - 1] : cu_seqlens[i]] = 0
            head_dim = q.size(-1)
            attn_weights = torch.matmul(q, k.transpose(1, 2)) / math.sqrt(head_dim)
            attn_weights = attn_weights + attention_mask_X
            attn_weights = torch.nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(q.dtype)
        return attn_output, attn_weights

class Qwen2_5_VLVisionSdpaAttention_X(nn.Module):
    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        rotary_pos_emb: Optional[torch.Tensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        output_attentions: Optional[bool] = None,
    ) -> torch.Tensor:
        seq_length = hidden_states.shape[0]
        q, k, v = self.qkv(hidden_states).reshape(seq_length, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        if position_embeddings is None:
            logger.warning_once(
                "The attention layers in this model are transitioning from computing the RoPE embeddings internally "
                "through `rotary_pos_emb` (2D tensor of RoPE theta values), to using externally computed "
                "`position_embeddings` (Tuple of tensors, containing cos and sin). In v4.54 `rotary_pos_emb` will be "
                "removed and `position_embeddings` will be mandatory."
            )
            emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
            cos = emb.cos()
            sin = emb.sin()
        else:
            cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)
        
        # print(cu_seqlens) # [0, 64, 128, ...]
        attention_mask = torch.zeros([1, seq_length, seq_length], device=q.device, dtype=torch.bool)
        for i in range(1, len(cu_seqlens)):
            attention_mask[..., cu_seqlens[i - 1] : cu_seqlens[i], cu_seqlens[i - 1] : cu_seqlens[i]] = True
        q = q.transpose(0, 1)
        k = k.transpose(0, 1)
        v = v.transpose(0, 1)
        
        # Calculate attention weights (reference: Qwen2_5_VLVisionAttention)
        attn_weights = None
        if output_attentions:
            attention_mask_X = torch.full(
                [1, seq_length, seq_length], torch.finfo(q.dtype).min, device=q.device, dtype=q.dtype
            )
            for i in range(1, len(cu_seqlens)):
                attention_mask_X[..., cu_seqlens[i - 1] : cu_seqlens[i], cu_seqlens[i - 1] : cu_seqlens[i]] = 0
            head_dim = q.size(-1)
            attn_weights = torch.matmul(q, k.transpose(1, 2)) / math.sqrt(head_dim)
            attn_weights = attn_weights + attention_mask_X
            attn_weights = torch.nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(q.dtype)

        attn_output = F.scaled_dot_product_attention(
            q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), attention_mask, dropout_p=0.0
        )
        attn_output = attn_output.squeeze(0).transpose(0, 1)
        attn_output = attn_output.reshape(seq_length, -1)
        attn_output = self.proj(attn_output)
        return attn_output, attn_weights
    


class Qwen2_5_VLModel_X(Qwen2_5_VLPreTrainedModel):
    """
    Qwen2.5-VL decoder model with:
      - in-LLM visual token pruning (prefill only)
      - profiling log (jsonl), aligned with your LlamaModel.forward_x record schema
    """

    def __init__(self, config):
        super().__init__(config)

        # ---- your original init should already define these ----
        # self.embed_tokens, self.layers, self.norm, self.rotary_emb, ...
        # self._update_causal_mask, etc.

        # ---- profiling (align to LlamaModel) ----
        self.profile_enabled = False
        self.profile_path = None
        self.profile_backward_gamma = 2.0

        # cache for "ratio × init_image_tokens"
        self._init_image_tokens_prefill = None

    # =========================
    # Profiling helpers (align to LlamaModel)
    # =========================
    def set_profile(self, enabled: bool, path: str = "profile_qwen.jsonl", backward_gamma: float = 2.0):
        self.profile_enabled = bool(enabled)
        self.profile_path = path
        self.profile_backward_gamma = float(backward_gamma)

    def _f_layer_flops(self, n: int) -> int:
        """Single-layer FLOPs estimate for (self-attn + FFN).  f(n)=4 n d^2 + 2 n^2 d + 2 n d m"""
        d = int(self.config.hidden_size)
        m = int(getattr(self.config, "intermediate_size", d))
        n = int(n)
        return 4 * n * d * d + 2 * n * n * d + 2 * n * d * m

    def _kv_cache_bytes(self, cache_obj) -> int:
        """Best-effort KV cache bytes estimation for Cache/DynamicCache and legacy past_key_values."""
        if cache_obj is None:
            return 0
        total = 0

        # 1) Cache/DynamicCache style
        if hasattr(cache_obj, "key_cache") and hasattr(cache_obj, "value_cache"):
            try:
                for k, v in zip(cache_obj.key_cache, cache_obj.value_cache):
                    if k is not None:
                        total += k.numel() * k.element_size()
                    if v is not None:
                        total += v.numel() * v.element_size()
                return int(total)
            except Exception:
                pass

        # 2) legacy: tuple/list of (k,v) per layer
        if isinstance(cache_obj, (tuple, list)) and len(cache_obj) > 0:
            try:
                if isinstance(cache_obj[0], (tuple, list)) and len(cache_obj[0]) >= 2:
                    for kv in cache_obj:
                        k, v = kv[0], kv[1]
                        if k is not None:
                            total += k.numel() * k.element_size()
                        if v is not None:
                            total += v.numel() * v.element_size()
                    return int(total)
            except Exception:
                pass

        return 0

    def _append_profile_jsonl(self, record: dict):
        if not self.profile_enabled or not self.profile_path:
            return
        try:
            d = os.path.dirname(self.profile_path)
            if d:
                os.makedirs(d, exist_ok=True)
            with open(self.profile_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception as e:
            print(f"[WARN] profile write failed: {e}")

    def _infer_attn_impl_str(self) -> str:
        """Try align to Llama: flash_attention_2 / sdpa / manual"""
        impl = getattr(self.config, "_attn_implementation", None) or getattr(self.config, "attn_implementation", None)
        if impl is None:
            return "manual"
        s = str(impl).lower()
        if "flash" in s:
            return "flash_attention_2"
        if "sdpa" in s:
            return "sdpa"
        return "manual"

    # =========================
    # Forward
    # =========================
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,   # usually 2D (B,S)
        position_ids: Optional[torch.LongTensor] = None, # Qwen uses (3,B,S)
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
    ) -> Union[Tuple, BaseModelOutputWithPast]:

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if self.gradient_checkpointing and self.training:
            if use_cache:
                logger.warning_once(
                    "`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`..."
                )
                use_cache = False

        # generate() may pass None; create cache container
        if use_cache and past_key_values is None and not torch.jit.is_tracing():
            past_key_values = DynamicCache()

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        # cache_position init / re-sync after upstream VE-stage visual pruning.
        # The parent (Qwen2_5_VLForConditionalGeneration_X) may have shrunk
        # inputs_embeds while cache_position from generate() still reflects the
        # pre-pruning length; regenerate it here so it matches inputs_embeds.
        cur_seq_len = inputs_embeds.shape[1]
        if cache_position is None or cache_position.shape[0] != cur_seq_len:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(
                past_seen_tokens, past_seen_tokens + cur_seq_len, device=inputs_embeds.device
            )

        # position_ids init (3,B,S)
        if position_ids is None:
            position_ids = cache_position.view(1, 1, -1).expand(3, inputs_embeds.shape[0], -1)
        elif position_ids.dim() == 2:
            position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)

        # --- maintain a 2D attention mask (B,S) for pruning/loss ---
        # IMPORTANT: VE-stage pruning shrinks inputs_embeds but the upstream mask
        # is still the pre-pruning length. If shapes mismatch, regenerate a clean
        # all-ones 2D mask matching the current sequence length.
        if (
            attention_mask is None
            or not torch.is_tensor(attention_mask)
            or attention_mask.dim() != 2
            or attention_mask.shape[-1] != cur_seq_len
        ):
            attn_2d = torch.ones((inputs_embeds.shape[0], cur_seq_len),
                                dtype=torch.bool, device=inputs_embeds.device)
        else:
            attn_2d = attention_mask.bool()

        # Will any pruning happen in this forward? If so, force eager-style 4D causal
        # mask so that pruning layers can request output_attentions=True without
        # SDPA fast-path interfering.
        _stage1_cfg = self.stage1_is_enabled()
        _stage1_prefill = _stage1_cfg and inputs_embeds.shape[1] > 1
        _will_prune = (
            (
                getattr(self, "layer_list", None) is not None
                and len(self.layer_list) > 0
                and inputs_embeds.shape[1] > 1
            )
            or _stage1_prefill
        )

        # build causal_mask (whatever shape Qwen expects internally)
        causal_mask = self._update_causal_mask(
            attn_2d, inputs_embeds, cache_position, past_key_values,
            output_attentions or _will_prune,
        )

        hidden_states = inputs_embeds

        # rotary embeddings shared
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        # -------- profiling init (prefill only) --------
        # Opt-in: only run profiling when set_profile() was called on this
        # instance. The forward is monkey-patched onto the upstream
        # Qwen2_5_VLModel in eval scripts, which don't attach the profiling
        # helpers — guard via getattr so missing helpers never get called.
        do_profile = bool(getattr(self, "profile_enabled", False))

        seq_lens_in: List[int] = []
        prune_events: List[Dict[str, Any]] = []
        extra_fwd_flops = 0
        extra_bwd_flops = 0
        prefill_ms = None

        if do_profile and hidden_states.is_cuda:
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            _t0 = torch.cuda.Event(enable_timing=True)
            _t1 = torch.cuda.Event(enable_timing=True)
            _t0.record()
        else:
            _t0 = _t1 = None

        # outputs
        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None
        next_decoder_cache = None

        # image token tracking
        cur_image_tokens = int(getattr(self, "n_image_tokens", 0))
        image_token_ratio_list = getattr(self, "image_token_ratio_list", None)

        for layer_idx, decoder_layer in enumerate(self.layers):
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            if do_profile:
                seq_lens_in.append(int(hidden_states.shape[1]))

            rank_layer = layer_idx + 1  # 1-based
            is_prune_layer = (
                getattr(self, "layer_list", None) is not None
                and rank_layer in self.layer_list
                and hidden_states.shape[1] != 1
                and cur_image_tokens > 0
                and image_token_ratio_list is not None
            )
            is_stage1_prune_layer = (
                _stage1_prefill
                and rank_layer == int(self.stage1_layer_x)
                and hidden_states.shape[1] != 1
                and cur_image_tokens > 0
            )
            # Capture h^{l-1} & request attention weights for any pruning layer.
            pre_hidden_states_cur = hidden_states if is_prune_layer else None
            layer_output_attentions = (
                True if (is_prune_layer or is_stage1_prune_layer) else output_attentions
            )

            # forward one decoder layer
            if self.gradient_checkpointing and self.training:
                layer_outputs = self._gradient_checkpointing_func(
                    decoder_layer.__call__,
                    hidden_states,
                    causal_mask,
                    position_ids,
                    past_key_values,
                    layer_output_attentions,
                    use_cache,
                    cache_position,
                    position_embeddings,
                )
            else:
                layer_outputs = decoder_layer(
                    hidden_states,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    past_key_value=past_key_values,
                    output_attentions=layer_output_attentions,
                    use_cache=use_cache,
                    cache_position=cache_position,
                    position_embeddings=position_embeddings,
                )

            hidden_states = layer_outputs[0]

            if use_cache:
                next_decoder_cache = layer_outputs[2 if layer_output_attentions else 1]

            if output_attentions:
                all_self_attns += (layer_outputs[1],)

            # -------- pruning block (prefill only) --------
            if is_prune_layer:
                stage = self.layer_list.index(rank_layer)

                # pick next_image_tokens based on CURRENT (保持你原始实现)
                next_image_tokens = int(image_token_ratio_list[stage] * cur_image_tokens)
                next_image_tokens = max(0, min(int(next_image_tokens), int(cur_image_tokens)))

                if do_profile:
                    _before = int(hidden_states.shape[1])
                    ef = self._f_layer_flops(_before)
                    extra_fwd_flops += int(ef)
                    extra_bwd_flops += int(getattr(self, "profile_backward_gamma", 2.0) * ef)

                cur_attn_weights = layer_outputs[1]

                # IMPORTANT: pass 2D mask (attn_2d), NOT causal_mask
                (
                    position_ids,
                    attn_2d_new,
                    hidden_states,
                    sum_visual,
                    top_rank_index_x,
                ) = self.layer_prune(
                    cur_num=stage,
                    rank_layer=rank_layer,
                    features=hidden_states,
                    pre_hidden_states=pre_hidden_states_cur,
                    decoder_layer=decoder_layer,
                    attn_weights=cur_attn_weights,
                    position_ids=position_ids,
                    attention_mask=attn_2d,
                    position_embeddings=position_embeddings,
                    cur_image_tokens=cur_image_tokens,
                    next_image_tokens=next_image_tokens,
                )

                # update 2D mask reference
                attn_2d = attn_2d_new if attn_2d_new is not None else None

                # ✅ must rebuild cache_position after pruning
                past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
                cache_position = torch.arange(
                    past_seen_tokens, past_seen_tokens + hidden_states.shape[1], device=hidden_states.device
                )

                # ✅ must rebuild causal_mask after pruning (force eager for next prune layers)
                causal_mask = self._update_causal_mask(
                    attn_2d, hidden_states, cache_position, past_key_values,
                    output_attentions or _will_prune,
                )

                # rebuild rotary embeddings after pruning
                position_embeddings = self.rotary_emb(hidden_states, position_ids)

                cur_image_tokens = next_image_tokens

                if do_profile:
                    _after = int(hidden_states.shape[1])
                    prune_events.append(
                        {"layer": int(rank_layer), "stage": int(stage), "seq_before": _before, "seq_after": _after}
                    )

            # -------- Stage 1: compress at layer x (prefill only) --------
            if _stage1_cfg and rank_layer == int(self.stage1_layer_x) and hidden_states.shape[1] != 1:
                cur_attn_weights = layer_outputs[1]
                (
                    position_ids,
                    attn_2d_new,
                    hidden_states,
                    new_cur_image_tokens,
                ) = self.stage1_prune(
                    features=hidden_states,
                    attn_weights=cur_attn_weights,
                    position_ids=position_ids,
                    attn_2d=attn_2d,
                    cur_image_tokens=cur_image_tokens,
                )
                attn_2d = attn_2d_new if attn_2d_new is not None else None

                past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
                cache_position = torch.arange(
                    past_seen_tokens, past_seen_tokens + hidden_states.shape[1], device=hidden_states.device
                )
                causal_mask = self._update_causal_mask(
                    attn_2d, hidden_states, cache_position, past_key_values,
                    output_attentions or _will_prune,
                )
                position_embeddings = self.rotary_emb(hidden_states, position_ids)
                cur_image_tokens = int(new_cur_image_tokens)

            # -------- Stage 1: restore at end of layer y-1 (prefill only) --------
            if _stage1_cfg and rank_layer == int(self.stage1_layer_y) - 1 and hidden_states.shape[1] != 1:
                (
                    position_ids_restored,
                    attn_2d_restored,
                    hidden_states,
                    new_cur_image_tokens,
                ) = self.stage1_restore(hidden_states)
                if position_ids_restored is not None:
                    position_ids = position_ids_restored
                if attn_2d_restored is not None:
                    attn_2d = attn_2d_restored

                past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
                cache_position = torch.arange(
                    past_seen_tokens, past_seen_tokens + hidden_states.shape[1], device=hidden_states.device
                )
                causal_mask = self._update_causal_mask(
                    attn_2d, hidden_states, cache_position, past_key_values,
                    output_attentions or _will_prune,
                )
                position_embeddings = self.rotary_emb(hidden_states, position_ids)
                if new_cur_image_tokens is not None:
                    cur_image_tokens = int(new_cur_image_tokens)

        hidden_states = self.norm(hidden_states)

        # -------- profiling finalize (prefill only) --------
        if do_profile and _t0 is not None:
            _t1.record()
            torch.cuda.synchronize()
            prefill_ms = float(_t0.elapsed_time(_t1))

        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        next_cache = next_decoder_cache if use_cache else None

        # FLOPs estimate baseline vs actual
        flops_baseline = None
        flops_actual = None
        flops_drop_ratio = None
        if do_profile and len(seq_lens_in) > 0:
            L = int(len(seq_lens_in))
            n0 = int(seq_lens_in[0])
            flops_baseline = int(sum(self._f_layer_flops(n0) for _ in range(L)))
            flops_actual = int(sum(self._f_layer_flops(n) for n in seq_lens_in))
            if flops_baseline > 0:
                flops_drop_ratio = float(1.0 - (flops_actual / flops_baseline))

        if do_profile and hidden_states.is_cuda:
            peak_alloc_bytes = int(torch.cuda.max_memory_allocated())
            peak_reserved_bytes = int(torch.cuda.max_memory_reserved())
            try:
                kv_bytes = int(self._kv_cache_bytes(next_cache))
            except Exception:
                kv_bytes = None

            record = {
                "ts": time.time(),
                "mode": "prefill",
                "batch": int(hidden_states.shape[0]),
                "layers": int(len(self.layers)),
                "seq_len_in_per_layer": seq_lens_in,
                "prune_events": prune_events,
                "flops_baseline": flops_baseline,
                "flops_actual": flops_actual,
                "flops_drop_ratio": flops_drop_ratio,
                "extra_fwd_flops_est": int(extra_fwd_flops),
                "extra_bwd_flops_est": int(extra_bwd_flops),
                "prefill_ms": prefill_ms,
                "kv_cache_bytes": kv_bytes,
                "peak_alloc_bytes": peak_alloc_bytes,
                "peak_reserved_bytes": peak_reserved_bytes,
                "attn_impl": self._infer_attn_impl_str(),
                "use_cache": bool(use_cache),
            }
            self._append_profile_jsonl(record)

        if not return_dict:
            return tuple(v for v in [hidden_states, next_cache, all_hidden_states, all_self_attns] if v is not None)

        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=next_cache,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
        )

    # =========================
    # layer_prune (Saliency-R1 logit decomposition + Evidence-Embedded FPS)
    # =========================
    def layer_prune(
        self,
        cur_num,
        rank_layer,
        features,
        pre_hidden_states,
        decoder_layer,
        attn_weights,
        position_ids,
        attention_mask,
        position_embeddings,
        cur_image_tokens,
        next_image_tokens,
    ):
        """
        Training-free PIO pruning for Qwen2.5-VL.

        Returns:
            (position_ids, attn_2d_new, hidden_states, sum_visual, top_rank_index_x)
            attn_2d_new is the (B, S_new) bool mask; the caller rebuilds the 4D causal
            mask via _update_causal_mask. sum_visual / top_rank_index_x are kept for
            backward compatibility with the original signature (returned as None).
        """
        B, S, d = features.shape
        device = features.device

        cur_image_tokens = int(cur_image_tokens)
        next_image_tokens = int(next_image_tokens)

        if next_image_tokens >= cur_image_tokens or cur_image_tokens <= 0:
            return position_ids, attention_mask, features, None, None

        img_start = int(self.image_start_index)
        if img_start < 0 or img_start + cur_image_tokens > S:
            return position_ids, attention_mask, features, None, None

        visual_indices = torch.arange(
            img_start, img_start + cur_image_tokens, device=device, dtype=torch.long
        )

        lm_head = getattr(self, "_output_head_for_prune", None)
        if lm_head is None:
            return position_ids, attention_mask, features, None, None

        keep_mask_full = torch.ones(B, S, dtype=torch.bool, device=device)
        for b in range(B):
            saliency = _qwen_pio_saliency_logit_decomp(
                pre_hidden_states[b:b + 1],
                features[b:b + 1],
                attn_weights[b:b + 1],
                decoder_layer,
                self.norm,
                lm_head,
                visual_indices,
                tail_window_size=4,
            )  # [1, N_v]

            visual_features = features[b:b + 1, img_start:img_start + cur_image_tokens, :]
            # Final-stage de-redundancy = plain top-K by saliency (no FPS).
            kept_local = _qwen_saliency_topk_select(
                saliency,
                visual_features,
                K=next_image_tokens,
            )[0]

            kept_set = set(kept_local.tolist())
            for i in range(cur_image_tokens):
                if i not in kept_set:
                    keep_mask_full[b, img_start + i] = False

        m = keep_mask_full[0]
        keep_idx = torch.nonzero(m, as_tuple=False).squeeze(-1)

        new_features = features.index_select(1, keep_idx)
        new_position_ids = position_ids.index_select(-1, keep_idx)

        if (
            attention_mask is not None
            and torch.is_tensor(attention_mask)
            and attention_mask.dim() == 2
        ):
            new_attn_2d = attention_mask.index_select(-1, keep_idx)
        else:
            new_attn_2d = None

        # Update visible image-token count for downstream stages.
        self.n_image_tokens = next_image_tokens

        return new_position_ids, new_attn_2d, new_features, None, None

    # =========================
    # Stage 1: Anchor + Bypass-Merge (in-LLM compression)
    # =========================
    def stage1_is_enabled(self) -> bool:
        return (
            getattr(self, "stage1_layer_x", None) is not None
            and getattr(self, "stage1_layer_y", None) is not None
            and getattr(self, "stage1_K", None) is not None
            and getattr(self, "stage1_n_merge", None) is not None
            and int(self.stage1_layer_y) > int(self.stage1_layer_x) + 1
        )

    def stage1_prune(
        self,
        features,        # [B, S, d]
        attn_weights,    # [B, H, S, S]
        position_ids,    # (3, B, S) Qwen multimodal RoPE
        attn_2d,         # (B, S) bool
        cur_image_tokens: int,
    ):
        """At end of layer x: T-V attention → top-K anchors; bypass→n_merge merged
        tokens via K-means; save residual. Positions are PRESERVED: anchors and
        text keep their original ids; merged tokens take the per-axis rounded
        mean of cluster members' positions. Stage 1 state is stashed onto self.
        """
        B, S, d = features.shape
        device = features.device

        K = int(self.stage1_K)
        n_merge_cfg = int(self.stage1_n_merge)

        img_start = int(self.image_start_index)
        N_vis = int(cur_image_tokens)
        if img_start < 0 or N_vis <= 0 or img_start + N_vis > S:
            self._stage1_state = None
            return position_ids, attn_2d, features, cur_image_tokens

        K_b = min(K, N_vis)
        if K_b >= N_vis:
            self._stage1_state = None
            return position_ids, attn_2d, features, cur_image_tokens

        # 1) T-V attention — last text token (q = S-1), mean over heads.
        s = attn_weights[0, :, S - 1, img_start:img_start + N_vis].float().mean(dim=0)

        # 2) Top-K anchors + bypass.
        anchor_local = torch.topk(s, k=K_b, dim=0).indices
        anchor_local, _ = torch.sort(anchor_local)
        keep_mask_vis = torch.zeros(N_vis, dtype=torch.bool, device=device)
        keep_mask_vis[anchor_local] = True
        bypass_local = torch.nonzero(~keep_mask_vis, as_tuple=False).squeeze(-1)
        D_count = int(bypass_local.numel())

        # 3) Cluster bypass tokens.
        H_vis = features[0, img_start:img_start + N_vis, :]
        H_bypass = H_vis.index_select(0, bypass_local)
        n_merge_b = max(1, min(n_merge_cfg, D_count))
        merged, group_idx = _qwen_stage1_cluster_tokens(H_bypass, n_merge_b, n_iters=3)
        merged = merged.to(features.dtype)
        residual = (H_bypass - merged.index_select(0, group_idx)).to(features.dtype)

        # 4) Build new feature sequence: [text_pre | anchors | merged | text_post].
        anchor_feats = H_vis.index_select(0, anchor_local)
        new_seq = torch.cat(
            [
                features[0, :img_start, :],
                anchor_feats,
                merged,
                features[0, img_start + N_vis:, :],
            ],
            dim=0,
        ).unsqueeze(0)

        # 5) Build new position_ids (3, B=1, S_comp) — preserve original positions.
        #    Anchors / text keep their original ids; merged token c gets the per-
        #    axis rounded mean of its cluster members' original positions.
        pid_dtype = position_ids.dtype
        text_pre_pos  = position_ids[:, 0, :img_start]                       # (3, p)
        text_post_pos = position_ids[:, 0, img_start + N_vis:]               # (3, S - p - N_vis)
        vis_pos       = position_ids[:, 0, img_start:img_start + N_vis]      # (3, N_vis)
        anchor_pos    = vis_pos.index_select(1, anchor_local)                # (3, K_b)

        bypass_pos = vis_pos.index_select(1, bypass_local).float()           # (3, D)
        ohe = F.one_hot(group_idx, num_classes=n_merge_b).float()            # (D, n_merge_b)
        counts = ohe.sum(dim=0).clamp_min(1.0)                               # (n_merge_b,)
        sums = bypass_pos @ ohe                                              # (3, n_merge_b)
        merged_pos = (sums / counts.unsqueeze(0)).round().to(pid_dtype)      # (3, n_merge_b)

        new_pid_b = torch.cat([text_pre_pos, anchor_pos, merged_pos, text_post_pos], dim=1)
        new_position_ids = new_pid_b.unsqueeze(1)                            # (3, 1, S_comp)

        # 6) Trim 2D mask in lockstep (drop N_vis - K_b - n_merge_b visual rows).
        if attn_2d is not None and torch.is_tensor(attn_2d) and attn_2d.dim() == 2:
            new_attn_2d = torch.cat(
                [
                    attn_2d[:, :img_start + K_b + n_merge_b],
                    attn_2d[:, img_start + N_vis:],
                ],
                dim=1,
            )
        else:
            new_attn_2d = None

        self._stage1_state = {
            "anchor_local": anchor_local,
            "bypass_local": bypass_local,
            "group_idx": group_idx,
            "residual": residual,
            "img_start": img_start,
            "N_vis": N_vis,
            "K_b": int(K_b),
            "n_merge_b": int(n_merge_b),
            "S_orig": int(S),
            "orig_position_ids": position_ids.detach(),
            "orig_attn_2d": (
                attn_2d.detach().clone()
                if attn_2d is not None and torch.is_tensor(attn_2d) else None
            ),
        }

        new_cur_image_tokens = K_b + n_merge_b
        return new_position_ids, new_attn_2d, new_seq, new_cur_image_tokens

    def stage1_restore(self, features):
        """At end of layer y-1: scatter (anchors, merged[g(j)]+residual) back to
        the original N_vis visual region. Position_ids / attn_2d are restored
        to their pre-Stage-1 layout so layer y onwards (incl. Stage 2) runs in
        the standard coordinate system."""
        st = getattr(self, "_stage1_state", None)
        if st is None:
            return None, None, features, None

        B, S_comp, d = features.shape
        img_start = st["img_start"]
        N_vis = st["N_vis"]
        K_b = st["K_b"]
        n_merge_b = st["n_merge_b"]
        anchor_local = st["anchor_local"]
        bypass_local = st["bypass_local"]
        group_idx = st["group_idx"]
        residual = st["residual"]

        anchor_h = features[0, img_start:img_start + K_b, :]
        merged_h = features[0, img_start + K_b:img_start + K_b + n_merge_b, :]
        text_pre = features[0, :img_start, :]
        text_post = features[0, img_start + K_b + n_merge_b:, :]

        restored_bypass = merged_h.index_select(0, group_idx) + residual.to(merged_h.dtype)
        visual_restored = features.new_zeros((N_vis, d))
        visual_restored.index_copy_(0, anchor_local, anchor_h)
        visual_restored.index_copy_(0, bypass_local, restored_bypass)

        new_seq = torch.cat([text_pre, visual_restored, text_post], dim=0).unsqueeze(0)
        new_position_ids = st["orig_position_ids"]
        new_attn_2d = st["orig_attn_2d"]
        new_cur_image_tokens = N_vis

        self._stage1_state = None
        return new_position_ids, new_attn_2d, new_seq, new_cur_image_tokens


class Qwen2_5_VLDecoderLayer(nn.Module):
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        output_attentions: Optional[bool] = False,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,  # necessary, but kept here for BC
        **kwargs,
    ) -> Tuple[torch.FloatTensor, Optional[Tuple[torch.FloatTensor, torch.FloatTensor]]]:
        """
        Args:
            hidden_states (`torch.FloatTensor`): input to the layer of shape `(batch, seq_len, embed_dim)`
            attention_mask (`torch.FloatTensor`, *optional*): attention mask of size
                `(batch, sequence_length)` where padding elements are indicated by 0.
            output_attentions (`bool`, *optional*):
                Whether or not to return the attentions tensors of all attention layers. See `attentions` under
                returned tensors for more detail.
            use_cache (`bool`, *optional*):
                If set to `True`, `past_key_values` key value states are returned and can be used to speed up decoding
                (see `past_key_values`).
            past_key_value (`Tuple(torch.FloatTensor)`, *optional*): cached past key and value projection states
            cache_position (`torch.LongTensor` of shape `(sequence_length)`, *optional*):
                Indices depicting the position of the input sequence tokens in the sequence.
            position_embeddings (`Tuple[torch.FloatTensor, torch.FloatTensor]`, *optional*):
                Tuple containing the cosine and sine positional embeddings of shape `(batch_size, seq_len, head_dim)`,
                with `head_dim` being the embedding dimension of each attention head.
            kwargs (`dict`, *optional*):
                Arbitrary kwargs to be ignored, used for FSDP and other methods that injects code
                into the model
        """

        residual = hidden_states

        hidden_states = self.input_layernorm(hidden_states)

        # Self Attention
        hidden_states, self_attn_weights, present_key_value = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
        )
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        outputs = (hidden_states,)

        if output_attentions:
            outputs += (self_attn_weights,)

        if use_cache:
            outputs += (present_key_value,)

        return outputs
