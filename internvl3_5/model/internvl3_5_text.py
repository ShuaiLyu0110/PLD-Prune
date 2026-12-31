"""Qwen3Model (InternVL3.5 LLM backbone) with in-LLM Stage-1 + Stage-2 pruning.

Ports :class:`qwen.model.qwen3_vl_text.Qwen3VLTextModel_X` to the plain
``Qwen3Model`` that InternVL3.5 wraps inside ``Qwen3ForCausalLM``. Two things
change relative to the Qwen3-VL port:

* **No mrope.** InternVL3.5's LLM uses standard 1D rotary positions
  (``position_ids`` is ``(B, S)``). We drop the ``3xB xS`` / ``4xBxS`` branch
  entirely, so ``layer_prune`` / ``stage1_prune`` / ``stage1_restore`` work on
  1D positions.
* **No DeepStack.** InternVL3.5's LLM receives visual features scattered into
  ``IMG_CONTEXT`` positions of ``inputs_embeds`` and never sees per-layer
  visual residual injections. All ``deepstack_*`` bookkeeping is removed;
  Stage-2 layers therefore have no lower bound constraint (any layer >= 1 is
  valid).

Stage-1 (anchor + bypass-merge compression at layer x, restore at layer y-1)
and Stage-2 (top-K keep by Saliency-R1 logit decomposition at each layer in
``layer_list``) are identical to the Qwen3-VL port and reuse the same
model-agnostic helpers (:func:`_qwen_pio_saliency_logit_decomp`,
:func:`_qwen_saliency_topk_select`, :func:`_qwen_stage1_cluster_tokens`).

The image region is derived from ``visual_pos_masks``, which is stashed on the
model instance as ``_prefill_visual_pos_masks`` by
:meth:`internvl3_5.model.internvl3_5_custom.InternVLChatModel_X.generate` right
before ``language_model.generate`` is invoked. Setting it before ``.chat()``
also works. Decode steps ignore it (their ``cur_seq_len == 1``).
"""
from typing import List, Optional, Tuple, Union

import torch
import torch.nn.functional as F

from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3Model,
    apply_rotary_pos_emb,
)

from qwen.model.qwen2_5_vl_utils import repeat_kv
from qwen.model.qwen2_5_vl_custom import (
    _qwen_pio_saliency_logit_decomp,
    _qwen_saliency_topk_select,
    _qwen_stage1_cluster_tokens,
)


@anonymous.edu_grad()
def _qwen3_text_attn_weights(decoder_layer, hidden_states, position_embeddings):
    """Recompute a Qwen3 decoder layer's causal attention probabilities.

    Side-channel for the saliency decomposition: replays
    ``input_layernorm -> q_proj/k_proj -> q_norm/k_norm -> rotary -> softmax``
    with a causal mask using the layer's own weights. Assumes a single
    ``(B=1, S)`` unpadded prefill sequence.

    Returns:
        FloatTensor ``[B, num_attention_heads, S, S]``.
    """
    attn = decoder_layer.self_attn
    cfg = attn.config
    x = decoder_layer.input_layernorm(hidden_states)
    B, S = x.shape[:2]
    hidden_shape = (B, S, -1, attn.head_dim)

    q = attn.q_norm(attn.q_proj(x).view(hidden_shape)).transpose(1, 2)   # [B, Hq, S, hd]
    k = attn.k_norm(attn.k_proj(x).view(hidden_shape)).transpose(1, 2)   # [B, Hkv, S, hd]
    cos, sin = position_embeddings
    q, k = apply_rotary_pos_emb(q, k, cos, sin)

    n_rep = cfg.num_attention_heads // cfg.num_key_value_heads
    if n_rep > 1:
        k = repeat_kv(k, n_rep)                                          # [B, Hq, S, hd]

    scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * attn.scaling
    causal = torch.full((S, S), float("-inf"), device=x.device).triu(1)
    scores = scores + causal
    return scores.softmax(dim=-1)


class Qwen3Model_X(Qwen3Model):
    """Qwen3Model with in-LLM Stage-1/Stage-2 visual-token pruning."""

    # ---- pruning config (set by wrapping code) -----------------------------
    layer_list: Optional[List[int]] = None
    image_token_ratio_list: Optional[List[float]] = None
    stage1_layer_x: Optional[int] = None
    stage1_layer_y: Optional[int] = None
    stage1_K: Optional[int] = None
    stage1_n_merge: Optional[int] = None
    # NOTE: ``_output_head_for_prune`` (the lm_head) is set via
    # ``object.__setattr__`` on the instance so it is NOT registered as an
    # nn.Module submodule (which would shadow the class attribute and duplicate
    # lm_head in the state_dict).

    # per-forward state
    image_start_index: int = -1
    n_image_tokens: int = 0
    _stage1_state = None

    # ---- helpers ------------------------------------------------------------
    def stage1_is_enabled(self) -> bool:
        return (
            getattr(self, "stage1_layer_x", None) is not None
            and getattr(self, "stage1_layer_y", None) is not None
            and getattr(self, "stage1_K", None) is not None
            and getattr(self, "stage1_n_merge", None) is not None
            and int(self.stage1_layer_y) > int(self.stage1_layer_x) + 1
        )

    def _derive_image_region(self, visual_pos_masks) -> Tuple[int, int]:
        """First visual position and visual-token count from ``visual_pos_masks`` (B=1)."""
        if visual_pos_masks is None:
            return -1, 0
        pos = torch.nonzero(visual_pos_masks[0], as_tuple=False).squeeze(-1)
        if pos.numel() == 0:
            return -1, 0
        return int(pos[0].item()), int(pos.numel())

    def _build_masks(self, hidden_states, attention_mask, cache_position, past_key_values, position_ids):
        """Rebuild ``{full_attention[, sliding_attention]}`` mask dict."""
        mask_kwargs = dict(
            config=self.config,
            input_embeds=hidden_states,
            attention_mask=attention_mask,
            cache_position=cache_position,
            past_key_values=past_key_values,
            position_ids=position_ids,
        )
        out = {"full_attention": create_causal_mask(**mask_kwargs)}
        if self.has_sliding_layers:
            out["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)
        return out

    def _rebuild(self, hidden_states, attn_2d, position_ids, past_key_values):
        """Recompute ``cache_position`` / mask dict / rotary after a sequence change."""
        past_seen = past_key_values.get_seq_length() if past_key_values is not None else 0
        cache_position = torch.arange(
            past_seen, past_seen + hidden_states.shape[1], device=hidden_states.device
        )
        masks = self._build_masks(hidden_states, attn_2d, cache_position, past_key_values, position_ids)
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        return cache_position, masks, position_embeddings

    # ---- forward ------------------------------------------------------------
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values=None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> Union[tuple, BaseModelOutputWithPast]:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        use_cache = use_cache if use_cache is not None else self.config.use_cache
        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        cur_seq_len = inputs_embeds.shape[1]
        is_prefill = cur_seq_len > 1

        # Fast path for decode step (cur_seq_len == 1): no pruning ever fires;
        # short-circuit to the stock behaviour.
        if not is_prefill:
            return super().forward(
                input_ids=None,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                cache_position=cache_position,
                **kwargs,
            )

        # visual_pos_masks: prefer explicit kwarg, else fall back to the
        # instance attribute stashed by :meth:`InternVLChatModel_X.generate`.
        visual_pos_masks = kwargs.pop("visual_pos_masks", None)
        if visual_pos_masks is None:
            visual_pos_masks = getattr(self, "_prefill_visual_pos_masks", None)

        # If no pruning is configured, just call super().forward().
        no_stage2 = not (getattr(self, "layer_list", None) and getattr(self, "image_token_ratio_list", None))
        no_stage1 = not self.stage1_is_enabled()
        if no_stage2 and no_stage1:
            return super().forward(
                input_ids=None,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                cache_position=cache_position,
                **kwargs,
            )

        # ------ full prefill with prune hooks ------
        if cache_position is None or cache_position.shape[0] != cur_seq_len:
            past_seen = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(
                past_seen, past_seen + cur_seq_len, device=inputs_embeds.device
            )
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        # 2D attention mask kept alongside position_ids for prune sequence surgery.
        if (
            attention_mask is None
            or not torch.is_tensor(attention_mask)
            or attention_mask.dim() != 2
            or attention_mask.shape[-1] != cur_seq_len
        ):
            attn_2d = torch.ones(
                (inputs_embeds.shape[0], cur_seq_len), dtype=torch.bool, device=inputs_embeds.device
            )
        else:
            attn_2d = attention_mask.bool()

        hidden_states = inputs_embeds
        causal_mask_mapping = self._build_masks(
            hidden_states, attn_2d, cache_position, past_key_values, position_ids
        )
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        img_start, n_img = self._derive_image_region(visual_pos_masks)
        self.image_start_index = img_start
        cur_image_tokens = n_img
        layer_list = getattr(self, "layer_list", None)
        ratio_list = getattr(self, "image_token_ratio_list", None)
        _stage1_cfg = self.stage1_is_enabled()

        for layer_idx, decoder_layer in enumerate(self.layers[: self.config.num_hidden_layers]):
            rank_layer = layer_idx + 1  # 1-based
            is_prune_layer = (
                layer_list is not None
                and rank_layer in layer_list
                and cur_image_tokens > 0
                and ratio_list is not None
            )
            is_stage1_x = (
                _stage1_cfg
                and rank_layer == int(self.stage1_layer_x)
                and cur_image_tokens > 0
            )

            pre_hidden_states = hidden_states if is_prune_layer else None
            attn_weights = None
            if is_prune_layer or is_stage1_x:
                attn_weights = _qwen3_text_attn_weights(
                    decoder_layer, hidden_states, position_embeddings
                )

            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=causal_mask_mapping[decoder_layer.attention_type],
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **kwargs,
            )

            # ---- Stage-2 prune ----
            if is_prune_layer:
                stage = layer_list.index(rank_layer)
                next_image_tokens = int(ratio_list[stage] * cur_image_tokens)
                next_image_tokens = max(0, min(next_image_tokens, cur_image_tokens))
                position_ids, attn_2d, hidden_states = self.layer_prune(
                    features=hidden_states,
                    pre_hidden_states=pre_hidden_states,
                    decoder_layer=decoder_layer,
                    attn_weights=attn_weights,
                    position_ids=position_ids,
                    attention_mask=attn_2d,
                    cur_image_tokens=cur_image_tokens,
                    next_image_tokens=next_image_tokens,
                )
                cur_image_tokens = next_image_tokens
                cache_position, causal_mask_mapping, position_embeddings = self._rebuild(
                    hidden_states, attn_2d, position_ids, past_key_values
                )

            # ---- Stage-1 compress at layer x ----
            if is_stage1_x:
                position_ids, attn_2d, hidden_states, cur_image_tokens = self.stage1_prune(
                    features=hidden_states,
                    attn_weights=attn_weights,
                    position_ids=position_ids,
                    attn_2d=attn_2d,
                    cur_image_tokens=cur_image_tokens,
                )
                cache_position, causal_mask_mapping, position_embeddings = self._rebuild(
                    hidden_states, attn_2d, position_ids, past_key_values
                )

            # ---- Stage-1 restore at end of layer y-1 ----
            if _stage1_cfg and rank_layer == int(self.stage1_layer_y) - 1:
                pid_r, attn_r, hidden_states, n_img_r = self.stage1_restore(hidden_states)
                if pid_r is not None:
                    position_ids = pid_r
                if attn_r is not None:
                    attn_2d = attn_r
                if n_img_r is not None:
                    cur_image_tokens = int(n_img_r)
                cache_position, causal_mask_mapping, position_embeddings = self._rebuild(
                    hidden_states, attn_2d, position_ids, past_key_values
                )

        hidden_states = self.norm(hidden_states)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values if use_cache else None,
        )

    # ---- Stage-2 -----------------------------------------------------------
    def layer_prune(
        self,
        features,
        pre_hidden_states,
        decoder_layer,
        attn_weights,
        position_ids,
        attention_mask,
        cur_image_tokens,
        next_image_tokens,
    ):
        """Saliency-R1 top-K drop of visual tokens at one decoder layer (B=1)."""
        B, S, d = features.shape
        device = features.device
        cur_image_tokens = int(cur_image_tokens)
        next_image_tokens = int(next_image_tokens)

        if next_image_tokens >= cur_image_tokens or cur_image_tokens <= 0:
            return position_ids, attention_mask, features
        img_start = int(self.image_start_index)
        if img_start < 0 or img_start + cur_image_tokens > S:
            return position_ids, attention_mask, features
        lm_head = getattr(self, "_output_head_for_prune", None)
        if lm_head is None:
            return position_ids, attention_mask, features

        visual_indices = torch.arange(
            img_start, img_start + cur_image_tokens, device=device, dtype=torch.long
        )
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
            kept_local = _qwen_saliency_topk_select(saliency, visual_features, K=next_image_tokens)[0]
            kept_set = set(kept_local.tolist())
            for i in range(cur_image_tokens):
                if i not in kept_set:
                    keep_mask_full[b, img_start + i] = False

        keep_idx = torch.nonzero(keep_mask_full[0], as_tuple=False).squeeze(-1)
        new_features = features.index_select(1, keep_idx)
        pos_dev = position_ids.device
        new_position_ids = position_ids.index_select(-1, keep_idx.to(pos_dev)).to(device)
        if attention_mask is not None and torch.is_tensor(attention_mask) and attention_mask.dim() == 2:
            am_dev = attention_mask.device
            new_attn_2d = attention_mask.index_select(-1, keep_idx.to(am_dev)).to(device)
        else:
            new_attn_2d = None
        self.n_image_tokens = next_image_tokens
        return new_position_ids, new_attn_2d, new_features

    # ---- Stage-1 -----------------------------------------------------------
    def stage1_prune(self, features, attn_weights, position_ids, attn_2d, cur_image_tokens: int):
        """Anchor + bypass-merge compression at layer x (1D positions)."""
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

        s = attn_weights[0, :, S - 1, img_start:img_start + N_vis].float().mean(dim=0)
        anchor_local = torch.sort(torch.topk(s, k=K_b, dim=0).indices)[0]
        keep_mask_vis = torch.zeros(N_vis, dtype=torch.bool, device=device)
        keep_mask_vis[anchor_local] = True
        bypass_local = torch.nonzero(~keep_mask_vis, as_tuple=False).squeeze(-1)
        D_count = int(bypass_local.numel())

        H_vis = features[0, img_start:img_start + N_vis, :]
        H_bypass = H_vis.index_select(0, bypass_local)
        n_merge_b = max(1, min(n_merge_cfg, D_count))
        merged, group_idx = _qwen_stage1_cluster_tokens(H_bypass, n_merge_b, n_iters=3)
        merged = merged.to(features.dtype)
        residual = (H_bypass - merged.index_select(0, group_idx)).to(features.dtype)

        anchor_feats = H_vis.index_select(0, anchor_local)
        new_seq = torch.cat(
            [features[0, :img_start, :], anchor_feats, merged, features[0, img_start + N_vis:, :]],
            dim=0,
        ).unsqueeze(0)

        # position_ids: (B, S) 1D.
        pid_dtype = position_ids.dtype
        text_pre_pos = position_ids[:, :img_start]
        text_post_pos = position_ids[:, img_start + N_vis:]
        vis_pos = position_ids[:, img_start:img_start + N_vis]
        anchor_pos = vis_pos.index_select(1, anchor_local)
        bypass_pos = vis_pos.index_select(1, bypass_local).float()
        ohe = F.one_hot(group_idx, num_classes=n_merge_b).float()
        counts = ohe.sum(dim=0).clamp_min(1.0)
        merged_pos = ((bypass_pos @ ohe) / counts.unsqueeze(0)).round().to(pid_dtype)
        new_position_ids = torch.cat([text_pre_pos, anchor_pos, merged_pos, text_post_pos], dim=1)

        if attn_2d is not None and torch.is_tensor(attn_2d) and attn_2d.dim() == 2:
            new_attn_2d = torch.cat(
                [attn_2d[:, :img_start + K_b + n_merge_b], attn_2d[:, img_start + N_vis:]], dim=1
            )
        else:
            new_attn_2d = None

        self._stage1_state = {
            "anchor_local": anchor_local, "bypass_local": bypass_local, "group_idx": group_idx,
            "residual": residual, "img_start": img_start, "N_vis": N_vis,
            "K_b": int(K_b), "n_merge_b": int(n_merge_b), "S_orig": int(S),
            "orig_position_ids": position_ids.detach(),
            "orig_attn_2d": (attn_2d.detach().clone() if attn_2d is not None and torch.is_tensor(attn_2d) else None),
        }
        return new_position_ids, new_attn_2d, new_seq, K_b + n_merge_b

    def stage1_restore(self, features):
        """Scatter anchors + (merged + residual) back to the original visual region."""
        st = getattr(self, "_stage1_state", None)
        if st is None:
            return None, None, features, None
        _, S_comp, d = features.shape
        img_start, N_vis = st["img_start"], st["N_vis"]
        K_b, n_merge_b = st["K_b"], st["n_merge_b"]
        anchor_local, bypass_local = st["anchor_local"], st["bypass_local"]
        group_idx, residual = st["group_idx"], st["residual"]

        anchor_h = features[0, img_start:img_start + K_b, :]
        merged_h = features[0, img_start + K_b:img_start + K_b + n_merge_b, :]
        text_pre = features[0, :img_start, :]
        text_post = features[0, img_start + K_b + n_merge_b:, :]

        restored_bypass = merged_h.index_select(0, group_idx) + residual.to(merged_h.dtype)
        visual_restored = features.new_zeros((N_vis, d))
        visual_restored.index_copy_(0, anchor_local, anchor_h)
        visual_restored.index_copy_(0, bypass_local, restored_bypass)

        new_seq = torch.cat([text_pre, visual_restored, text_post], dim=0).unsqueeze(0)
        self._stage1_state = None
        return st["orig_position_ids"], st["orig_attn_2d"], new_seq, N_vis
