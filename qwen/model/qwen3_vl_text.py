"""Qwen3-VL text model with in-LLM pruning (Stage-1 + Stage-2), DeepStack-aware.

Ports the Qwen2.5-VL in-LLM machinery (`Qwen2_5_VLModel_X`) to Qwen3-VL's
`Qwen3VLTextModel`:

* **Stage-2** (`layer_list` / `image_token_ratio_list`): at each listed decoder
  layer, score visual tokens via Saliency-R1 logit decomposition and keep the
  top-K, dropping the rest from the sequence (and from position_ids / mask).
* **Stage-1** (`stage1_*`): anchor + bypass-merge compression at layer x,
  restored at layer y-1.

Two Qwen3 specifics:

* **DeepStack** is injected at the first ``len(deepstack_visual_embeds)`` decoder
  layers (0/1/2). Pruning layers MUST come after those (rank_layer > n_deepstack,
  i.e. 1-based >= 4) so the residual add at layers 0/1/2 still lines up with
  ``visual_pos_masks`` — enforced in the eval wiring.
* The decoder layer returns only ``hidden_states`` and discards attention
  weights. We recompute the prune-layer attention as a **side-channel**
  (:func:`_qwen3_text_attn_weights`) from the layer's input, leaving the stock
  forward path numerically untouched.

The image region (``image_start_index`` / ``n_image_tokens``) is derived from
``visual_pos_masks`` each forward, so this works whether or not VE-stage pruning
already ran upstream.
"""
from typing import List, Optional, Tuple, Union

import torch
import torch.nn.functional as F

from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLTextModel,
    apply_rotary_pos_emb,
)

from qwen.model.qwen2_5_vl_utils import repeat_kv
# Model-agnostic PIO helpers reused from the Qwen2.5-VL implementation.
from qwen.model.qwen2_5_vl_custom import (
    _qwen_pio_saliency_logit_decomp,
    _qwen_saliency_topk_select,
    _qwen_stage1_cluster_tokens,
)


@anonymous.edu_grad()
def _qwen3_text_attn_weights(decoder_layer, hidden_states, position_embeddings):
    """Recompute a Qwen3 text decoder layer's causal attention probabilities.

    Side-channel for the saliency decomposition: replays input_layernorm -> q/k
    proj -> q/k norm -> rotary -> scaled dot-product softmax with a causal mask.
    Uses the same weights as the real layer, so the probabilities match what the
    layer computed. Assumes a single (B=1, unpadded) prefill sequence.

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

    scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * attn.scaling  # [B, Hq, S, S]
    causal = torch.full((S, S), float("-inf"), device=x.device).triu(1)
    scores = scores + causal
    return scores.softmax(dim=-1)


class Qwen3VLTextModel_X(Qwen3VLTextModel):
    """Qwen3-VL text model with DeepStack-preserving in-LLM token pruning."""

    # In-LLM pruning config (set by the wrapping conditional-generation class).
    layer_list: Optional[List[int]] = None
    image_token_ratio_list: Optional[List[float]] = None
    stage1_layer_x: Optional[int] = None
    stage1_layer_y: Optional[int] = None
    stage1_K: Optional[int] = None
    stage1_n_merge: Optional[int] = None
    # NOTE: _output_head_for_prune (the lm_head) is intentionally NOT declared as
    # a class attribute. It is an nn.Module; assigning it via nn.Module.__setattr__
    # would register it as a submodule retrievable only through __getattr__, which a
    # class-level default would shadow. It is set with object.__setattr__ on the
    # instance (see Qwen3VLForConditionalGeneration_X.__init__).

    # Derived per-forward; declared for clarity.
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
        """First visual position and visual-token count from visual_pos_masks (B=1)."""
        if visual_pos_masks is None:
            return -1, 0
        pos = torch.nonzero(visual_pos_masks[0], as_tuple=False).squeeze(-1)
        if pos.numel() == 0:
            return -1, 0
        return int(pos[0].item()), int(pos.numel())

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
        visual_pos_masks: Optional[torch.Tensor] = None,
        deepstack_visual_embeds: Optional[List[torch.Tensor]] = None,
        **kwargs,
    ) -> Union[tuple, BaseModelOutputWithPast]:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        use_cache = use_cache if use_cache is not None else self.config.use_cache
        if use_cache and past_key_values is None and not torch.jit.is_tracing():
            past_key_values = DynamicCache(config=self.config)

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        cur_seq_len = inputs_embeds.shape[1]
        if cache_position is None or cache_position.shape[0] != cur_seq_len:
            past_seen = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(
                past_seen, past_seen + cur_seq_len, device=inputs_embeds.device
            )

        if position_ids is None:
            position_ids = cache_position.view(1, 1, -1).expand(3, inputs_embeds.shape[0], -1)
        elif position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(3, -1, -1)
        if position_ids.ndim == 3 and position_ids.shape[0] == 4:
            text_position_ids = position_ids[0]
            position_ids = position_ids[1:]
        else:
            text_position_ids = position_ids[0]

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
        causal_mask = create_causal_mask(
            config=self.config,
            input_embeds=inputs_embeds,
            attention_mask=attn_2d,
            cache_position=cache_position,
            past_key_values=past_key_values,
            position_ids=text_position_ids,
        )
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        # Image region + pruning config.
        img_start, n_img = self._derive_image_region(visual_pos_masks)
        self.image_start_index = img_start
        cur_image_tokens = n_img
        layer_list = getattr(self, "layer_list", None)
        ratio_list = getattr(self, "image_token_ratio_list", None)
        n_deepstack = len(deepstack_visual_embeds) if deepstack_visual_embeds is not None else 0
        is_prefill = cur_seq_len > 1
        _stage1_cfg = self.stage1_is_enabled()
        _stage1_prefill = _stage1_cfg and is_prefill

        for layer_idx, decoder_layer in enumerate(self.layers):
            rank_layer = layer_idx + 1  # 1-based
            is_prune_layer = (
                layer_list is not None
                and rank_layer in layer_list
                and is_prefill
                and cur_image_tokens > 0
                and ratio_list is not None
            )
            is_stage1_x = (
                _stage1_prefill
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
                attention_mask=causal_mask,
                position_ids=text_position_ids,
                past_key_values=past_key_values,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **kwargs,
            )

            # DeepStack: add multi-level visual features at the first layers.
            if deepstack_visual_embeds is not None and layer_idx < n_deepstack:
                hidden_states = self._deepstack_process(
                    hidden_states, visual_pos_masks, deepstack_visual_embeds[layer_idx]
                )

            # ---- Stage-2 prune ----
            if is_prune_layer:
                stage = layer_list.index(rank_layer)
                next_image_tokens = int(ratio_list[stage] * cur_image_tokens)
                next_image_tokens = max(0, min(next_image_tokens, cur_image_tokens))
                _before = cur_image_tokens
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
                text_position_ids = position_ids[0]
                cache_position, causal_mask, position_embeddings = self._rebuild(
                    hidden_states, attn_2d, position_ids, text_position_ids, past_key_values
                )

            # ---- Stage-1 compress at layer x ----
            if is_stage1_x:
                _before = cur_image_tokens
                position_ids, attn_2d, hidden_states, cur_image_tokens = self.stage1_prune(
                    features=hidden_states,
                    attn_weights=attn_weights,
                    position_ids=position_ids,
                    attn_2d=attn_2d,
                    cur_image_tokens=cur_image_tokens,
                )
                print(
                    f"[Qwen3-S1] compress at layer={rank_layer}  image tokens: "
                    f"{_before} -> {cur_image_tokens}  (K={self.stage1_K}, n_merge={self.stage1_n_merge})"
                )
                text_position_ids = position_ids[0]
                cache_position, causal_mask, position_embeddings = self._rebuild(
                    hidden_states, attn_2d, position_ids, text_position_ids, past_key_values
                )

            # ---- Stage-1 restore at end of layer y-1 ----
            if _stage1_cfg and rank_layer == int(self.stage1_layer_y) - 1 and is_prefill:
                _before = cur_image_tokens
                pid_r, attn_r, hidden_states, n_img_r = self.stage1_restore(hidden_states)
                if pid_r is not None:
                    position_ids = pid_r
                if attn_r is not None:
                    attn_2d = attn_r
                if n_img_r is not None:
                    cur_image_tokens = int(n_img_r)
                if n_img_r is not None:
                    print(
                        f"[Qwen3-S1] restore  at layer={rank_layer}  image tokens: "
                        f"{_before} -> {cur_image_tokens}"
                    )
                text_position_ids = position_ids[0]
                cache_position, causal_mask, position_embeddings = self._rebuild(
                    hidden_states, attn_2d, position_ids, text_position_ids, past_key_values
                )

        hidden_states = self.norm(hidden_states)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
        )

    def _rebuild(self, hidden_states, attn_2d, position_ids, text_position_ids, past_key_values):
        """Recompute cache_position / causal_mask / rotary after a sequence change."""
        past_seen = past_key_values.get_seq_length() if past_key_values is not None else 0
        cache_position = torch.arange(
            past_seen, past_seen + hidden_states.shape[1], device=hidden_states.device
        )
        causal_mask = create_causal_mask(
            config=self.config,
            input_embeds=hidden_states,
            attention_mask=attn_2d,
            cache_position=cache_position,
            past_key_values=past_key_values,
            position_ids=text_position_ids,
        )
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        return cache_position, causal_mask, position_embeddings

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
        # Under device_map="auto", position_ids/attention_mask may live on a
        # different device than features (they enter the LLM from stage-1). Move
        # keep_idx to their device for index_select, then send results back to
        # the features' device for the downstream decoder layers.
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
        """Anchor + bypass-merge compression at layer x (positions preserved)."""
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

        pid_dtype = position_ids.dtype
        text_pre_pos = position_ids[:, 0, :img_start]
        text_post_pos = position_ids[:, 0, img_start + N_vis:]
        vis_pos = position_ids[:, 0, img_start:img_start + N_vis]
        anchor_pos = vis_pos.index_select(1, anchor_local)
        bypass_pos = vis_pos.index_select(1, bypass_local).float()
        ohe = F.one_hot(group_idx, num_classes=n_merge_b).float()
        counts = ohe.sum(dim=0).clamp_min(1.0)
        merged_pos = ((bypass_pos @ ohe) / counts.unsqueeze(0)).round().to(pid_dtype)
        new_pid_b = torch.cat([text_pre_pos, anchor_pos, merged_pos, text_post_pos], dim=1)
        new_position_ids = new_pid_b.unsqueeze(1)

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
        B, S_comp, d = features.shape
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
