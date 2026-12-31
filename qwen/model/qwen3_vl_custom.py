"""Qwen3-VL with VE-stage visual-token pruning (faithful Qwen2.5-VL port).

This mirrors the Qwen2.5-VL VE-stage selection used elsewhere in this repo —
shallow-attention **window-CLS local** scan + deep-attention **D(F)
feature-coverage-gap global** scan + cosine **token-merging** — and adapts it to
the two things Qwen3-VL does differently:

* **DeepStack.** The SigLIP2 vision encoder emits extra multi-level feature sets
  (``deepstack_visual_indexes``, default ``[8, 16, 24]``) that are added back to
  the visual-token positions at the first decoder layers. Pruning therefore
  applies the *same* keep-set and merge assignment to the main visual tokens and
  to every DeepStack set (:func:`token_merging_shared`), and rebuilds
  ``visual_pos_masks`` for the reduced sequence.
* **mrope position ids.** Computed on the *un-pruned* ``input_ids`` via
  ``get_rope_index``, then the dropped visual positions are removed so the
  surviving tokens keep their original ``(t, h, w)`` coordinates — no grid
  rebuild, exactly the Qwen2.5-VL strategy.

Design choice: the vision blocks' forward passes are **left untouched**. Saliency
is read out as a side-channel (eager attention on the same normed block input,
:func:`vision_block_token_saliency`), so the model stays numerically identical to
the stock Qwen3-VL except for the explicit token dropping.

Requires a ``transformers`` build that ships ``models/qwen3_vl`` (the repo's
default env on ``transformers==4.37.2`` does not — use a qwen3-capable env).
"""
from typing import List, Optional, Tuple, Union

import torch
import torch.nn.functional as F

from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLForConditionalGeneration,
    Qwen3VLModel,
    Qwen3VLModelOutputWithPast,
    Qwen3VLVisionModel,
    apply_rotary_pos_emb_vision,
)

from qwen.model.qwen2_5_vl_utils import token_merging, window_selection  # noqa: F401
from qwen.model.qwen3_vl_utils import token_merging_shared, vision_block_token_saliency
from qwen.model.qwen3_vl_text import Qwen3VLTextModel_X


class Qwen3VLVisionModel_X(Qwen3VLVisionModel):
    """Vision encoder that optionally returns per-token saliency.

    Backward compatible: returns the stock ``(hidden_states, deepstack_lists)``
    unless ``_collect_saliency`` is set, in which case it also runs the eager
    saliency side-channel at a shallow block (local scan) and the last block
    (global scan) and returns
    ``(hidden_states, deepstack_lists, sal_local, sal_global)`` with both
    saliency tensors aggregated to the post-merge token grid.
    """

    saliency_layer_local: int = 8
    saliency_layer_global: Optional[int] = None  # None -> last block

    def forward(self, hidden_states: torch.Tensor, grid_thw: torch.Tensor, **kwargs):
        if not getattr(self, "_collect_saliency", False):
            return super().forward(hidden_states, grid_thw, **kwargs)

        hidden_states = self.patch_embed(hidden_states)
        pos_embeds = self.fast_pos_embed_interpolate(grid_thw)
        hidden_states = hidden_states + pos_embeds
        rotary_pos_emb = self.rot_pos_emb(grid_thw)

        seq_len, _ = hidden_states.size()
        hidden_states = hidden_states.reshape(seq_len, -1)
        rotary_pos_emb = rotary_pos_emb.reshape(seq_len, -1)
        emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
        position_embeddings = (emb.cos(), emb.sin())

        cu_seqlens = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]).cumsum(
            dim=0,
            dtype=grid_thw.dtype if torch.jit.is_tracing() else torch.int32,
        )
        cu_seqlens = F.pad(cu_seqlens, (1, 0), value=0)

        local_layer = self.saliency_layer_local
        global_layer = self.saliency_layer_global
        if global_layer is None:
            global_layer = len(self.blocks) - 1

        deepstack_feature_lists: List[torch.Tensor] = []
        sal_local = None
        sal_global = None
        for layer_num, blk in enumerate(self.blocks):
            if layer_num == local_layer:
                sal_local = vision_block_token_saliency(
                    blk, hidden_states, cu_seqlens, position_embeddings, apply_rotary_pos_emb_vision
                )
            if layer_num == global_layer:
                sal_global = vision_block_token_saliency(
                    blk, hidden_states, cu_seqlens, position_embeddings, apply_rotary_pos_emb_vision
                )
            hidden_states = blk(
                hidden_states, cu_seqlens=cu_seqlens, position_embeddings=position_embeddings, **kwargs
            )
            if layer_num in self.deepstack_visual_indexes:
                deepstack_feature = self.deepstack_merger_list[
                    self.deepstack_visual_indexes.index(layer_num)
                ](hidden_states)
                deepstack_feature_lists.append(deepstack_feature)

        hidden_states = self.merger(hidden_states)

        # Aggregate pre-merge saliency to post-merge tokens (4 patches -> 1 token).
        unit = self.spatial_merge_unit
        if sal_local is not None:
            sal_local = sal_local.view(-1, unit).mean(dim=1)
        if sal_global is not None:
            sal_global = sal_global.view(-1, unit).mean(dim=1)
        return hidden_states, deepstack_feature_lists, sal_local, sal_global


class Qwen3VLModel_X(Qwen3VLModel):
    """Multimodal model with VE-stage pruning on the image prefill path.

    Pruning runs only when an image is present, ``image_token_ratio < 1`` and we
    are building ``inputs_embeds`` from ``input_ids`` (i.e. prefill). All other
    cases (decode steps, text-only, video, ratio == 1) defer to the stock
    implementation untouched.
    """

    # VE-stage config (set by the wrapping conditional-generation class).
    image_token_ratio: float = 1.0
    global_scoring: str = "feat"      # "feat" (D(F) coverage gap) | "spatial"
    global_only: bool = False
    window_size: int = 4

    def _select_visual_tokens(
        self,
        sal_local: torch.Tensor,
        sal_global: torch.Tensor,
        image_embeds: torch.Tensor,
        image_grid_thw: torch.Tensor,
        num_keep: int,
    ) -> torch.Tensor:
        """Return sorted local indices of the visual tokens to keep."""
        N = image_embeds.shape[0]
        num_keep = max(1, min(int(num_keep), N))
        scoring = getattr(self, "global_scoring", "feat")

        # External SigLIP question-relevance prior (set per-sample by the eval
        # loader as a 1-D (N,) map over the post-merge grid). siglip = pure align;
        # siglip_cov = align x coverage_gap; feat/spatial = optional (1+w*rel) reweight.
        question_rel = getattr(self, "_question_relevance", None)
        siglip_weight = float(getattr(self, "siglip_weight", 1.0))
        has_rel = question_rel is not None and question_rel.numel() == N
        if has_rel:
            question_rel = question_rel.to(image_embeds.device).float()
        pure_siglip = (scoring == "siglip") and has_rel
        cov_siglip = (scoring == "siglip_cov") and has_rel
        _siglip_mode = scoring in ("siglip", "siglip_cov")
        rel_mod = (1.0 + siglip_weight * question_rel) if (has_rel and not _siglip_mode) else None

        if getattr(self, "global_only", False):
            if pure_siglip:
                score = question_rel.clone()
            elif cov_siglip:
                feat_norm = F.normalize(image_embeds.float(), dim=-1)
                seed = question_rel.argmax().unsqueeze(0)
                max_cos = (feat_norm @ feat_norm[seed].T).max(dim=-1).values
                score = question_rel * (1.0 - max_cos)
            elif scoring == "feat":
                feat_norm = F.normalize(image_embeds.float(), dim=-1)
                seed = sal_global.argmax().unsqueeze(0)
                max_cos = (feat_norm @ feat_norm[seed].T).max(dim=-1).values
                score = sal_global * (1.0 - max_cos)
            else:
                score = sal_global.clone()
            if rel_mod is not None:
                score = score * rel_mod
            return torch.sort(torch.topk(score, num_keep).indices)[0]

        local_budget = num_keep // 2
        global_budget = num_keep - local_budget

        keep_local = window_selection(
            sal_local, local_budget, image_grid_thw, window_size=getattr(self, "window_size", 4)
        ).long()

        attn_residual = sal_global.clone()
        attn_residual[keep_local] = 0  # do not re-select local tokens

        if pure_siglip:
            global_score = question_rel.clone()
            global_score[keep_local] = 0
        elif cov_siglip:
            feat_norm = F.normalize(image_embeds.float(), dim=-1)
            local_feat = feat_norm[keep_local]
            max_cos = (feat_norm @ local_feat.T).max(dim=-1).values
            global_score = question_rel * (1.0 - max_cos)
            global_score[keep_local] = 0
        elif scoring == "feat":
            feat_norm = F.normalize(image_embeds.float(), dim=-1)         # (N, D)
            local_feat = feat_norm[keep_local]                            # (local, D)
            max_cos = (feat_norm @ local_feat.T).max(dim=-1).values       # (N,)
            global_score = attn_residual * (1.0 - max_cos)
        else:
            token_h = int((image_grid_thw[0, 1] // 2).item())
            token_w = int((image_grid_thw[0, 2] // 2).item())
            rows = torch.arange(token_h, device=image_embeds.device).repeat_interleave(token_w).float()
            cols = torch.arange(token_w, device=image_embeds.device).repeat(token_h).float()
            coords = torch.stack([rows / token_h, cols / token_w], dim=-1)  # (N, 2)
            local_coords = coords[keep_local]
            dist_to_local = (
                torch.cdist(coords.unsqueeze(0), local_coords.unsqueeze(0)).squeeze(0).min(dim=-1).values
            )
            global_score = attn_residual * dist_to_local

        # feat/spatial: optional SigLIP reweight (siglip* modes already pure).
        if rel_mod is not None:
            global_score = global_score * rel_mod

        keep_global = torch.topk(global_score, global_budget).indices.long()
        keep = torch.cat([keep_local, keep_global], dim=0)
        return torch.sort(keep)[0]

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values=None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.FloatTensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        video_grid_thw: Optional[torch.LongTensor] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> Union[tuple, Qwen3VLModelOutputWithPast]:
        prune_ratio = float(getattr(self, "image_token_ratio", 1.0))
        do_prune = (
            pixel_values is not None
            and prune_ratio != 1.0
            and inputs_embeds is None
            and input_ids is not None
        )
        # Keep the vision encoder's return arity in sync with the path we take:
        # 4-tuple (with saliency) only when pruning, stock 2-tuple otherwise.
        self.visual._collect_saliency = do_prune
        if not do_prune:
            return super().forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                pixel_values=pixel_values,
                pixel_values_videos=pixel_values_videos,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                cache_position=cache_position,
                **kwargs,
            )

        image_token_id = self.config.image_token_id
        B = input_ids.shape[0]

        # 1. Vision encode with saliency side-channel (_collect_saliency set above).
        pixel_values = pixel_values.type(self.visual.dtype)
        image_embeds, deepstack_image_embeds, sal_local, sal_global = self.visual(
            pixel_values, grid_thw=image_grid_thw
        )
        n_image_tokens = int((input_ids == image_token_id).sum().item())

        # 2. mrope position ids on the un-pruned sequence. Keep the
        #    full-length rope_deltas: generate()'s decode-step cache_position is
        #    based on the ORIGINAL input_ids length (it does not know we silently
        #    drop visual tokens inside this forward), so rope_deltas must cancel
        #    against that full length, i.e. delta = max_pos + 1 - full_len.
        attn2d = attention_mask if attention_mask is not None else torch.ones_like(input_ids)
        position_ids, rope_deltas_full = self.get_rope_index(
            input_ids, image_grid_thw, video_grid_thw, attention_mask=attn2d
        )

        # 3-4. VE-stage token reduction. Either spatial-anchor aggregation or the
        #      window-CLS local + D(F) global scan, both followed by a
        #      DeepStack-consistent reduction (kept rows stay row-aligned across
        #      the main embeds and every DeepStack set).
        if getattr(self, "use_spatial_anchor", False):
            from qwen.model.spatial_anchor_qwen import spatial_anchor_aggregate_qwen
            _, H_pre, W_pre = image_grid_thw[0].tolist()
            h_post, w_post = H_pre // 2, W_pre // 2
            radius = getattr(self, "locality_radius_ratio", 0.8)
            # Returns aggregated features at the kept (ascending) anchor positions.
            image_embeds, keep_indices = spatial_anchor_aggregate_qwen(
                image_embeds=image_embeds,
                saliency=sal_global,
                h_post=h_post,
                w_post=w_post,
                keep_ratio=prune_ratio,
                locality_radius_ratio=radius,
            )
            # DeepStack is index-selected at the anchor positions (no aggregation).
            deepstack_image_embeds = [d.index_select(0, keep_indices) for d in deepstack_image_embeds]
        else:
            num_keep = int(prune_ratio * n_image_tokens)
            keep_indices = self._select_visual_tokens(
                sal_local, sal_global, image_embeds, image_grid_thw, num_keep
            )
            image_embeds, deepstack_image_embeds = token_merging_shared(
                image_embeds, keep_indices, deepstack_image_embeds, scaling=1.0
            )

        # 5. Drop pruned visual positions from input_ids / position_ids / mask.
        image_pos = torch.nonzero(input_ids == image_token_id)            # (n_image, 2)
        all_local = torch.arange(n_image_tokens, device=keep_indices.device)
        drop_local = all_local[~torch.isin(all_local, keep_indices)]
        drop_pos = image_pos[drop_local]
        keep_seq_mask = torch.ones_like(input_ids, dtype=torch.bool)
        keep_seq_mask[drop_pos[:, 0], drop_pos[:, 1]] = False

        input_ids = input_ids[keep_seq_mask].reshape(B, -1)
        position_ids = position_ids[keep_seq_mask.unsqueeze(0).expand(3, -1, -1)].reshape(3, B, -1)
        if attention_mask is not None and attention_mask.dim() == 2:
            attention_mask = attention_mask[keep_seq_mask].reshape(B, -1)

        # rope_deltas must cancel against generate()'s decode-step
        # cache_position, which is computed from the ORIGINAL (un-pruned) input
        # length — generate() does not see the in-forward visual token drop.
        # So we keep the full-length delta returned by get_rope_index, which is
        # `max_position + 1 - full_input_len`. At decode:
        #     position = cache_position[0] + rope_deltas
        #              = full_input_len + (max_position + 1 - full_input_len)
        #              = max_position + 1   ✓
        # (Using the reduced length here was the source of the early-EOS /
        # degenerate-repetition bug on TextVQA / GQA: cache_position - reduced
        # left a huge unintended offset that put the new Q at a position far
        # past the cached Ks, so attention misaligned.)
        self.rope_deltas = rope_deltas_full

        # 6. Re-embed reduced ids and scatter the merged visual tokens back in.
        inputs_embeds = self.get_input_embeddings()(input_ids)
        image_mask = (input_ids == image_token_id).unsqueeze(-1).expand_as(inputs_embeds)
        inputs_embeds = inputs_embeds.masked_scatter(
            image_mask.to(inputs_embeds.device),
            image_embeds.to(inputs_embeds.device, inputs_embeds.dtype),
        )
        visual_pos_masks = (input_ids == image_token_id)
        deepstack_visual_embeds = [
            e.to(inputs_embeds.device, inputs_embeds.dtype) for e in deepstack_image_embeds
        ]

        n_after = int(visual_pos_masks.sum().item())
        if n_after != image_embeds.shape[0]:
            raise ValueError(
                f"Pruned image tokens ({n_after}) != merged features ({image_embeds.shape[0]})"
            )

        # 7. LLM. cache_position=None so the text model recomputes it for the
        #    reduced (prefill) length; position_ids already carry the mrope.
        outputs = self.language_model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            cache_position=None,
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_visual_embeds,
            **kwargs,
        )
        return Qwen3VLModelOutputWithPast(
            last_hidden_state=outputs.last_hidden_state,
            past_key_values=outputs.past_key_values,
            rope_deltas=self.rope_deltas,
        )


class Qwen3VLForConditionalGeneration_X(Qwen3VLForConditionalGeneration):
    """Drop-in Qwen3-VL with VE-stage + in-LLM (Stage-1/Stage-2) pruning.

    Loads exactly like the stock model (``from_pretrained``); the pruning-aware
    subclasses are swapped in via ``__class__`` reassignment (weight-safe, only
    ``forward`` differs). Configure with :meth:`set_visual_pruning` (VE stage)
    and :meth:`set_llm_pruning` (in-LLM Stage-1/Stage-2).
    """

    def __init__(self, config):
        super().__init__(config)
        # Swap in pruning-aware forwards (same parameters/submodule names).
        self.model.__class__ = Qwen3VLModel_X
        self.model.visual.__class__ = Qwen3VLVisionModel_X
        self.model.language_model.__class__ = Qwen3VLTextModel_X

        # The Saliency-R1 decomposition derives GQA head counts from these attrs,
        # which Qwen3's attention does not set by default.
        n_heads = config.text_config.num_attention_heads
        n_kv = config.text_config.num_key_value_heads
        for layer in self.model.language_model.layers:
            layer.self_attn.num_heads = n_heads
            layer.self_attn.num_key_value_heads = n_kv
        # Expose the unembedding head for layer-local pseudo-labels. Use
        # object.__setattr__ so it is a plain attribute, not an nn.Module
        # submodule (which would be shadowed by normal attribute lookup and
        # would also duplicate lm_head in the parameter set / state_dict).
        object.__setattr__(self.model.language_model, "_output_head_for_prune", self.lm_head)

        # VE-stage defaults => no pruning (faithful baseline) until configured.
        self.model.image_token_ratio = 1.0
        self.model.global_scoring = "feat"
        self.model.global_only = False
        self.model.window_size = 4
        self.model.use_spatial_anchor = False
        self.model.locality_radius_ratio = 0.8
        # External SigLIP question-relevance prior (set per-sample by eval loader).
        self.model.siglip_weight = 1.0
        self.model._question_relevance = None
        self.model.visual._collect_saliency = False
        self.model.visual.saliency_layer_local = 8
        self.model.visual.saliency_layer_global = None

        # In-LLM defaults => disabled.
        lm = self.model.language_model
        lm.layer_list = None
        lm.image_token_ratio_list = None
        lm.stage1_layer_x = None
        lm.stage1_layer_y = None
        lm.stage1_K = None
        lm.stage1_n_merge = None
        lm._stage1_state = None

    def set_visual_pruning(
        self,
        image_token_ratio: float = 1.0,
        global_scoring: str = "feat",
        global_only: bool = False,
        window_size: int = 4,
        saliency_layer_local: int = 8,
        saliency_layer_global: Optional[int] = None,
        use_spatial_anchor: bool = False,
        locality_radius_ratio: float = 0.8,
        siglip_weight: float = 1.0,
    ) -> None:
        """Configure the VE-stage pruning behaviour."""
        self.model.image_token_ratio = float(image_token_ratio)
        self.model.global_scoring = global_scoring
        self.model.global_only = bool(global_only)
        self.model.window_size = int(window_size)
        self.model.use_spatial_anchor = bool(use_spatial_anchor)
        self.model.locality_radius_ratio = float(locality_radius_ratio)
        self.model.siglip_weight = float(siglip_weight)
        self.model.visual.saliency_layer_local = int(saliency_layer_local)
        self.model.visual.saliency_layer_global = saliency_layer_global

    def set_llm_pruning(
        self,
        layer_list: Optional[List[int]] = None,
        image_token_ratio_list: Optional[List[float]] = None,
        stage1_layer_x: Optional[int] = None,
        stage1_layer_y: Optional[int] = None,
        stage1_K: Optional[int] = None,
        stage1_n_merge: Optional[int] = None,
    ) -> None:
        """Configure in-LLM Stage-2 (layer_list/ratio_list) and Stage-1.

        Prune layers must come after the DeepStack injection layers
        (1-based rank > number of deepstack feature sets, i.e. typically >= 4),
        otherwise the DeepStack residual add at layers 0/1/2 would mismatch the
        pruned sequence.
        """
        lm = self.model.language_model
        n_deepstack = len(self.model.visual.deepstack_visual_indexes)
        if layer_list:
            assert all(int(l) > n_deepstack for l in layer_list), (
                f"layer_list entries must be > {n_deepstack} (DeepStack layers)"
            )
            assert image_token_ratio_list is not None and len(image_token_ratio_list) == len(layer_list), (
                "image_token_ratio_list must align with layer_list"
            )
        lm.layer_list = list(layer_list) if layer_list else None
        lm.image_token_ratio_list = list(image_token_ratio_list) if image_token_ratio_list else None
        if stage1_layer_x is not None and stage1_layer_y is not None:
            assert stage1_layer_x > n_deepstack, f"stage1_layer_x must be > {n_deepstack}"
            assert stage1_layer_y > stage1_layer_x + 1, "stage1_layer_y must be > stage1_layer_x + 1"
            assert stage1_K is not None and stage1_n_merge is not None, "stage1 needs K and n_merge"
            if lm.layer_list:
                assert all(int(l) >= stage1_layer_y for l in lm.layer_list), (
                    "all layer_list entries (Stage 2) must be >= stage1_layer_y"
                )
        lm.stage1_layer_x = stage1_layer_x
        lm.stage1_layer_y = stage1_layer_y
        lm.stage1_K = stage1_K
        lm.stage1_n_merge = stage1_n_merge
        lm._stage1_state = None
