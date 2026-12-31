"""InternVL3.5 with VE-stage visual-token pruning.

Design mirrors ``qwen.model.qwen3_vl_custom.Qwen3VLForConditionalGeneration_X``:

* The ViT (InternViT) runs unchanged; a saliency side-channel re-derives Q/K
  at two configurable layers (default ``layer_local=8`` and ``layer_global=last``)
  purely to read per-token received attention. The model is numerically
  identical to the stock InternVL3.5 outside of the explicit token drop.
* Pruning fires **only** at the VE-stage boundary — after ``pixel_shuffle`` and
  ``mlp1`` — inside a patched ``generate()``. The stock ``forward()`` is left
  intact so text-only paths and decode steps behave exactly like the stock
  model. Because ``.chat()`` internally calls ``self.generate()``, lmms-eval's
  standard InternVL3.5 code path picks up pruning without changes.

Loading: :func:`load_internvl35_x` wraps ``AutoModel.from_pretrained``. After
load, ``__class__`` reassignment swaps the pruning-aware subclass in — this is
weight-safe because the subclass adds no new parameters, only method overrides.
Because InternVL3.5 ships as ``trust_remote_code`` code, we grab the base
classes from the dynamic module at load time via
``get_class_from_dynamic_module`` and build the subclasses on demand.

Configuring: use :func:`install_pruning` (or ``load_internvl35_x``) to set the
knobs on a loaded model, then call ``.chat()`` normally. When
``image_token_ratio == 1.0`` (default), the patched ``generate()`` falls
through to the stock code path — the model is a strict superset of the stock
behavior.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
from transformers.dynamic_module_utils import get_class_from_dynamic_module

# Reuse the exact primitives used by Qwen3-VL_X so the algorithm is bit-for-bit
# the same VE-stage pipeline (window-CLS local + D(F) global gap + cosine
# token-merge). Only the vision-side saliency extraction differs (InternViT
# has no rotary positions and is batched-per-tile, not cu_seqlens flattened).
from qwen.model.qwen2_5_vl_utils import token_merging, window_selection

from internvl3_5.model.internvl3_5_utils import (
    aggregate_pre_ps_saliency,
    make_grid_thw,
    vision_block_token_saliency_internvit,
)
from internvl3_5.model.internvl3_5_text import Qwen3Model_X


# --- InternVL3.5 remote-code compatibility -----------------------------------

def _resolve_snapshot_path(model_path: str) -> str:
    """Handle both direct paths and HF cache snapshot layouts."""
    path = Path(model_path).expanduser()
    if (path / "config.json").is_file():
        return str(path)
    ref_path = path / "refs" / "main"
    if ref_path.is_file():
        ref = ref_path.read_text(encoding="utf-8").strip()
        candidate = path / "snapshots" / ref
        if (candidate / "config.json").is_file():
            return str(candidate)
    return str(path)


def _load_patched_internvl_model_class(
    resolved_model_path: str,
    local_files_only: bool,
) -> type:
    """Grab ``InternVLChatModel`` from the model's remote-code and patch its init."""
    import importlib.util, sys

    # Use importlib to load directly from the local file, bypassing HF's
    # get_class_from_dynamic_module which mangles '-' in paths to '_hyphen_'.
    mod_file = os.path.join(resolved_model_path, "modeling_internvl_chat.py")
    mod_name = "modeling_internvl_chat_local"
    if mod_name not in sys.modules:
        spec = importlib.util.spec_from_file_location(mod_name, mod_file,
            submodule_search_locations=[resolved_model_path])
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
    else:
        mod = sys.modules[mod_name]

    model_cls = mod.InternVLChatModel
    if getattr(model_cls, "_pio_post_init_patch", False):
        return model_cls

    original_init = model_cls.__init__

    def patched_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        if not hasattr(self, "all_tied_weights_keys"):
            self.post_init()

    model_cls.__init__ = patched_init
    model_cls._pio_post_init_patch = True
    return model_cls


# --- pruning-aware subclasses ------------------------------------------------

_SUBCLASS_CACHE: dict = {}


def _make_subclasses(base_chat_cls: type):
    """Build the pruning-aware subclass for a given remote-code base.

    Cached by identity so repeated loads reuse the same subclass.
    """
    if base_chat_cls in _SUBCLASS_CACHE:
        return _SUBCLASS_CACHE[base_chat_cls]

    class InternVLChatModel_X(base_chat_cls):
        """InternVL3.5 chat model with a pruning-aware ``generate()``.

        The stock ``forward()`` is untouched. Pruning happens inside
        ``generate()`` before ``inputs_embeds`` is handed to
        ``self.language_model.generate``:

        1. Full ViT + PS + mlp1 (via :meth:`_extract_feature_with_saliency`).
        2. ``window_selection`` on the local-layer saliency picks half the
           budget from spatially-diverse anchors; D(F) coverage-gap on the
           global-layer saliency picks the other half from tokens far from
           the local anchors in feature space.
        3. ``token_merging`` folds unselected tokens into their cosine-NN
           kept neighbour; the resulting ``(num_keep, C)`` tensor scatters
           into the IMG_CONTEXT positions of a reduced ``input_ids``.

        When ``image_token_ratio == 1.0`` the pruning branch is skipped and
        generate() replicates the stock implementation exactly.
        """

        # VE-stage config (set via :func:`install_pruning`).
        image_token_ratio: float = 1.0
        global_scoring: str = "feat"      # "feat" (D(F) coverage gap) | "spatial"
        global_only: bool = False
        window_size: int = 4
        saliency_layer_local: int = 8
        saliency_layer_global: Optional[int] = None  # None -> last block

        # -- LLM-stage pruning config (set via :meth:`set_llm_pruning`) --

        def set_llm_pruning(
            self,
            layer_list: Optional[list] = None,
            image_token_ratio_list: Optional[list] = None,
            stage1_layer_x: Optional[int] = None,
            stage1_layer_y: Optional[int] = None,
            stage1_K: Optional[int] = None,
            stage1_n_merge: Optional[int] = None,
        ) -> None:
            """Configure in-LLM Stage-2 (``layer_list`` + ``image_token_ratio_list``)
            and Stage-1 (``stage1_layer_x/y/K/n_merge``).

            InternVL3.5-8B's LLM has 36 decoder layers (Qwen3-8B backbone) and
            no DeepStack, so any 1-based layer index in ``[1, 36]`` is valid.
            Stage-1 requires ``stage1_layer_y > stage1_layer_x + 1``. If both
            stages are used, all Stage-2 layers must be ``>= stage1_layer_y``
            so the compressed region has been restored before further pruning.
            """
            lm = self.language_model.model  # Qwen3Model_X
            if layer_list:
                assert image_token_ratio_list is not None and len(image_token_ratio_list) == len(layer_list), (
                    "image_token_ratio_list must align with layer_list"
                )
                assert all(int(l) >= 1 for l in layer_list), "layer_list entries must be 1-based >= 1"
            lm.layer_list = list(layer_list) if layer_list else None
            lm.image_token_ratio_list = list(image_token_ratio_list) if image_token_ratio_list else None
            if stage1_layer_x is not None and stage1_layer_y is not None:
                assert stage1_layer_x >= 1, "stage1_layer_x must be >= 1"
                assert stage1_layer_y > stage1_layer_x + 1, "stage1_layer_y must be > stage1_layer_x + 1"
                assert stage1_K is not None and stage1_n_merge is not None, "Stage-1 needs K and n_merge"
                if lm.layer_list:
                    assert all(int(l) >= stage1_layer_y for l in lm.layer_list), (
                        "all layer_list entries (Stage-2) must be >= stage1_layer_y"
                    )
            lm.stage1_layer_x = stage1_layer_x
            lm.stage1_layer_y = stage1_layer_y
            lm.stage1_K = stage1_K
            lm.stage1_n_merge = stage1_n_merge
            lm._stage1_state = None

        # -- saliency-collecting ViT pass ---------------------------------

        @anonymous.edu_grad()
        def _extract_feature_with_saliency(
            self, pixel_values: torch.Tensor
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
            """Run InternViT + PS + mlp1 with a saliency side-channel.

            Args:
                pixel_values: ``(num_tiles, 3, 448, 448)`` normalized RGB.

            Returns:
                ``(vit_embeds, sal_local, sal_global, num_tiles)``:

                * ``vit_embeds``: ``(num_tiles * 256, llm_hidden)``
                * ``sal_local``/``sal_global``: ``(num_tiles * 256,)`` post-PS
                  aggregated saliency (2x2 mean of pre-PS per-patch saliency,
                  CLS token dropped).
            """
            vm = self.vision_model
            hidden_states = vm.embeddings(pixel_values)  # (num_tiles, 1025, 1024)
            num_tiles = hidden_states.shape[0]

            local_layer = int(self.saliency_layer_local)
            global_layer = self.saliency_layer_global
            if global_layer is None:
                global_layer = len(vm.encoder.layers) - 1
            global_layer = int(global_layer)

            sal_local_pre = None
            sal_global_pre = None
            for idx, layer in enumerate(vm.encoder.layers):
                if idx == local_layer:
                    sal_local_pre = vision_block_token_saliency_internvit(
                        layer, hidden_states
                    )
                if idx == global_layer:
                    sal_global_pre = vision_block_token_saliency_internvit(
                        layer, hidden_states
                    )
                hidden_states = layer(hidden_states)

            # Strip CLS (position 0) — the pre-PS grid is the remaining 32x32.
            hidden_last = hidden_states[:, 1:, :]  # (num_tiles, 1024, 1024)
            tile_grid_side = int(hidden_last.shape[1] ** 0.5)

            # PS + mlp1 exactly as stock extract_feature.
            vit_embeds = hidden_last.reshape(num_tiles, tile_grid_side, tile_grid_side, -1)
            vit_embeds = self.pixel_shuffle(vit_embeds, scale_factor=self.downsample_ratio)
            vit_embeds = vit_embeds.reshape(vit_embeds.shape[0], -1, vit_embeds.shape[-1])
            vit_embeds = self.mlp1(vit_embeds)  # (num_tiles, 256, llm_hidden)
            vit_embeds = vit_embeds.reshape(-1, vit_embeds.shape[-1])  # (num_tiles*256, C)

            # Aggregate pre-PS saliency to post-PS grid.
            ps_scale = int(1.0 / self.downsample_ratio)  # 2 for ds=0.5
            def _agg(sal_pre):
                if sal_pre is None:
                    return None
                # sal_pre: (num_tiles, 1025); drop CLS then 2x2 mean to (num_tiles*256,)
                return aggregate_pre_ps_saliency(
                    sal_pre[:, 1:], tile_grid_side=tile_grid_side, ps_scale=ps_scale
                )

            sal_local = _agg(sal_local_pre)
            sal_global = _agg(sal_global_pre)
            return vit_embeds, sal_local, sal_global, num_tiles

        # -- two-step VE-stage selection ----------------------------------

        def _select_visual_tokens(
            self,
            sal_local: torch.Tensor,
            sal_global: torch.Tensor,
            image_embeds: torch.Tensor,
            num_tiles: int,
            num_keep: int,
        ) -> torch.Tensor:
            """Return sorted local indices of the visual tokens to keep."""
            N = image_embeds.shape[0]
            num_keep = max(1, min(int(num_keep), N))
            scoring = getattr(self, "global_scoring", "feat")
            post_side = int((N // num_tiles) ** 0.5)  # 16 for 448/14/ps=0.5
            # Fake grid: stack tiles vertically so window_selection can carve
            # 4x4 windows across the combined (num_tiles*post_side, post_side)
            # canvas — inter-tile windows never cross tile boundaries as long
            # as post_side is a multiple of window_size (16 % 4 == 0).
            image_grid_thw = make_grid_thw(num_tiles, post_side=post_side).to(image_embeds.device)

            if self.global_only:
                if scoring == "feat":
                    feat_norm = F.normalize(image_embeds.float(), dim=-1)
                    seed = sal_global.argmax().unsqueeze(0)
                    max_cos = (feat_norm @ feat_norm[seed].T).max(dim=-1).values
                    score = sal_global * (1.0 - max_cos)
                else:
                    score = sal_global.clone()
                return torch.sort(torch.topk(score, num_keep).indices)[0]

            local_budget = num_keep // 2
            global_budget = num_keep - local_budget

            keep_local = window_selection(
                sal_local, local_budget, image_grid_thw, window_size=self.window_size
            ).long()

            attn_residual = sal_global.clone()
            attn_residual[keep_local] = 0

            if scoring == "feat":
                feat_norm = F.normalize(image_embeds.float(), dim=-1)
                local_feat = feat_norm[keep_local]
                max_cos = (feat_norm @ local_feat.T).max(dim=-1).values
                global_score = attn_residual * (1.0 - max_cos)
            else:  # "spatial" — Euclidean distance to nearest local anchor
                rows = torch.arange(num_tiles * post_side, device=image_embeds.device).repeat_interleave(post_side).float()
                cols = torch.arange(post_side, device=image_embeds.device).repeat(num_tiles * post_side).float()
                coords = torch.stack([rows / (num_tiles * post_side), cols / post_side], dim=-1)
                local_coords = coords[keep_local]
                dist_to_local = torch.cdist(coords.unsqueeze(0), local_coords.unsqueeze(0)).squeeze(0).min(dim=-1).values
                global_score = attn_residual * dist_to_local

            keep_global = torch.topk(global_score, global_budget).indices.long()
            keep = torch.cat([keep_local, keep_global], dim=0)
            return torch.sort(keep)[0]

        # -- patched generate --------------------------------------------

        @anonymous.edu_grad()
        def generate(
            self,
            pixel_values: Optional[torch.FloatTensor] = None,
            input_ids: Optional[torch.FloatTensor] = None,
            attention_mask: Optional[torch.LongTensor] = None,
            visual_features: Optional[torch.FloatTensor] = None,
            generation_config=None,
            output_hidden_states: Optional[bool] = None,
            **generate_kwargs,
        ) -> torch.LongTensor:
            assert self.img_context_token_id is not None

            prune_ratio = float(getattr(self, "image_token_ratio", 1.0))
            do_prune = (
                pixel_values is not None
                and visual_features is None
                and prune_ratio != 1.0
                and input_ids is not None
            )

            # Text model hook: Qwen3Model_X consumes ``_prefill_visual_pos_masks``
            # if LLM-stage pruning is configured. Always clear it after
            # ``language_model.generate`` returns, so a subsequent generate on
            # a different sample or a text-only call sees a fresh state.
            lm_model = self.language_model.model

            def _do_lm_generate(inputs_embeds, attn_mask, vpm):
                lm_model._prefill_visual_pos_masks = vpm
                try:
                    return self.language_model.generate(
                        inputs_embeds=inputs_embeds,
                        attention_mask=attn_mask,
                        generation_config=generation_config,
                        output_hidden_states=output_hidden_states,
                        use_cache=True,
                        **generate_kwargs,
                    )
                finally:
                    lm_model._prefill_visual_pos_masks = None

            if pixel_values is None:
                # Text-only path: no visual mask.
                input_embeds = self.language_model.get_input_embeddings()(input_ids)
                return _do_lm_generate(input_embeds, attention_mask, None)

            if not do_prune:
                # Stock generate path (either full-keep or externally-provided
                # visual_features that must not be pruned).
                if visual_features is not None:
                    vit_embeds = visual_features
                else:
                    vit_embeds = self.extract_feature(pixel_values)
                input_embeds = self.language_model.get_input_embeddings()(input_ids)
                B, N, C = input_embeds.shape
                input_embeds = input_embeds.reshape(B * N, C)
                flat_ids = input_ids.reshape(B * N)
                selected = flat_ids == self.img_context_token_id
                assert int(selected.sum().item()) != 0
                input_embeds[selected] = vit_embeds.reshape(-1, C).to(input_embeds.device)
                input_embeds = input_embeds.reshape(B, N, C)
                # Visual mask over the un-pruned sequence for LLM-stage pruning.
                vpm = (input_ids == self.img_context_token_id)
                return _do_lm_generate(input_embeds, attention_mask, vpm)

            # -------- VE-stage pruning path ------------------------------
            B = input_ids.shape[0]
            assert B == 1, "VE-stage pruning currently supports batch size 1"

            # 1. Full ViT with saliency side-channel, PS, mlp1.
            pixel_values = pixel_values.type(self.vision_model.embeddings.patch_embedding.weight.dtype)
            vit_embeds, sal_local, sal_global, num_tiles = self._extract_feature_with_saliency(pixel_values)
            n_image_tokens = int(vit_embeds.shape[0])

            # Sanity: IMG_CONTEXT count in input_ids must equal n_image_tokens.
            img_mask = (input_ids == self.img_context_token_id)  # (B, N)
            n_ctx = int(img_mask.sum().item())
            assert n_ctx == n_image_tokens, (
                f"IMG_CONTEXT positions ({n_ctx}) != post-PS visual tokens ({n_image_tokens})"
            )

            # 2-3. Two-step selection + cosine merging.
            num_keep = max(1, int(prune_ratio * n_image_tokens))
            keep_indices = self._select_visual_tokens(
                sal_local, sal_global, vit_embeds, num_tiles, num_keep
            )
            vit_embeds = token_merging(vit_embeds, keep_indices, scaling=1.0)

            # 4. Drop unselected IMG_CONTEXT positions from input_ids /
            #    attention_mask so the reduced sequence matches vit_embeds.
            img_positions = torch.nonzero(img_mask[0], as_tuple=False).squeeze(-1)  # (n_image_tokens,)
            keep_flat = torch.zeros(n_image_tokens, dtype=torch.bool, device=input_ids.device)
            keep_flat[keep_indices.to(input_ids.device)] = True
            seq_keep = torch.ones_like(input_ids, dtype=torch.bool)
            seq_keep[0, img_positions[~keep_flat]] = False
            input_ids = input_ids[seq_keep].unsqueeze(0)
            if attention_mask is not None:
                attention_mask = attention_mask[seq_keep].unsqueeze(0)

            # 5. Build inputs_embeds and scatter merged features into the
            #    surviving IMG_CONTEXT positions.
            input_embeds = self.language_model.get_input_embeddings()(input_ids)
            B, N, C = input_embeds.shape
            input_embeds = input_embeds.reshape(B * N, C)
            flat_ids = input_ids.reshape(B * N)
            selected = flat_ids == self.img_context_token_id
            assert int(selected.sum().item()) == vit_embeds.shape[0]
            input_embeds[selected] = vit_embeds.reshape(-1, C).to(input_embeds.device, input_embeds.dtype)
            input_embeds = input_embeds.reshape(B, N, C)

            # Visual mask over the REDUCED sequence — matches what
            # Qwen3Model_X's LLM-stage pruning expects.
            vpm = (input_ids == self.img_context_token_id)
            return _do_lm_generate(input_embeds, attention_mask, vpm)

    _SUBCLASS_CACHE[base_chat_cls] = InternVLChatModel_X
    return InternVLChatModel_X


# --- public API --------------------------------------------------------------

def install_pruning(
    model,
    image_token_ratio: float = 1.0,
    global_scoring: str = "feat",
    global_only: bool = False,
    window_size: int = 4,
    saliency_layer_local: int = 8,
    saliency_layer_global: Optional[int] = None,
) -> None:
    """Swap in the pruning-aware subclass on an already-loaded InternVLChatModel.

    Weight-safe: the subclass adds no parameters, only method overrides.

    Args:
        model: An ``InternVLChatModel`` from ``AutoModel.from_pretrained``.
        image_token_ratio: Fraction of post-PS visual tokens to keep.
            ``1.0`` disables pruning entirely (strict stock behavior).
        global_scoring: ``"feat"`` for D(F) feature-coverage gap (default) or
            ``"spatial"`` for Euclidean-distance-based diversification.
        global_only: If True, skip the local window-CLS step and give the full
            budget to the global scan.
        window_size: Side length of the local-scan windows (default 4).
        saliency_layer_local: InternViT layer index used for the local saliency
            (default 8, on a 24-layer InternViT).
        saliency_layer_global: Layer index for global saliency; ``None`` uses
            the last layer (default).
    """
    if not hasattr(model, "vision_model") or not hasattr(model, "language_model"):
        raise ValueError("install_pruning expects an InternVLChatModel-like instance")
    subclass = _make_subclasses(type(model))
    model.__class__ = subclass
    model.image_token_ratio = float(image_token_ratio)
    model.global_scoring = str(global_scoring)
    model.global_only = bool(global_only)
    model.window_size = int(window_size)
    model.saliency_layer_local = int(saliency_layer_local)
    model.saliency_layer_global = saliency_layer_global

    # LLM-stage pruning: swap the Qwen3Model backbone to Qwen3Model_X so
    # ``set_llm_pruning`` and the ``_prefill_visual_pos_masks`` hook work.
    # Weight-safe __class__ reassignment; parameters are unchanged.
    lm_model = model.language_model.model
    if not isinstance(lm_model, Qwen3Model_X):
        lm_model.__class__ = Qwen3Model_X
    # Defaults: LLM-stage disabled until :meth:`set_llm_pruning` is called.
    lm_model.layer_list = None
    lm_model.image_token_ratio_list = None
    lm_model.stage1_layer_x = None
    lm_model.stage1_layer_y = None
    lm_model.stage1_K = None
    lm_model.stage1_n_merge = None
    lm_model._stage1_state = None
    lm_model._prefill_visual_pos_masks = None
    # Register the LM head so Stage-2 can compute Saliency-R1 pseudo-labels.
    # object.__setattr__ so it stays a plain attribute (NOT a submodule) —
    # otherwise nn.Module registration would duplicate lm_head in state_dict.
    object.__setattr__(lm_model, "_output_head_for_prune", model.language_model.lm_head)

    # Qwen3Attention (unlike Qwen2.5-VL / Qwen3-VL vision-side attn) does NOT
    # store `num_heads` / `num_key_value_heads` on the module — the Saliency-R1
    # decomposition helper (`_qwen_pio_saliency_logit_decomp`) reads them via
    # ``getattr`` with a fallback that collapses GQA to full MHA, so v_proj
    # reshape blows up (`v.view(B, S, 32, 128)` on an 8-kv-head model). Mirror
    # the Qwen3-VL_X __init__ workaround: set these attrs on every layer.
    llm_cfg = model.language_model.config
    n_heads = int(llm_cfg.num_attention_heads)
    n_kv = int(llm_cfg.num_key_value_heads)
    for layer in lm_model.layers:
        layer.self_attn.num_heads = n_heads
        layer.self_attn.num_key_value_heads = n_kv


def load_internvl35_x(
    model_path: str,
    torch_dtype: torch.dtype = torch.bfloat16,
    device_map: Optional[str] = None,
    device: str = "cuda:0",
    use_flash_attn: bool = True,
    trust_remote_code: bool = True,
    local_files_only: bool = True,
    image_token_ratio: float = 1.0,
    global_scoring: str = "feat",
    global_only: bool = False,
    window_size: int = 4,
    saliency_layer_local: int = 8,
    saliency_layer_global: Optional[int] = None,
):
    """Load InternVL3.5 and install the pruning-aware subclass.

    Returns:
        ``(model, tokenizer)``. ``model.chat(tokenizer, pixel_values, question,
        generation_config, ...)`` works unchanged; pruning fires automatically
        when ``image_token_ratio < 1.0``.
    """
    resolved = _resolve_snapshot_path(model_path)
    tokenizer = AutoTokenizer.from_pretrained(
        resolved,
        trust_remote_code=trust_remote_code,
        use_fast=False,
        local_files_only=local_files_only,
    )
    if trust_remote_code:
        _load_patched_internvl_model_class(resolved, local_files_only=local_files_only)
    model = AutoModel.from_pretrained(
        resolved,
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
        use_flash_attn=use_flash_attn,
        trust_remote_code=trust_remote_code,
        local_files_only=local_files_only,
        device_map=device_map,
    ).eval()
    if not device_map:
        model = model.to(device)

    # Set the IMG_CONTEXT token id up front — ``.chat`` also sets it, but any
    # direct ``.generate`` calls need it too.
    model.img_context_token_id = tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")

    install_pruning(
        model,
        image_token_ratio=image_token_ratio,
        global_scoring=global_scoring,
        global_only=global_only,
        window_size=window_size,
        saliency_layer_local=saliency_layer_local,
        saliency_layer_global=saliency_layer_global,
    )
    return model, tokenizer
