#    Copyright 2023 Haotian Liu
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.


from abc import ABC, abstractmethod
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .multimodal_encoder.builder import build_vision_tower
from .multimodal_projector.builder import build_vision_projector

from llava.constants import IGNORE_INDEX, IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_PATCH_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN

from llava.mm_utils import get_anyres_image_grid_shape
import sys


class LlavaMetaModel:

    def __init__(self, config):
        super(LlavaMetaModel, self).__init__(config)

        if hasattr(config, "mm_vision_tower"):
            self.vision_tower = build_vision_tower(config, delay_load=True)
            self.mm_projector = build_vision_projector(config)

            if 'unpad' in getattr(config, 'mm_patch_merge_type', ''):
                self.image_newline = nn.Parameter(
                    torch.empty(config.hidden_size, dtype=self.dtype)
                )

    def get_vision_tower(self):
        vision_tower = getattr(self, 'vision_tower', None)
        if type(vision_tower) is list:
            vision_tower = vision_tower[0]
        return vision_tower

    def initialize_vision_modules(self, model_args, fsdp=None):
        vision_tower = model_args.vision_tower
        mm_vision_select_layer = model_args.mm_vision_select_layer
        mm_vision_select_feature = model_args.mm_vision_select_feature
        pretrain_mm_mlp_adapter = model_args.pretrain_mm_mlp_adapter
        mm_patch_merge_type = model_args.mm_patch_merge_type

        self.config.mm_vision_tower = vision_tower

        if self.get_vision_tower() is None:
            vision_tower = build_vision_tower(model_args)

            if fsdp is not None and len(fsdp) > 0:
                self.vision_tower = [vision_tower]
            else:
                self.vision_tower = vision_tower
        else:
            if fsdp is not None and len(fsdp) > 0:
                vision_tower = self.vision_tower[0]
            else:
                vision_tower = self.vision_tower
            vision_tower.load_model()

        self.config.use_mm_proj = True
        self.config.mm_projector_type = getattr(model_args, 'mm_projector_type', 'linear')
        self.config.mm_hidden_size = vision_tower.hidden_size
        self.config.mm_vision_select_layer = mm_vision_select_layer
        self.config.mm_vision_select_feature = mm_vision_select_feature
        self.config.mm_patch_merge_type = mm_patch_merge_type

        if getattr(self, 'mm_projector', None) is None:
            self.mm_projector = build_vision_projector(self.config)

            if 'unpad' in mm_patch_merge_type:
                embed_std = 1 / torch.sqrt(torch.tensor(self.config.hidden_size, dtype=self.dtype))
                self.image_newline = nn.Parameter(
                    torch.randn(self.config.hidden_size, dtype=self.dtype) * embed_std
                )
        else:
            # In case it is frozen by LoRA
            for p in self.mm_projector.parameters():
                p.requires_grad = True

        if pretrain_mm_mlp_adapter is not None:
            mm_projector_weights = torch.load(pretrain_mm_mlp_adapter, map_location='cpu')
            def get_w(weights, keyword):
                return {k.split(keyword + '.')[1]: v for k, v in weights.items() if keyword in k}

            self.mm_projector.load_state_dict(get_w(mm_projector_weights, 'mm_projector'))


def unpad_image(tensor, original_size):
    """
    Unpads a PyTorch tensor of a padded and resized image.

    Args:
    tensor (torch.Tensor): The image tensor, assumed to be in CxHxW format.
    original_size (tuple): The original size of PIL image (width, height).

    Returns:
    torch.Tensor: The unpadded image tensor.
    """
    original_width, original_height = original_size
    current_height, current_width = tensor.shape[1:]

    original_aspect_ratio = original_width / original_height
    current_aspect_ratio = current_width / current_height

    if original_aspect_ratio > current_aspect_ratio:
        scale_factor = current_width / original_width
        new_height = int(original_height * scale_factor)
        padding = (current_height - new_height) // 2
        unpadded_tensor = tensor[:, padding:current_height - padding, :]
    else:
        scale_factor = current_height / original_height
        new_width = int(original_width * scale_factor)
        padding = (current_width - new_width) // 2
        unpadded_tensor = tensor[:, :, padding:current_width - padding]

    return unpadded_tensor


class LlavaMetaForCausalLM(ABC):

    @abstractmethod
    def get_model(self):
        pass

    def get_vision_tower(self):
        return self.get_model().get_vision_tower()

    def token_merging(self, image_features, index_mask, scaling=1):
        """
        Merges non-retained tokens with their nearest retained tokens based on cosine similarity.

        Args:
            image_features (Tensor): Tensor of shape (B, N, D) where B is the batch size,
                                    N is the number of tokens, and D is the feature dimension.
            index_mask (Tensor): Binary mask of shape (B, N), where `True` means the token is retained,
                                and `False` means the token is not retained.

        Returns:
            merged_features (Tensor): Tensor of shape (B, N, D) where N is the number of tokens
                                    and D is the feature dimension. The merged features are
                                    the average of the retained token and the non-retained tokens.
        """
        B, N, D = image_features.shape
        T = index_mask.sum(dim=1)  # Number of retained tokens for each batch

        # Initialize the merged_features tensor
        merged_features = []
        
        # Use boolean indexing to directly select retained and non-retained tokens
        retained_tokens = []
        non_retained_tokens = []

        for b in range(B):
            retained_tokens.append(image_features[b][index_mask[b]])  # Select tokens where mask is True
            non_retained_tokens.append(image_features[b][~index_mask[b]])

        # Stack them into tensors
        retained_tokens = torch.stack(retained_tokens, dim=0)  # (B, T, D)
        non_retained_tokens = torch.stack(non_retained_tokens, dim=0)  # (B, N - T, D)
        
        if non_retained_tokens.shape[1] == 0:
            return image_features

        cosine_sim = F.cosine_similarity(non_retained_tokens.unsqueeze(2), retained_tokens.unsqueeze(1), dim=3)
        nearest_token_indices = cosine_sim.argmax(dim=2)  # (B, N - T)
        # Track how many non-retained tokens merge with each retained token
        merge_count = torch.zeros(B, T[0], device=image_features.device, dtype=torch.int)
        # Merge tokens by averaging
        merged_features = torch.zeros_like(retained_tokens)  # (B, T, D)
        merged_features += retained_tokens * scaling
        # Process each non-retained token and add it to its nearest retained token
        expanded_indices = nearest_token_indices  # Shape: [B, N - T]
        merged_features.scatter_add_(1, nearest_token_indices.unsqueeze(-1).expand(-1, -1, D), non_retained_tokens)
        merge_count.scatter_add_(1, expanded_indices, torch.ones_like(expanded_indices, dtype=merge_count.dtype))
        # print(merge_count)

        # Normalize the retained tokens by the number of non-retained tokens merging with them
        merged_features /= (scaling + merge_count.unsqueeze(2))
        for b in range(B):
            # Replace the non-retained tokens with the merged features
            image_features[b, index_mask[b]] = merged_features[b]
        
        return image_features

    def window_cls_selection(self, image_attentions, visual_token_num, window_size=6):
        '''
        Input:
            image_attentions: Tensor of shape (B, N), where N is typically 576 (24x24)
            visual_token_num: int, T - total number of tokens to select
            window_size: int, size of square window (default: 6)

        Output:
            token_indices: Tensor of shape (B, T), indices of top tokens selected from each window

        Description:
            Reshape image_attentions to (B, 24, 24), divide into non-overlapping windows of size window_size x window_size,
            allocate per-window token budget proportional to window attention sum (content-adaptive),
            select top-k tokens with highest attention from each window.
        '''
        B, N = image_attentions.shape
        assert N == 24 * 24, "image_attentions must be of shape (B, 576)"
        H = W = 24

        attn_map = image_attentions.view(B, H, W)

        num_windows_h = H // window_size
        num_windows_w = W // window_size
        total_windows = num_windows_h * num_windows_w
        win_area = window_size * window_size

        # Never request more tokens than exist (top-up below assumes uniqueness).
        visual_token_num = min(int(visual_token_num), N)

        token_indices = []

        for b in range(B):
            # Compute per-window attention sum for adaptive budget allocation
            win_sums = attn_map[b].unfold(0, window_size, window_size) \
                                   .unfold(1, window_size, window_size) \
                                   .reshape(total_windows, -1).sum(dim=1).float()  # (W,)

            # Proportional budget: floor + remainder assigned to highest-fraction windows
            raw = win_sums / win_sums.sum() * visual_token_num
            budgets = raw.floor().long()
            remainder = int(visual_token_num - budgets.sum().item())
            if remainder > 0:
                _, top_idx = torch.topk(raw - budgets.float(), remainder)
                budgets[top_idx] += 1
            # Safety: clamp to window capacity
            budgets = budgets.clamp(max=win_area)

            indices_b = []
            seen = set()
            win_idx = 0
            for i in range(num_windows_h):
                for j in range(num_windows_w):
                    window = attn_map[b, i*window_size:(i+1)*window_size,
                                         j*window_size:(j+1)*window_size]
                    window_flat = window.reshape(-1)
                    k = int(budgets[win_idx].item())
                    if k > 0:
                        topk_indices = torch.topk(window_flat, k).indices
                        for idx in topk_indices:
                            dy, dx = divmod(idx.item(), window_size)
                            global_index = (i * window_size + dy) * W + (j * window_size + dx)
                            indices_b.append(global_index)
                            seen.add(global_index)
                    win_idx += 1

            # Top-up: clamping per-window budgets to win_area can leave the total
            # below visual_token_num (e.g. concentrated attention saturates one
            # window). Fill the deficit from the globally-highest-attention patches
            # not yet selected so every batch element returns exactly
            # visual_token_num indices (otherwise torch.tensor below is ragged).
            if len(indices_b) < visual_token_num:
                global_order = torch.topk(image_attentions[b], N).indices.tolist()
                for gi in global_order:
                    if gi not in seen:
                        indices_b.append(gi)
                        seen.add(gi)
                        if len(indices_b) >= visual_token_num:
                            break
            token_indices.append(indices_b)

        token_indices = torch.tensor(token_indices, device=image_attentions.device)
        return token_indices

    def encode_images_with_anchor(self, images):
        """VE-stage spatial-anchor + local-evidence-closure aggregation.

        Replaces PIO's window_cls_selection + token_merging with anchor
        selection (region-complete) and closure-residual aggregation.

        Returns the same (image_features [B, N, D_llm], index_mask [B, N],
        image_attns) contract as `encode_images`. Non-anchor positions in
        `image_features` are zero and `index_mask` is False there, so the
        downstream spatial-unpad branch in
        `prepare_inputs_labels_for_multimodal` keeps working unchanged.
        """
        from .spatial_anchor import spatial_anchor_aggregate

        vt = self.get_model().get_vision_tower()
        patch_features, cls_attention, sim_hidden = vt.forward_with_anchor(images)
        # patch_features: (B, N, D_clip); cls_attention: (B, N); sim_hidden: (B, N, D_clip)

        B, N, _ = patch_features.shape
        visual_token_num = self.get_visual_token_num()

        if visual_token_num == 576:
            image_features = self.get_model().mm_projector(patch_features)
            index_mask = torch.ones(B, N, dtype=torch.bool, device=patch_features.device)
            return image_features, index_mask, cls_attention

        locality_radius = getattr(self, "locality_radius", math.sqrt(280))
        anchor_features, anchor_idx = spatial_anchor_aggregate(
            patch_features=patch_features,
            patch_features_for_sim=sim_hidden,
            saliency=cls_attention,
            grid_shape=(24, 24),
            num_anchors=visual_token_num,
            locality_radius=locality_radius,
        )
        # anchor_features: (B, K, D_clip), anchor_idx: (B, K) sorted
        anchor_features = self.get_model().mm_projector(anchor_features)  # (B, K, D_llm)
        K, D = anchor_features.shape[1], anchor_features.shape[2]

        image_features = torch.zeros(
            B, N, D, device=anchor_features.device, dtype=anchor_features.dtype
        )
        image_features.scatter_(
            1,
            anchor_idx.unsqueeze(-1).expand(-1, -1, D),
            anchor_features,
        )

        index_mask = torch.zeros(B, N, dtype=torch.bool, device=patch_features.device)
        index_mask.scatter_(1, anchor_idx, True)

        return image_features, index_mask, cls_attention

    def _maybe_compute_prompt_pool(self, input_ids, attention_mask):
        """Stash a pooled prompt embedding for the prompt-aware VE stage.

        No-op unless `use_prompt_aware` is set. Mean-pools the LLM input
        embeddings of the non-image (text) tokens, per sample, and stores the
        result on `self._prompt_pool` with shape (B, D). Read by
        `encode_images_with_prompt_aware`. Leaves all other VE paths untouched.
        """
        if not getattr(self, "use_prompt_aware", False):
            return
        if input_ids is None:
            self._prompt_pool = None
            return

        embed = self.get_model().embed_tokens
        hidden_size = self.get_model().config.hidden_size
        pools = []
        for b in range(input_ids.shape[0]):
            ids = input_ids[b]
            text_mask = ids != IMAGE_TOKEN_INDEX
            if attention_mask is not None:
                text_mask = text_mask & attention_mask[b].bool()
            text_ids = ids[text_mask]
            if text_ids.numel() == 0:
                pools.append(torch.zeros(hidden_size, device=ids.device, dtype=embed.weight.dtype))
                continue
            pools.append(embed(text_ids).mean(dim=0))   # (D,)
        self._prompt_pool = torch.stack(pools, dim=0)    # (B, D)

    def _decode_question(self, ids):
        """Recover the question string from a (image-token-containing) id row."""
        tok = getattr(self, "_hf_tokenizer", None)
        if tok is None:
            return ""
        text_ids = ids[ids != IMAGE_TOKEN_INDEX]
        text_ids = text_ids[text_ids >= 0]
        try:
            text = tok.decode(text_ids, skip_special_tokens=True)
        except Exception:
            return ""
        # Vicuna template: "... USER: <q> ASSISTANT:". Pull out the user turn.
        if "USER:" in text:
            text = text.split("USER:")[-1]
        if "ASSISTANT:" in text:
            text = text.split("ASSISTANT:")[0]
        return text.strip()

    def _maybe_compute_question_relevance(self, input_ids, attention_mask, images):
        """Stash a (B, N) SigLIP question-relevance map for the global scan.

        No-op unless `use_siglip_relevance` / a siglip* scoring mode is requested.
        Builds the external SigLIP scorer lazily, decodes the question per sample,
        and scores each patch on the 24x24 CLIP grid. On any failure it degrades
        to None so the global scan runs unchanged. Only the square single-image
        path (LLaVA-1.5, 4D image tensor) is handled; otherwise relevance=None.
        """
        self._question_relevance = None
        want = getattr(self, "use_siglip_relevance", False) or \
            getattr(self, "global_scoring", "spatial") in ("siglip", "siglip_cov")
        if not want or input_ids is None:
            return
        if not torch.is_tensor(images) or images.ndim != 4:
            return
        try:
            if getattr(self, "_siglip_scorer", None) is None:
                from llava.model.siglip_relevance import SigLIPRelevanceScorer
                self._siglip_scorer = SigLIPRelevanceScorer(
                    model_path=getattr(self, "siglip_model_path",
                                       "google/siglip-so400m-patch14-384"),
                    device=images.device,
                    dtype=images.dtype if images.dtype.is_floating_point else torch.float16,
                    text_mode=getattr(self, "siglip_text_mode", "token_max"),
                )
            questions = [self._decode_question(input_ids[b]) for b in range(input_ids.shape[0])]
            self._question_relevance = self._siglip_scorer.relevance(
                images, questions, grid_hw=(24, 24)
            )  # (B, 576) in [0, 1]
        except Exception as e:  # degrade gracefully
            print(f"[siglip-relevance] disabled this batch ({type(e).__name__}: {e})")
            self._question_relevance = None

    def encode_images_with_prompt_aware(self, images):
        """VE-stage Prompt-aware Visual Selection with token merging.

        Independent alternative to `encode_images` / `encode_images_with_anchor`,
        enabled by `use_prompt_aware`. Keeps a prompt-relevant + diversity subset
        of visual tokens; non-selected tokens are merged into their cosine-nearest
        selected neighbour (PIO-style token_merging) before being dropped, so their
        information is folded into the retained features rather than discarded.
        Returns the same (image_features [B, N, D_llm], index_mask [B, N],
        image_attns [B, N]) contract so downstream stages are unchanged.
        """
        from .prompt_aware_selection import prompt_aware_select_indices

        image_features, image_attentions = self.get_model().get_vision_tower()(images)
        image_attentions = image_attentions.mean(dim=2)            # (L, B, N)
        B, N = image_features.shape[:2]
        visual_token_num = self.get_visual_token_num()
        image_attns = image_attentions[-2]                         # (B, N)

        # Project first: relevance is scored in the LLM embedding space, i.e. the
        # same space the pooled prompt embedding lives in.
        image_features = self.get_model().mm_projector(image_features)   # (B, N, D)

        if visual_token_num == 576:
            index_mask = torch.ones(B, N, dtype=torch.bool, device=image_features.device)
            return image_features, index_mask, image_attns

        prompt_pool = getattr(self, "_prompt_pool", None)
        if prompt_pool is None:
            raise RuntimeError(
                "use_prompt_aware is enabled but no pooled prompt embedding is "
                "available. Ensure prepare_inputs_labels_for_multimodal(_x) ran "
                "with this flag so `_maybe_compute_prompt_pool` was called."
            )
        core_ratio = getattr(self, "prompt_aware_core_ratio", 0.6)

        index_mask = torch.zeros(B, N, dtype=torch.bool, device=image_features.device)
        for b in range(B):
            # Per-sample prompt; broadcast the (single) prompt across image tiles.
            q_b = prompt_pool[min(b, prompt_pool.shape[0] - 1)].to(image_features.device)
            keep = prompt_aware_select_indices(
                image_features[b], q_b, budget=visual_token_num, core_ratio=core_ratio,
            )
            index_mask[b, keep] = True

        # Merge non-selected tokens into their cosine-nearest selected neighbour,
        # then zero the non-selected positions so the downstream hard-index works.
        image_features = self.token_merging(image_features, index_mask, scaling=1)
        image_features = image_features.masked_fill(~index_mask.unsqueeze(-1), 0.0)
        return image_features, index_mask, image_attns

    def encode_images(self, images):
        if getattr(self, "use_prompt_aware", False):
            return self.encode_images_with_prompt_aware(images)
        if getattr(self, "use_spatial_anchor", False):
            return self.encode_images_with_anchor(images)
        image_features, image_attentions = self.get_model().get_vision_tower()(images) # (B, N, C), (B, M, N) = (1, 576, 1024), (24, 1, 16, 576)
        image_attentions = image_attentions.mean(dim=2) # (24, 1, 576)
        B, N = image_features.shape[:2]
        visual_token_num = self.get_visual_token_num() # T

        # Retain all the tokens if visual_token_num is 576
        if visual_token_num == 576:
            index_mask = torch.ones(B, N, dtype=torch.bool, device=image_features.device)
            image_features = self.get_model().mm_projector(image_features) # (B, N, D)
            return image_features, index_mask, image_attentions[-2]

        # Global and Local Scan with k-Median inspired global scoring
        image_attentions_deep = image_attentions[-2]
        global_scoring = getattr(self, "global_scoring", "spatial")  # "spatial" | "feat"
        global_only = getattr(self, "global_only", False)

        # External SigLIP question-relevance prior for the global scan (optional).
        # rel: (B, N) in [0, 1]. Two usage modes:
        #   - global_scoring == "siglip": PURE alignment — the global step ranks
        #     by relevance alone, discarding deep-attention / coverage-gap.
        #   - otherwise (with relevance present): multiplicative reweight
        #     (1 + w*rel) layered on top of the feat/spatial global score.
        question_rel = getattr(self, "_question_relevance", None)
        siglip_weight = float(getattr(self, "siglip_weight", 1.0))
        has_rel = question_rel is not None and question_rel.shape == (B, N)
        if has_rel:
            question_rel = question_rel.to(image_features.device).float()
        # siglip      : pure question-alignment (align only)
        # siglip_cov  : question-alignment × feature coverage gap (align × cov_gap)
        pure_siglip = (global_scoring == "siglip") and has_rel
        cov_siglip = (global_scoring == "siglip_cov") and has_rel
        # Additive (1 + w*rel) reweight only applies to feat/spatial modes — the
        # siglip* modes consume relevance directly, so no extra reweight there.
        _siglip_mode = global_scoring in ("siglip", "siglip_cov")
        rel_mod = (1.0 + siglip_weight * question_rel) if (has_rel and not _siglip_mode) else None

        if global_only:
            # Skip local scan; apply global scoring to all tokens with full budget.
            if pure_siglip:
                # Pure question-alignment: rank by SigLIP relevance alone.
                global_score = question_rel.clone()
            elif cov_siglip:
                # align × coverage_gap with the highest-relevance token as the seed.
                feat_norm = F.normalize(image_features.float(), dim=-1)
                coverage_gap = torch.zeros(B, N, device=image_features.device)
                for b in range(B):
                    seed_idx = question_rel[b].argmax().unsqueeze(0)
                    seed_feat = feat_norm[b, seed_idx]
                    max_cos = (feat_norm[b] @ seed_feat.T).max(dim=-1).values
                    coverage_gap[b] = 1.0 - max_cos
                global_score = question_rel * coverage_gap
            else:
                global_score = image_attentions_deep.clone()
                if global_scoring == "feat":
                    feat_norm = F.normalize(image_features.float(), dim=-1)
                    coverage_gap = torch.zeros(B, N, device=image_features.device)
                    for b in range(B):
                        # Use the single highest-attention token as the seed for coverage gap
                        seed_idx = image_attentions_deep[b].argmax().unsqueeze(0)
                        seed_feat = feat_norm[b, seed_idx]
                        max_cos = (feat_norm[b] @ seed_feat.T).max(dim=-1).values
                        coverage_gap[b] = 1.0 - max_cos
                    global_score = image_attentions_deep * coverage_gap
                if rel_mod is not None:
                    global_score = global_score * rel_mod
            token_indices = torch.topk(global_score, k=visual_token_num, dim=1)[1]
        else:
            image_attentions_shallow = image_attentions[5]

            global_ratio = 0.5
            local_ratio = 1 - global_ratio
            local_budget = int(visual_token_num * local_ratio)
            global_budget = visual_token_num - local_budget

            # Local step: window top-k on shallow attention (spatial coverage)
            local_indices = self.window_cls_selection(
                image_attentions_shallow, local_budget, window_size=6
            )

            attn_residual = image_attentions_deep.clone()
            for b in range(B):
                attn_residual[b, local_indices[b]] = 0               # mask already-selected

            if pure_siglip:
                # Pure question-alignment for the global step: rank remaining
                # (non-local) tokens by SigLIP relevance alone. Zero out the
                # already-picked local tokens so they aren't re-selected.
                global_score = question_rel.clone()
                for b in range(B):
                    global_score[b, local_indices[b]] = 0
            elif cov_siglip:
                # align × coverage_gap: question-relevant AND non-redundant w.r.t.
                # the already-selected (local) set. Replaces deep-attention saliency
                # with SigLIP question relevance, keeps D(F)'s de-redundancy term.
                feat_norm = F.normalize(image_features.float(), dim=-1)  # (B, N, D_clip)
                coverage_gap = torch.zeros(B, N, device=image_features.device)
                for b in range(B):
                    local_feat = feat_norm[b, local_indices[b]]
                    max_cos = (feat_norm[b] @ local_feat.T).max(dim=-1).values
                    coverage_gap[b] = 1.0 - max_cos
                global_score = question_rel * coverage_gap
                for b in range(B):
                    global_score[b, local_indices[b]] = 0
            elif global_scoring == "feat":
                # D(F): deep saliency × feature coverage gap (1 - max_cos)
                feat_norm = F.normalize(image_features.float(), dim=-1)  # (B, N, D_clip)
                coverage_gap = torch.zeros(B, N, device=image_features.device)
                for b in range(B):
                    local_feat = feat_norm[b, local_indices[b]]
                    max_cos = (feat_norm[b] @ local_feat.T).max(dim=-1).values
                    coverage_gap[b] = 1.0 - max_cos
                global_score = attn_residual * coverage_gap
            else:
                # Spatial: deep saliency × min L2 distance to nearest local patch
                H_grid = W_grid = 24
                rows = torch.arange(H_grid, device=image_features.device).repeat_interleave(W_grid).float()
                cols = torch.arange(W_grid, device=image_features.device).repeat(H_grid).float()
                coords = torch.stack([rows / H_grid, cols / W_grid], dim=-1)  # (576, 2)
                dist_to_local = torch.zeros(B, N, device=image_features.device)
                for b in range(B):
                    local_coords = coords[local_indices[b]]
                    dists = torch.cdist(coords.unsqueeze(0), local_coords.unsqueeze(0)).squeeze(0)
                    dist_to_local[b] = dists.min(dim=-1).values
                global_score = attn_residual * dist_to_local

            # Question-relevance reweight on the global step only (local step keeps
            # its spatial-coverage role unchanged). Skipped in pure_siglip mode.
            if rel_mod is not None:
                global_score = global_score * rel_mod

            global_indices = torch.topk(global_score, k=global_budget, dim=1)[1]
            token_indices = torch.cat((local_indices, global_indices), dim=1)
        
        # Generate index mask
        index_mask = torch.zeros(B, N, dtype=torch.bool, device=image_features.device) # (B, N)
        index_mask.scatter_(1, token_indices, True) # (B, N)

        image_features = self.get_model().mm_projector(image_features) # (B, N, D)

        # Merge all other tokens into the selected tokens
        image_features = self.token_merging(image_features, index_mask, scaling=1) # (B, N, D)
        image_attentions = image_attentions[-2]

        return image_features, index_mask, image_attentions

    def prepare_inputs_labels_for_multimodal(
        self, input_ids, position_ids, attention_mask, past_key_values, labels,
        images, image_sizes=None
    ):
        vision_tower = self.get_vision_tower()
        if vision_tower is None or images is None or input_ids.shape[1] == 1:
            return input_ids, position_ids, attention_mask, past_key_values, None, labels

        self._maybe_compute_prompt_pool(input_ids, attention_mask)
        self._maybe_compute_question_relevance(input_ids, attention_mask, images)

        if type(images) is list or images.ndim == 5:
            if type(images) is list:
                images = [x.unsqueeze(0) if x.ndim == 3 else x for x in images]
            concat_images = torch.cat([image for image in images], dim=0)
            image_features, index_masks, image_attns = self.encode_images(concat_images)
            split_sizes = [image.shape[0] for image in images]
            image_features = torch.split(image_features, split_sizes, dim=0)
            index_masks = torch.split(index_masks, split_sizes, dim=0)
            mm_patch_merge_type = getattr(self.config, 'mm_patch_merge_type', 'flat')
            # print(f"mm_patch_merge_type: {mm_patch_merge_type}")
            mm_patch_merge_type = 'spatial_unpad'  # only support 'spatial' and 'spatial_unpad'
            image_aspect_ratio = getattr(self.config, 'image_aspect_ratio', 'square')
            if mm_patch_merge_type == 'flat':
                image_features = [x.flatten(0, 1) for x in image_features]
                index_masks = [x.flatten(0, 1) for x in index_masks]
            elif mm_patch_merge_type.startswith('spatial'):
                new_image_features = []
                for image_idx, (image_feature, index_mask) in enumerate(zip(image_features, index_masks)):
                    if image_feature.shape[0] > 1:
                        base_image_feature = image_feature[0]
                        base_index_mask = index_mask[0]
                        image_feature = image_feature[1:] # [2, 576, 4096]
                        index_mask = index_mask[1:]
                        height = width = self.get_vision_tower().num_patches_per_side
                        assert height * width == base_image_feature.shape[0]
                        if image_aspect_ratio == 'anyres':
                            num_patch_width, num_patch_height = get_anyres_image_grid_shape(image_sizes[image_idx], self.config.image_grid_pinpoints, self.get_vision_tower().config.image_size)
                            image_feature = image_feature.view(num_patch_height, num_patch_width, height, width, -1)
                            index_mask = index_mask.view(num_patch_height, num_patch_width, height, width)
                        else:
                            raise NotImplementedError
                        if 'unpad' in mm_patch_merge_type:
                            image_feature = image_feature.permute(4, 0, 2, 1, 3).contiguous()
                            index_mask = index_mask.permute(0, 2, 1, 3).contiguous().unsqueeze(0)
                            image_feature = image_feature.flatten(1, 2).flatten(2, 3)
                            index_mask = index_mask.flatten(1, 2).flatten(2, 3)
                            image_feature = unpad_image(image_feature, image_sizes[image_idx])
                            index_mask = unpad_image(index_mask, image_sizes[image_idx])
                            image_feature = torch.cat((
                                image_feature,
                                self.model.image_newline[:, None, None].expand(*image_feature.shape[:-1], 1).to(image_feature.device)
                            ), dim=-1)
                            index_mask = torch.cat((
                                index_mask,
                                torch.ones(*index_mask.shape[:-1], 1, dtype=torch.bool).to(index_mask.device)
                            ), dim=-1)
                            image_feature = image_feature.flatten(1, 2).transpose(0, 1)
                            index_mask = index_mask.flatten(1, 2).squeeze(0)
                            image_feature = image_feature[index_mask]
                        else:
                            image_feature = image_feature.permute(0, 2, 1, 3, 4).contiguous()
                            index_mask = index_mask.permute(0, 2, 1, 3).contiguous()
                            image_feature = image_feature.flatten(0, 3)
                            index_mask = index_mask.flatten(0, 3)
                            image_feature = image_feature[index_mask]
                        base_image_feature = base_image_feature[base_index_mask]
                        image_feature = torch.cat((base_image_feature, image_feature), dim=0)
                    else:
                        image_feature = image_feature[0]
                        index_mask = index_mask[0]
                        if 'unpad' in mm_patch_merge_type:
                            image_feature = torch.cat((
                                image_feature,
                                self.model.image_newline[None].to(image_feature.device)
                            ), dim=0)
                            index_mask = torch.cat((
                                index_mask,
                                torch.ones(1, dtype=torch.bool).to(index_mask.device)
                            ), dim=0)
                        image_feature = image_feature[index_mask]
                    new_image_features.append(image_feature)
                image_features = new_image_features
            else:
                raise ValueError(f"Unexpected mm_patch_merge_type: {self.config.mm_patch_merge_type}")
        else:
            image_features, index_masks, image_attns = self.encode_images(images)
            new_image_features = []
            for image_feature, index_mask in zip(image_features, index_masks):
                image_feature = image_feature[index_mask]
                new_image_features.append(image_feature)
            image_features = torch.stack(new_image_features, dim=0)

        # TODO: image start / end is not implemented here to support pretraining.
        if getattr(self.config, 'tune_mm_mlp_adapter', False) and getattr(self.config, 'mm_use_im_start_end', False):
            raise NotImplementedError

        # Let's just add dummy tensors if they do not exist,
        # it is a headache to deal with None all the time.
        # But it is not ideal, and if you have a better idea,
        # please open an issue / submit a PR, thanks.
        _labels = labels
        _position_ids = position_ids
        _attention_mask = attention_mask
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
        else:
            attention_mask = attention_mask.bool()
        if position_ids is None:
            position_ids = torch.arange(0, input_ids.shape[1], dtype=torch.long, device=input_ids.device)
        if labels is None:
            labels = torch.full_like(input_ids, IGNORE_INDEX)

        # remove the padding using attention_mask -- FIXME
        _input_ids = input_ids
        input_ids = [cur_input_ids[cur_attention_mask] for cur_input_ids, cur_attention_mask in zip(input_ids, attention_mask)]
        labels = [cur_labels[cur_attention_mask] for cur_labels, cur_attention_mask in zip(labels, attention_mask)]

        new_input_embeds = []
        new_labels = []
        cur_image_idx = 0
        for batch_idx, cur_input_ids in enumerate(input_ids):
            num_images = (cur_input_ids == IMAGE_TOKEN_INDEX).sum()
            if num_images == 0:
                cur_image_features = image_features[cur_image_idx]
                cur_input_embeds_1 = self.get_model().embed_tokens(cur_input_ids)
                cur_input_embeds = torch.cat([cur_input_embeds_1, cur_image_features[0:0]], dim=0)
                new_input_embeds.append(cur_input_embeds)
                new_labels.append(labels[batch_idx])
                cur_image_idx += 1
                continue

            image_token_indices = [-1] + torch.where(cur_input_ids == IMAGE_TOKEN_INDEX)[0].tolist() + [cur_input_ids.shape[0]]
            cur_input_ids_noim = []
            cur_labels = labels[batch_idx]
            cur_labels_noim = []
            for i in range(len(image_token_indices) - 1):
                cur_input_ids_noim.append(cur_input_ids[image_token_indices[i]+1:image_token_indices[i+1]])
                cur_labels_noim.append(cur_labels[image_token_indices[i]+1:image_token_indices[i+1]])
            split_sizes = [x.shape[0] for x in cur_labels_noim]
            cur_input_embeds = self.get_model().embed_tokens(torch.cat(cur_input_ids_noim))
            cur_input_embeds_no_im = torch.split(cur_input_embeds, split_sizes, dim=0)
            cur_new_input_embeds = []
            cur_new_labels = []

            for i in range(num_images + 1):
                cur_new_input_embeds.append(cur_input_embeds_no_im[i])
                cur_new_labels.append(cur_labels_noim[i])
                if i < num_images:
                    cur_image_features = image_features[cur_image_idx]
                    cur_image_idx += 1
                    cur_new_input_embeds.append(cur_image_features)
                    cur_new_labels.append(torch.full((cur_image_features.shape[0],), IGNORE_INDEX, device=cur_labels.device, dtype=cur_labels.dtype))

            cur_new_input_embeds = [x.to(self.device) for x in cur_new_input_embeds]

            cur_new_input_embeds = torch.cat(cur_new_input_embeds)
            cur_new_labels = torch.cat(cur_new_labels)

            new_input_embeds.append(cur_new_input_embeds)
            new_labels.append(cur_new_labels)

        # Truncate sequences to max length as image embeddings can make the sequence longer
        tokenizer_model_max_length = getattr(self.config, 'tokenizer_model_max_length', None)
        if tokenizer_model_max_length is not None:
            new_input_embeds = [x[:tokenizer_model_max_length] for x in new_input_embeds]
            new_labels = [x[:tokenizer_model_max_length] for x in new_labels]

        # Combine them
        max_len = max(x.shape[0] for x in new_input_embeds)
        batch_size = len(new_input_embeds)

        new_input_embeds_padded = []
        new_labels_padded = torch.full((batch_size, max_len), IGNORE_INDEX, dtype=new_labels[0].dtype, device=new_labels[0].device)
        attention_mask = torch.zeros((batch_size, max_len), dtype=attention_mask.dtype, device=attention_mask.device)
        position_ids = torch.zeros((batch_size, max_len), dtype=position_ids.dtype, device=position_ids.device)

        for i, (cur_new_embed, cur_new_labels) in enumerate(zip(new_input_embeds, new_labels)):
            cur_len = cur_new_embed.shape[0]
            if getattr(self.config, 'tokenizer_padding_side', 'right') == "left":
                new_input_embeds_padded.append(torch.cat((
                    torch.zeros((max_len - cur_len, cur_new_embed.shape[1]), dtype=cur_new_embed.dtype, device=cur_new_embed.device),
                    cur_new_embed
                ), dim=0))
                if cur_len > 0:
                    new_labels_padded[i, -cur_len:] = cur_new_labels
                    attention_mask[i, -cur_len:] = True
                    position_ids[i, -cur_len:] = torch.arange(0, cur_len, dtype=position_ids.dtype, device=position_ids.device)
            else:
                new_input_embeds_padded.append(torch.cat((
                    cur_new_embed,
                    torch.zeros((max_len - cur_len, cur_new_embed.shape[1]), dtype=cur_new_embed.dtype, device=cur_new_embed.device)
                ), dim=0))
                if cur_len > 0:
                    new_labels_padded[i, :cur_len] = cur_new_labels
                    attention_mask[i, :cur_len] = True
                    position_ids[i, :cur_len] = torch.arange(0, cur_len, dtype=position_ids.dtype, device=position_ids.device)

        new_input_embeds = torch.stack(new_input_embeds_padded, dim=0)

        if _labels is None:
            new_labels = None
        else:
            new_labels = new_labels_padded

        if _attention_mask is None:
            attention_mask = None
        else:
            attention_mask = attention_mask.to(dtype=_attention_mask.dtype)

        if _position_ids is None:
            position_ids = None

        return None, position_ids, attention_mask, past_key_values, new_input_embeds, new_labels

    def prepare_inputs_labels_for_multimodal_x(
        self, input_ids, position_ids, attention_mask, past_key_values, labels,
        images, image_sizes=None
    ):
        vision_tower = self.get_vision_tower()
        if vision_tower is None or images is None or input_ids.shape[1] == 1:
            return input_ids, position_ids, attention_mask, past_key_values, None, labels

        self._maybe_compute_prompt_pool(input_ids, attention_mask)
        self._maybe_compute_question_relevance(input_ids, attention_mask, images)

        if type(images) is list or images.ndim == 5:
            if type(images) is list:
                images = [x.unsqueeze(0) if x.ndim == 3 else x for x in images]
            concat_images = torch.cat([image for image in images], dim=0)
            image_features, index_masks, image_attns = self.encode_images(concat_images)
            split_sizes = [image.shape[0] for image in images]
            image_features = torch.split(image_features, split_sizes, dim=0)
            index_masks = torch.split(index_masks, split_sizes, dim=0)
            mm_patch_merge_type = getattr(self.config, 'mm_patch_merge_type', 'flat')
            # mm_patch_merge_type = 'spatial_unpad' # Uncomment this line for LLaVA-Next
            image_aspect_ratio = getattr(self.config, 'image_aspect_ratio', 'square')
            if mm_patch_merge_type == 'flat':
                image_features = [x.flatten(0, 1) for x in image_features]
                index_masks = [x.flatten(0, 1) for x in index_masks]
            elif mm_patch_merge_type.startswith('spatial'):
                new_image_features = []
                for image_idx, (image_feature, index_mask) in enumerate(zip(image_features, index_masks)):
                    if image_feature.shape[0] > 1:
                        base_image_feature = image_feature[0]
                        base_index_mask = index_mask[0]
                        image_feature = image_feature[1:]
                        index_mask = index_mask[1:]
                        height = width = self.get_vision_tower().num_patches_per_side
                        assert height * width == base_image_feature.shape[0]
                        if image_aspect_ratio == 'anyres':
                            num_patch_width, num_patch_height = get_anyres_image_grid_shape(image_sizes[image_idx], self.config.image_grid_pinpoints, self.get_vision_tower().config.image_size)
                            image_feature = image_feature.view(num_patch_height, num_patch_width, height, width, -1)
                            index_mask = index_mask.view(num_patch_height, num_patch_width, height, width)
                        else:
                            raise NotImplementedError
                        if 'unpad' in mm_patch_merge_type:
                            image_feature = image_feature.permute(4, 0, 2, 1, 3).contiguous()
                            index_mask = index_mask.permute(0, 2, 1, 3).contiguous().unsqueeze(0)
                            image_feature = image_feature.flatten(1, 2).flatten(2, 3)
                            index_mask = index_mask.flatten(1, 2).flatten(2, 3)
                            image_feature = unpad_image(image_feature, image_sizes[image_idx])
                            index_mask = unpad_image(index_mask, image_sizes[image_idx])
                            image_feature = torch.cat((
                                image_feature,
                                self.model.image_newline[:, None, None].expand(*image_feature.shape[:-1], 1).to(image_feature.device)
                            ), dim=-1)
                            index_mask = torch.cat((
                                index_mask,
                                torch.ones(*index_mask.shape[:-1], 1, dtype=torch.bool).to(index_mask.device)
                            ), dim=-1)
                            image_feature = image_feature.flatten(1, 2).transpose(0, 1)
                            index_mask = index_mask.flatten(1, 2).squeeze(0)
                            image_feature = image_feature[index_mask]
                        else:
                            image_feature = image_feature.permute(0, 2, 1, 3, 4).contiguous()
                            index_mask = index_mask.permute(0, 2, 1, 3).contiguous()
                            image_feature = image_feature.flatten(0, 3)
                            index_mask = index_mask.flatten(0, 3)
                            image_feature = image_feature[index_mask]
                        base_image_feature = base_image_feature[base_index_mask]
                        image_feature = torch.cat((base_image_feature, image_feature), dim=0)
                    else:
                        image_feature = image_feature[0]
                        index_mask = index_mask[0]
                        if 'unpad' in mm_patch_merge_type:
                            image_feature = torch.cat((
                                image_feature,
                                self.model.image_newline[None].to(image_feature.device)
                            ), dim=0)
                            index_mask = torch.cat((
                                index_mask,
                                torch.ones(1, dtype=torch.bool).to(index_mask.device)
                            ), dim=0)
                        image_feature = image_feature[index_mask]
                    new_image_features.append(image_feature)
                image_features = new_image_features
            else:
                raise ValueError(f"Unexpected mm_patch_merge_type: {self.config.mm_patch_merge_type}")
        else:
            image_features, index_masks, image_attns = self.encode_images(images)
            new_image_features = []
            for image_feature, index_mask in zip(image_features, index_masks):
                image_feature = image_feature[index_mask]
                new_image_features.append(image_feature)
            image_features = torch.stack(new_image_features, dim=0)

        # TODO: image start / end is not implemented here to support pretraining.
        if getattr(self.config, 'tune_mm_mlp_adapter', False) and getattr(self.config, 'mm_use_im_start_end', False):
            raise NotImplementedError

        # Let's just add dummy tensors if they do not exist,
        # it is a headache to deal with None all the time.
        # But it is not ideal, and if you have a better idea,
        # please open an issue / submit a PR, thanks.
        _labels = labels
        _position_ids = position_ids
        _attention_mask = attention_mask
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
        else:
            attention_mask = attention_mask.bool()
        if position_ids is None:
            position_ids = torch.arange(0, input_ids.shape[1], dtype=torch.long, device=input_ids.device)
        if labels is None:
            labels = torch.full_like(input_ids, IGNORE_INDEX)

        # remove the padding using attention_mask -- FIXME
        _input_ids = input_ids
        input_ids = [cur_input_ids[cur_attention_mask] for cur_input_ids, cur_attention_mask in zip(input_ids, attention_mask)]
        labels = [cur_labels[cur_attention_mask] for cur_labels, cur_attention_mask in zip(labels, attention_mask)]

        new_input_embeds = []
        new_labels = []
        image_token_posi = []
        prompt_len = []
        cur_image_idx = 0
        for batch_idx, cur_input_ids in enumerate(input_ids):
            # record image position for further dropping
            num_images = (cur_input_ids == IMAGE_TOKEN_INDEX).sum()
            image_index = torch.where(cur_input_ids == IMAGE_TOKEN_INDEX)[0].tolist()
            if image_index == []:
                image_token_posi.append(-1)
            else:
                image_token_posi.append(image_index[0])
            

            # record input instruction length in inference mode
            if not self.training:  
                if image_index == []:
                    prompt_len.append(cur_input_ids.shape[0])
                else:
                    prompt_len.append(cur_input_ids.shape[0] - 1)   # consider image place holder
                                

            num_images = (cur_input_ids == IMAGE_TOKEN_INDEX).sum()
            if num_images == 0:
                cur_image_features = image_features[cur_image_idx]
                cur_input_embeds_1 = self.get_model().embed_tokens(cur_input_ids)
                cur_input_embeds = torch.cat([cur_input_embeds_1, cur_image_features[0:0]], dim=0)
                new_input_embeds.append(cur_input_embeds)
                new_labels.append(labels[batch_idx])
                cur_image_idx += 1
                continue

            image_token_indices = [-1] + torch.where(cur_input_ids == IMAGE_TOKEN_INDEX)[0].tolist() + [cur_input_ids.shape[0]]
            cur_input_ids_noim = []
            cur_labels = labels[batch_idx]
            cur_labels_noim = []
            for i in range(len(image_token_indices) - 1):
                cur_input_ids_noim.append(cur_input_ids[image_token_indices[i]+1:image_token_indices[i+1]])
                cur_labels_noim.append(cur_labels[image_token_indices[i]+1:image_token_indices[i+1]])
            split_sizes = [x.shape[0] for x in cur_labels_noim]
            cur_input_embeds = self.get_model().embed_tokens(torch.cat(cur_input_ids_noim))
            cur_input_embeds_no_im = torch.split(cur_input_embeds, split_sizes, dim=0) 
            cur_new_input_embeds = []
            cur_new_labels = []

            for i in range(num_images + 1):
                cur_new_input_embeds.append(cur_input_embeds_no_im[i])
                cur_new_labels.append(cur_labels_noim[i])
                if i < num_images:
                    cur_image_features = image_features[cur_image_idx]
                    cur_image_idx += 1
                    cur_new_input_embeds.append(cur_image_features)
                    cur_new_labels.append(torch.full((cur_image_features.shape[0],), IGNORE_INDEX, device=cur_labels.device, dtype=cur_labels.dtype))

            cur_new_input_embeds = [x.to(self.device) for x in cur_new_input_embeds]

            cur_new_input_embeds = torch.cat(cur_new_input_embeds)
            cur_new_labels = torch.cat(cur_new_labels)

            new_input_embeds.append(cur_new_input_embeds)
            new_labels.append(cur_new_labels)
        
        self.model.image_token_posi = image_token_posi
        self.model.prompt_len = prompt_len
        self.model.image_tokens = [image_feature.shape[0] for image_feature in image_features]

        # Truncate sequences to max length as image embeddings can make the sequence longer
        tokenizer_model_max_length = getattr(self.config, 'tokenizer_model_max_length', 2048)
        if tokenizer_model_max_length is not None:
            new_input_embeds = [x[:tokenizer_model_max_length] for x in new_input_embeds]
            new_labels = [x[:tokenizer_model_max_length] for x in new_labels]

        # Combine them
        max_len = max(x.shape[0] for x in new_input_embeds)
        batch_size = len(new_input_embeds)

        new_input_embeds_padded = []
        new_labels_padded = torch.full((batch_size, max_len), IGNORE_INDEX, dtype=new_labels[0].dtype, device=new_labels[0].device)
        attention_mask = torch.zeros((batch_size, max_len), dtype=attention_mask.dtype, device=attention_mask.device)
        position_ids = torch.zeros((batch_size, max_len), dtype=position_ids.dtype, device=position_ids.device)

        for i, (cur_new_embed, cur_new_labels) in enumerate(zip(new_input_embeds, new_labels)):  #padding
            cur_len = cur_new_embed.shape[0]
            if getattr(self.config, 'tokenizer_padding_side', 'right') == "left":
                new_input_embeds_padded.append(torch.cat((
                    torch.zeros((max_len - cur_len, cur_new_embed.shape[1]), dtype=cur_new_embed.dtype, device=cur_new_embed.device),
                    cur_new_embed
                ), dim=0))
                if cur_len > 0:
                    new_labels_padded[i, -cur_len:] = cur_new_labels
                    attention_mask[i, -cur_len:] = True
                    position_ids[i, -cur_len:] = torch.arange(0, cur_len, dtype=position_ids.dtype, device=position_ids.device)
            else:
                new_input_embeds_padded.append(torch.cat((
                    cur_new_embed,
                    torch.zeros((max_len - cur_len, cur_new_embed.shape[1]), dtype=cur_new_embed.dtype, device=cur_new_embed.device)
                ), dim=0))
                if cur_len > 0:
                    new_labels_padded[i, :cur_len] = cur_new_labels
                    attention_mask[i, :cur_len] = True
                    position_ids[i, :cur_len] = torch.arange(0, cur_len, dtype=position_ids.dtype, device=position_ids.device)

        new_input_embeds = torch.stack(new_input_embeds_padded, dim=0)

        if _labels is None:
            new_labels = None
        else:
            new_labels = new_labels_padded

        if _attention_mask is None:
            attention_mask = None
        else:
            attention_mask = attention_mask.to(dtype=_attention_mask.dtype)

        if _position_ids is None:
            position_ids = None

        return None, position_ids, attention_mask, past_key_values, new_input_embeds, new_labels


    def initialize_vision_tokenizer(self, model_args, tokenizer):
        if model_args.mm_use_im_patch_token:
            tokenizer.add_tokens([DEFAULT_IMAGE_PATCH_TOKEN], special_tokens=True)
            self.resize_token_embeddings(len(tokenizer))

        if model_args.mm_use_im_start_end:
            num_new_tokens = tokenizer.add_tokens([DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN], special_tokens=True)
            self.resize_token_embeddings(len(tokenizer))

            if num_new_tokens > 0:
                input_embeddings = self.get_input_embeddings().weight.data
                output_embeddings = self.get_output_embeddings().weight.data

                input_embeddings_avg = input_embeddings[:-num_new_tokens].mean(
                    dim=0, keepdim=True)
                output_embeddings_avg = output_embeddings[:-num_new_tokens].mean(
                    dim=0, keepdim=True)

                input_embeddings[-num_new_tokens:] = input_embeddings_avg
                output_embeddings[-num_new_tokens:] = output_embeddings_avg

            if model_args.tune_mm_mlp_adapter:
                for p in self.get_input_embeddings().parameters():
                    p.requires_grad = True
                for p in self.get_output_embeddings().parameters():
                    p.requires_grad = False

            if model_args.pretrain_mm_mlp_adapter:
                mm_projector_weights = torch.load(model_args.pretrain_mm_mlp_adapter, map_location='cpu')
                embed_tokens_weight = mm_projector_weights['model.embed_tokens.weight']
                assert num_new_tokens == 2
                if input_embeddings.shape == embed_tokens_weight.shape:
                    input_embeddings[-num_new_tokens:] = embed_tokens_weight[-num_new_tokens:]
                elif embed_tokens_weight.shape[0] == num_new_tokens:
                    input_embeddings[-num_new_tokens:] = embed_tokens_weight
                else:
                    raise ValueError(f"Unexpected embed_tokens_weight shape. Pretrained: {embed_tokens_weight.shape}. Current: {input_embeddings.shape}. Numer of new tokens: {num_new_tokens}.")
        elif model_args.mm_use_im_patch_token:
            if model_args.tune_mm_mlp_adapter:
                for p in self.get_input_embeddings().parameters():
                    p.requires_grad = False
                for p in self.get_output_embeddings().parameters():
                    p.requires_grad = False