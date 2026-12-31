"""Spatial Anchor Module wrapper for Qwen2.5-VL post-merger features.

Qwen's vision encoder produces a flat sequence of post-merger tokens whose
spatial grid is (H/2, W/2) — derived from `image_grid_thw`. The grid is
*dynamic* per image, so we:

  1. Pad the grid to even dimensions (anchor selection uses 2x2 tiling).
  2. Run the spatial anchor core (`spatial_anchor_aggregate`) on the padded grid.
  3. Drop anchor positions that fall in the padded margin.
  4. Map remaining anchor indices back to the unpadded index space.

Because the grid varies per image, `locality_radius` is parameterized as a
fraction of the padded-grid diagonal rather than an absolute value.
"""
import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from llava.model.spatial_anchor import spatial_anchor_aggregate


def _pad_to_even_grid(t: torch.Tensor, H: int, W: int) -> Tuple[torch.Tensor, int, int]:
    """Right-/bottom-pad a (..., H, W[, D]) tensor so H and W are even."""
    pad_h = (2 - H % 2) % 2
    pad_w = (2 - W % 2) % 2
    if pad_h == 0 and pad_w == 0:
        return t, pad_h, pad_w
    if t.dim() == 2:                       # (H, W)
        t = F.pad(t, (0, pad_w, 0, pad_h), mode="constant", value=0)
    elif t.dim() == 3:                     # (H, W, D)
        t = F.pad(t, (0, 0, 0, pad_w, 0, pad_h), mode="constant", value=0)
    else:
        raise ValueError(f"Unexpected tensor rank {t.dim()}")
    return t, pad_h, pad_w


def spatial_anchor_aggregate_qwen(
    image_embeds: torch.Tensor,         # (N, D)
    saliency: torch.Tensor,             # (N,)
    h_post: int,
    w_post: int,
    keep_ratio: float,
    locality_radius_ratio: float = 0.8,
    anchors_per_region: int = 3,
    focal_tau: float = 0.55,
    hidden_for_sim: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run spatial anchor aggregation on a Qwen post-merger visual sequence.

    Args:
        image_embeds: (N, D) — post-merger visual features (feature carrier).
        saliency:     (N,)   — 1D class-attention saliency over the same tokens.
        h_post, w_post:        post-merger spatial grid size.
        keep_ratio:            fraction of N anchors to keep (pre-padding count).
        locality_radius_ratio: r = ratio * sqrt((H-1)^2 + (W-1)^2) on the padded grid.
        anchors_per_region:    per-2x2-tile anchor cap (passed explicitly here to
                               preserve the legacy port; the LLaVA-side default
                               formula assumes a fixed 24x24 grid).
        focal_tau:             quantile-fraction; the top (1 - focal_tau) of
                               anchors by saliency are exempt from aggregation.
        hidden_for_sim:        features used for the cosine-similarity factor of
                               the affinity; defaults to image_embeds.

    Returns:
        anchor_features: (K_valid, D) — features at the kept positions.
        keep_indices:    (K_valid,)   — kept positions in the unpadded index space.
    """
    assert image_embeds.dim() == 2
    N, D = image_embeds.shape
    assert N == h_post * w_post, f"N={N} but H*W={h_post * w_post}"

    device, dtype = image_embeds.device, image_embeds.dtype
    if hidden_for_sim is None:
        hidden_for_sim = image_embeds

    # ---- pad to even grid ----
    metric_2d = saliency.view(h_post, w_post)
    agg_grid = image_embeds.view(h_post, w_post, D)
    sim_grid = hidden_for_sim.view(h_post, w_post, D)

    metric_2d, pad_h, pad_w = _pad_to_even_grid(metric_2d, h_post, w_post)
    agg_grid, _, _ = _pad_to_even_grid(agg_grid, h_post, w_post)
    sim_grid, _, _ = _pad_to_even_grid(sim_grid, h_post, w_post)

    H, W = h_post + pad_h, w_post + pad_w
    padded_saliency = metric_2d.reshape(1, H * W)
    padded_agg = agg_grid.reshape(1, H * W, D)
    padded_sim = sim_grid.reshape(1, H * W, D)

    # ---- locality radius = ratio * padded-grid diagonal ----
    diag = math.sqrt((H - 1) ** 2 + (W - 1) ** 2)
    locality_radius = max(diag * locality_radius_ratio, 1.0)

    num_keep = max(1, math.ceil(N * keep_ratio))

    anchor_features, anchor_idx = spatial_anchor_aggregate(
        patch_features=padded_agg,
        patch_features_for_sim=padded_sim,
        saliency=padded_saliency,
        grid_shape=(H, W),
        num_anchors=num_keep,
        locality_radius=locality_radius,
        focal_tau=focal_tau,
        anchors_per_region=anchors_per_region,
    )
    # anchor_features: (1, K, D); anchor_idx: (1, K) sorted, padded index space.

    # ---- drop anchors that fall in the padded margin ----
    idx = anchor_idx.squeeze(0)
    coords_y, coords_x = idx // W, idx % W
    valid = (coords_y < h_post) & (coords_x < w_post)
    idx_valid = idx[valid]
    anchor_features_valid = anchor_features.squeeze(0)[valid]

    # ---- map padded index → unpadded index ----
    keep_indices = (idx_valid // W) * w_post + (idx_valid % W)
    return anchor_features_valid.to(dtype), keep_indices
