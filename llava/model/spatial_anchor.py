"""Spatial Anchor Module — ViT-stage token reducer for patch-grounded VLM.

Two stages mirroring the paper:

  Stage (i)  Spatial Anchoring
      `SpatialAnchorModule` selects K anchor positions over the patch grid
      under a regional-coverage constraint, and assigns each anchor a role
      (focal vs. regional) based on saliency.

  Stage (ii) Local-Evidence Closure
      `LocalEvidenceClosure` builds, for each regional anchor, a closure
      residual collected from a bounded spatial-semantic neighborhood, and
      returns `y_i = x_i + residual_i / Z_i` with `Z_i = 1 + sum(neighbor)`.
      Focal anchors are returned atomic: `y_i = x_i`.

`spatial_anchor_aggregate` is a thin convenience that chains the two.
"""
import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F


def _anchors_per_region(num_anchors: int, h: int, w: int) -> int:
    """Per-2x2-tile anchor cap derived from the global budget.

    Smoothly interpolates between strict regional spreading (small budget,
    cap=1) and unconstrained global top-K (large budget, cap=4).
    """
    n = max(1, math.ceil(4 * num_anchors / (h * w)))
    return min(n, 4)


def _resolve_budget(num_anchors: int, h: int, w: int, alpha: int) -> Tuple[int, int]:
    """If the requested global budget exceeds what `alpha` admits, grow it."""
    region_cap = alpha * (h * w) // 4
    if num_anchors > region_cap:
        alpha = int(math.ceil(num_anchors * 4 / (h * w)))
        if alpha >= 4:
            alpha = 4
            num_anchors = h * w
    return num_anchors, alpha


def build_locality_kernel(
    grid_shape: Tuple[int, int],
    radius: float,
    device,
    dtype=torch.float32,
) -> torch.Tensor:
    """Linear locality kernel `relu(1 - d / r)` on a 2D patch grid.

    Returns an (N, N) tensor with N = H * W.
    """
    h, w = grid_shape
    coords = torch.stack(
        torch.meshgrid(
            torch.arange(h, device=device),
            torch.arange(w, device=device),
            indexing="ij",
        ),
        dim=-1,
    ).to(dtype)
    coords_flat = coords.view(-1, 2)
    dist = torch.cdist(coords_flat, coords_flat, p=2.0)
    return F.relu(1.0 - dist / radius)


class SpatialAnchorModule:
    """Stage (i): region-complete anchor selection + role assignment.

    Per-2x2-tile top-alpha candidates → global top-K. Role split picks the
    top K_F = K - ceil(focal_tau * (K - 1)) saliency-ranked anchors as focal.
    The formula matches `score >= quantile(scores, focal_tau)` for unique
    float saliencies.
    """

    def __init__(self, focal_tau: float = 0.55):
        self.focal_tau = focal_tau

    def __call__(
        self,
        saliency: torch.Tensor,             # (B, N)
        grid_shape: Tuple[int, int],        # (H, W)
        num_anchors: int,                   # K (requested)
        anchors_per_region: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            anchor_idx: (B, K_eff) sorted patch indices.
            focal_mask: (B, K_eff) bool, True on focal anchors.
        """
        B, N = saliency.shape
        H, W = grid_shape
        device = saliency.device

        if anchors_per_region is None:
            anchors_per_region = _anchors_per_region(num_anchors, H, W)
        num_anchors, alpha = _resolve_budget(num_anchors, H, W, anchors_per_region)

        # per-tile top-alpha candidates
        metric_2d = saliency.view(B, H, W)
        tiles = metric_2d.unfold(1, 2, 2).unfold(2, 2, 2)           # (B, H/2, W/2, 2, 2)
        nh, nw = H // 2, W // 2
        n_tiles = nh * nw
        tiles = tiles.reshape(B, n_tiles, 4)
        _, local_top = tiles.topk(k=alpha, dim=-1)                  # (B, n_tiles, alpha)
        local_y, local_x = local_top // 2, local_top % 2
        tile_ids = torch.arange(n_tiles, device=device).unsqueeze(0)
        tile_y, tile_x = tile_ids // nw, tile_ids % nw
        global_y = tile_y.unsqueeze(-1) * 2 + local_y
        global_x = tile_x.unsqueeze(-1) * 2 + local_x
        candidates = (global_y * W + global_x).view(B, -1)          # (B, n_tiles * alpha)

        # global top-K from candidate pool
        cand_scores = torch.gather(saliency, 1, candidates)
        _, top_in_cand = torch.topk(cand_scores, num_anchors, dim=1)
        anchor_idx = torch.gather(candidates, 1, top_in_cand)
        anchor_idx = anchor_idx.sort(dim=1).values                  # (B, K)

        # role assignment by anchor saliency
        K = anchor_idx.shape[1]
        anchor_saliency = torch.gather(saliency, 1, anchor_idx)     # (B, K)
        focal_count = K - math.ceil(self.focal_tau * (K - 1))
        focal_count = max(0, min(focal_count, K))
        focal_mask = torch.zeros(B, K, dtype=torch.bool, device=device)
        if focal_count > 0:
            _, focal_in_anchor = anchor_saliency.topk(focal_count, dim=1)
            focal_mask.scatter_(1, focal_in_anchor, True)

        return anchor_idx, focal_mask


class LocalEvidenceClosure:
    """Stage (ii): closure-residual aggregation onto anchors.

    Identity:
        y_i = x_i + 1{i is regional} / Z_i * sum_{j != i} a_ij * x_j
        Z_i = 1 + sum_{j != i} a_ij
        a_ij = relu(cos(x_i, x_j)) * relu(1 - |p_i - p_j| / r)
    """

    def __call__(
        self,
        patch_features: torch.Tensor,           # (B, N, D) feature carrier
        patch_features_for_sim: torch.Tensor,   # (B, N, D) for cosine
        anchor_idx: torch.Tensor,               # (B, K)
        focal_mask: torch.Tensor,               # (B, K) bool
        grid_shape: Tuple[int, int],
        locality_radius: float,
        locality_kernel: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Returns (B, K, D) anchor features."""
        B, N, D = patch_features.shape
        K = anchor_idx.shape[1]
        device = patch_features.device

        if locality_kernel is None:
            locality_kernel = build_locality_kernel(
                grid_shape, locality_radius, device, dtype=patch_features.dtype,
            )

        # affinity = positive cosine similarity * locality kernel
        sim_norm = F.normalize(patch_features_for_sim.float(), p=2, dim=-1)
        similarity = torch.bmm(sim_norm, sim_norm.transpose(1, 2))      # (B, N, N)
        affinity = F.relu(similarity) * locality_kernel                 # (B, N, N)

        # anchor's preserved feature
        idx_expand_D = anchor_idx.unsqueeze(-1).expand(-1, -1, D)
        anchor_self = patch_features.gather(1, idx_expand_D)            # (B, K, D)

        # closure residual: gather rows at anchor positions, exclude self,
        # zero out focal rows; normalize by Z = 1 + sum of remaining.
        idx_expand_N = anchor_idx.unsqueeze(-1).expand(-1, -1, N)
        k_rows = torch.gather(affinity, 1, idx_expand_N)                # (B, K, N)
        k_rows = k_rows.scatter(2, anchor_idx.unsqueeze(-1), 0.0)
        k_rows = k_rows.masked_fill(focal_mask.unsqueeze(-1), 0.0)
        Z = 1.0 + k_rows.sum(dim=-1, keepdim=True)                      # (B, K, 1)
        residual_weights = k_rows / Z                                   # (B, K, N)
        residual = torch.bmm(
            residual_weights.to(patch_features.dtype),
            patch_features,
        )                                                                # (B, K, D)

        return anchor_self + residual


def spatial_anchor_aggregate(
    patch_features: torch.Tensor,
    patch_features_for_sim: torch.Tensor,
    saliency: torch.Tensor,
    grid_shape: Tuple[int, int],
    num_anchors: int,
    locality_radius: float,
    focal_tau: float = 0.55,
    anchors_per_region: Optional[int] = None,
    locality_kernel: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """End-to-end: anchor selection then closure aggregation.

    Returns:
        anchor_features: (B, K_eff, D)
        anchor_idx:      (B, K_eff) sorted patch indices
    """
    selector = SpatialAnchorModule(focal_tau=focal_tau)
    closure = LocalEvidenceClosure()

    anchor_idx, focal_mask = selector(
        saliency, grid_shape, num_anchors, anchors_per_region=anchors_per_region,
    )
    anchor_features = closure(
        patch_features, patch_features_for_sim,
        anchor_idx, focal_mask, grid_shape, locality_radius,
        locality_kernel=locality_kernel,
    )
    return anchor_features, anchor_idx
