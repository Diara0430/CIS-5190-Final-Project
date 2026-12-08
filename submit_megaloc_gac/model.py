"""Image2GPS submission: frozen MegaLoc place-recognition descriptors + k-nearest-neighbour regression.

Self-contained (torch + torchvision only).
- Feature extractor: MegaLoc (Berton & Masone, CVPRW 2025, arXiv 2502.17237), a public pretrained
  DINOv2 ViT-B/14 + optimal-transport aggregation model for visual place recognition, used without
  fine-tuning. Architecture code below is copied unchanged from https://github.com/gmberton/MegaLoc
  (MIT license, Copyright (c) 2024 Gabriele Berton, Carlo Masone).
- Gallery: our team's own photos of the test region (descriptors + GPS labels stored in model.pt).
- Descriptor: normalized sum over the full image and 5 crops (test-time augmentation), gallery and query alike.
- Prediction: among the 30 most similar gallery photos, keep those within CONS_M metres of the densest
  (similarity-weighted) location; softmax(similarity / KNN_TEMP)-weighted mean GPS of the top KNN_K kept.
GAC experiment derived from submit_megaloc_tta; same checkpoint and TTA gallery.
Original checkpoint built by runs/make_megaloc_tta_submission.py.
"""
import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as tfm


# Code adapted from OpenGlue, MIT license
# https://github.com/ucuapps/OpenGlue/blob/main/models/superglue/optimal_transport.py
def log_otp_solver(log_a, log_b, M, num_iters: int = 20, reg: float = 1.0) -> torch.Tensor:
    r"""Sinkhorn matrix scaling algorithm for Differentiable Optimal Transport problem.
    This function solves the optimization problem and returns the OT matrix for the given parameters.
    Args:
        log_a : torch.Tensor
            Source weights
        log_b : torch.Tensor
            Target weights
        M : torch.Tensor
            metric cost matrix
        num_iters : int, default=100
            The number of iterations.
        reg : float, default=1.0
            regularization value
    """
    M = M / reg  # regularization

    u, v = torch.zeros_like(log_a), torch.zeros_like(log_b)

    for _ in range(num_iters):
        u = log_a - torch.logsumexp(M + v.unsqueeze(1), dim=2).squeeze()
        v = log_b - torch.logsumexp(M + u.unsqueeze(2), dim=1).squeeze()

    return M + u.unsqueeze(2) + v.unsqueeze(1)


# Code adapted from OpenGlue, MIT license
# https://github.com/ucuapps/OpenGlue/blob/main/models/superglue/superglue.py
def get_matching_probs(S, dustbin_score=1.0, num_iters=3, reg=1.0):
    """sinkhorn"""
    batch_size, m, n = S.size()
    # augment scores matrix
    S_aug = torch.empty(batch_size, m + 1, n, dtype=S.dtype, device=S.device)
    S_aug[:, :m, :n] = S
    S_aug[:, m, :] = dustbin_score

    # prepare normalized source and target log-weights
    norm = -torch.tensor(math.log(n + m), device=S.device)
    log_a, log_b = norm.expand(m + 1).contiguous(), norm.expand(n).contiguous()
    log_a[-1] = log_a[-1] + math.log(n - m)
    log_a, log_b = log_a.expand(batch_size, -1), log_b.expand(batch_size, -1)
    log_P = log_otp_solver(log_a, log_b, S_aug, num_iters=num_iters, reg=reg)
    return log_P - norm


class FeatureAggregator(nn.Module):
    """Optimal transport-based aggregation of local features into global descriptor.

    This module aggregates local patch features into a compact global representation
    using differentiable optimal transport.

    Args:
        num_channels: Number of input feature channels (from backbone)
        num_clusters: Number of cluster centers
        cluster_dim: Dimensionality of cluster descriptors
        token_dim: Dimensionality of global scene token
        mlp_dim: Hidden dimension for MLPs
        dropout: Dropout probability (0 to disable)
    """

    def __init__(
        self,
        num_channels=1536,
        num_clusters=64,
        cluster_dim=128,
        token_dim=256,
        mlp_dim=512,
        dropout=0.3,
    ) -> None:
        super().__init__()

        self.num_channels = num_channels
        self.num_clusters = num_clusters
        self.cluster_dim = cluster_dim
        self.token_dim = token_dim
        self.mlp_dim = mlp_dim

        if dropout > 0:
            dropout = nn.Dropout(dropout)
        else:
            dropout = nn.Identity()

        # MLP for global scene token
        self.token_features = nn.Sequential(
            nn.Linear(self.num_channels, self.mlp_dim), nn.ReLU(), nn.Linear(self.mlp_dim, self.token_dim)
        )
        # MLP for local features
        self.cluster_features = nn.Sequential(
            nn.Conv2d(self.num_channels, self.mlp_dim, 1),
            dropout,
            nn.ReLU(),
            nn.Conv2d(self.mlp_dim, self.cluster_dim, 1),
        )
        # MLP for score matrix
        self.score = nn.Sequential(
            nn.Conv2d(self.num_channels, self.mlp_dim, 1),
            dropout,
            nn.ReLU(),
            nn.Conv2d(self.mlp_dim, self.num_clusters, 1),
        )
        # Dustbin parameter
        self.dust_bin = nn.Parameter(torch.tensor(1.0))

    def forward(self, x):
        """
        Args:
            x: Tuple of (features, token)
                features: [B, C, H, W] spatial feature map
                token: [B, C] global CLS token

        Returns:
            Global descriptor [B, num_clusters * cluster_dim + token_dim]
        """
        x, t = x

        f = self.cluster_features(x).flatten(2)
        p = self.score(x).flatten(2)
        t = self.token_features(t)

        p = get_matching_probs(p, self.dust_bin, 3)
        p = torch.exp(p)
        p = p[:, :-1, :]

        f = torch.cat(
            [
                F.normalize(t, p=2, dim=-1),
                F.normalize(torch.einsum("bdn,bkn->bdk", f, p), p=2, dim=1).flatten(1),
            ],
            dim=-1,
        )

        return F.normalize(f, p=2, dim=-1)


# ==============================================================================
# Vision Transformer Components
# ==============================================================================


class PatchEmbedding(nn.Module):
    """Convert image patches to embeddings using a convolutional layer."""

    def __init__(self, image_size: int = 518, patch_size: int = 14, in_channels: int = 3, embed_dim: int = 768):
        super().__init__()
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_patches = (image_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        x = x.flatten(2)
        x = x.transpose(1, 2)
        return x


class LayerScale(nn.Module):
    """Learnable per-channel scaling as used in CaiT and DINOv2."""

    def __init__(self, dim: int, init_value: float = 1e-5):
        super().__init__()
        self.gamma = nn.Parameter(init_value * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class MultiHeadAttention(nn.Module):
    """Multi-head self-attention module."""

    def __init__(
        self, dim: int, num_heads: int = 12, qkv_bias: bool = True, attn_drop: float = 0.0, proj_drop: float = 0.0
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape

        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        x = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop.p if self.training else 0.0)
        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)

        return x


class MLP(nn.Module):
    """MLP module with GELU activation."""

    def __init__(self, in_features: int, hidden_features: int = None, out_features: int = None, drop: float = 0.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features

        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class TransformerBlock(nn.Module):
    """Vision Transformer block with LayerScale."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        init_values: float = 1e-5,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = MultiHeadAttention(dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        self.ls1 = LayerScale(dim, init_value=init_values)

        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = MLP(in_features=dim, hidden_features=int(dim * mlp_ratio), drop=drop)
        self.ls2 = LayerScale(dim, init_value=init_values)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.ls1(self.attn(self.norm1(x)))
        x = x + self.ls2(self.mlp(self.norm2(x)))
        return x


class DINOv2(nn.Module):
    """DINOv2 Vision Transformer backbone for feature extraction.

    This implements a ViT-B/14 architecture compatible with DINOv2 weights.
    """

    def __init__(
        self,
        image_size: int = 518,
        patch_size: int = 14,
        in_channels: int = 3,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.num_channels = embed_dim

        self.patch_embed = PatchEmbedding(
            image_size=image_size, patch_size=patch_size, in_channels=in_channels, embed_dim=embed_dim
        )

        self.interpolate_offset = 0.1
        self.interpolate_antialias = False

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        num_patches = (image_size // patch_size) ** 2
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))

        self.blocks = nn.ModuleList(
            [
                TransformerBlock(dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias)
                for _ in range(depth)
            ]
        )

        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)

    def interpolate_pos_encoding(self, x: torch.Tensor, w: int, h: int) -> torch.Tensor:
        """Interpolate positional encoding for different input sizes."""
        previous_dtype = x.dtype
        npatch = x.shape[1] - 1
        N = self.pos_embed.shape[1] - 1

        if npatch == N and w == h:
            return self.pos_embed

        pos_embed = self.pos_embed.float()
        class_pos_embed = pos_embed[:, 0]
        patch_pos_embed = pos_embed[:, 1:]

        dim = x.shape[-1]
        w0 = w // self.patch_size
        h0 = h // self.patch_size
        M = int(math.sqrt(N))

        sx = float(w0 + self.interpolate_offset) / M
        sy = float(h0 + self.interpolate_offset) / M

        patch_pos_embed = F.interpolate(
            patch_pos_embed.reshape(1, M, M, dim).permute(0, 3, 1, 2),
            scale_factor=(sx, sy),
            mode="bicubic",
            antialias=self.interpolate_antialias,
        )

        assert (w0, h0) == patch_pos_embed.shape[-2:]
        patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).view(1, -1, dim)

        return torch.cat((class_pos_embed.unsqueeze(0), patch_pos_embed), dim=1).to(previous_dtype)

    def forward(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract features from images.

        Args:
            images: Input images [B, 3, H, W] where H, W are multiples of 14

        Returns:
            Tuple of (patch_features [B, 768, H//14, W//14], cls_token [B, 768])
        """
        B, _, H, W = images.shape

        x = self.patch_embed(images)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.interpolate_pos_encoding(x, H, W)

        for block in self.blocks:
            x = block(x)

        x = self.norm(x)

        cls_token = x[:, 0]
        patch_tokens = x[:, 1:]
        patch_features = patch_tokens.reshape(B, H // self.patch_size, W // self.patch_size, self.embed_dim).permute(
            0, 3, 1, 2
        )

        return patch_features, cls_token


# ==============================================================================
# Main Model
# ==============================================================================


class L2Norm(nn.Module):
    def __init__(self, dim=1):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        return F.normalize(x, p=2.0, dim=self.dim)


class Aggregator(nn.Module):
    def __init__(self, feat_dim, agg_config, salad_out_dim):
        super().__init__()
        self.agg = FeatureAggregator(**agg_config)
        self.linear = nn.Linear(salad_out_dim, feat_dim)

    def forward(self, x):
        x = self.agg(x)
        return self.linear(x)


class MegaLoc(nn.Module):
    """MegaLoc: Unified visual place recognition model.

    Combines a DINOv2 Vision Transformer backbone with optimal transport-based
    feature aggregation to produce compact, discriminative image descriptors
    for place recognition and image retrieval tasks.

    Args:
        feat_dim: Output descriptor dimensionality (default: 8448)
        num_clusters: Number of cluster centers for aggregation (default: 64)
        cluster_dim: Dimensionality of cluster descriptors (default: 256)
        token_dim: Dimensionality of global scene token (default: 256)
        mlp_dim: Hidden dimension for MLPs (default: 512)

    Example:
        >>> model = torch.hub.load("gmberton/MegaLoc", "get_trained_model")
        >>> model.eval()
        >>> descriptor = model(image)  # [B, 8448]
    """

    def __init__(
        self,
        feat_dim: int = 8448,
        num_clusters: int = 64,
        cluster_dim: int = 256,
        token_dim: int = 256,
        mlp_dim: int = 512,
    ):
        super().__init__()

        self.backbone = DINOv2()
        self.salad_out_dim = num_clusters * cluster_dim + token_dim
        self.aggregator = Aggregator(
            feat_dim=feat_dim,
            agg_config={
                "num_channels": self.backbone.num_channels,
                "num_clusters": num_clusters,
                "cluster_dim": cluster_dim,
                "token_dim": token_dim,
                "mlp_dim": mlp_dim,
            },
            salad_out_dim=self.salad_out_dim,
        )
        self.feat_dim = feat_dim
        self.l2norm = L2Norm()

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Extract global descriptor from images.

        Args:
            images: Input images [B, 3, H, W]

        Returns:
            L2-normalized descriptors [B, feat_dim]
        """
        b, c, h, w = images.shape
        if h % 14 != 0 or w % 14 != 0:
            h = round(h / 14) * 14
            w = round(w / 14) * 14
            images = tfm.resize(images, [h, w], antialias=True)
        features = self.aggregator(self.backbone(images))
        features = self.l2norm(features)
        return features


# --------------------------------------------------------------------------- #
# 5-crop test-time augmentation + spatial-consensus kNN over our gallery photos
# --------------------------------------------------------------------------- #
from pathlib import Path
from typing import Any, Iterable, List

N_GALLERY = 2254
KNN_K = 5
KNN_TEMP = 0.05
CONS_M = 25.0
N_CAND = 30
DESC_DIM = 8448
M_LAT = 111195.0
M_LON = M_LAT * math.cos(math.radians(39.952))
DEFAULT_WEIGHTS_PATH = Path(__file__).with_name("model.pt")


def five_crops(x: torch.Tensor):
    s = 192
    return [F.interpolate(x[:, :, y:y + s, c:c + s], size=(224, 224), mode="bilinear", align_corners=False,
                          antialias=True) for (y, c) in [(16, 16), (0, 0), (0, 32), (32, 0), (32, 32)]]


# GAC experiments: all operations use visual scores and the team's gallery only.
# Change DEFAULT_VARIANT only after independent validation.
DEFAULT_VARIANT = "combined"
VARIANTS = ("baseline", "grouped", "soft", "median", "combined")
SOFT_SIGMA_M = 10.0
MEDIAN_BLEND = 0.5


def _weighted_position(xy, weights, blend=0.0):
    mean = (weights[..., None] * xy).sum(1)
    if blend == 0.0:
        return mean
    p = mean
    # Smoothed Weiszfeld iterations in metres, stable for coincident points.
    for _ in range(20):
        dist = torch.linalg.vector_norm(xy - p[:, None], dim=-1).clamp_min(0.05)
        w = weights / dist
        w = w / w.sum(1, keepdim=True)
        p = (w[..., None] * xy).sum(1)
    return (1.0 - blend) * mean + blend * p


def gps_from_scores(scores, gallery_ll, variant=DEFAULT_VARIANT,
                    sigma=SOFT_SIGMA_M, blend=MEDIAN_BLEND):
    """scores [B,N]; gallery_ll [N,2] raw degrees. Return [B,2] float64.

    Exact cleaned GPS equality is a proxy for standing-point membership;
    no new checkpoint tensors, external data, or test labels are used.
    """
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant: {variant}")
    if sigma <= 0 or not 0 <= blend <= 1:
        raise ValueError("Invalid sigma or blend")
    gallery_ll = gallery_ll.double()
    if scores.ndim != 2 or gallery_ll.ndim != 2 or gallery_ll.shape != (scores.shape[1], 2):
        raise ValueError("Incompatible scores and gallery GPS shapes")
    if scores.shape[1] == 0:
        raise ValueError("Empty gallery")
    grouped = variant in ("grouped", "soft", "combined")
    soft = variant in ("soft", "combined")
    robust = variant in ("median", "combined")

    if grouped:
        # Max per location across the ENTIRE gallery before top-k selection.
        # Keeps every viewing direction but limits each exact location to one vote.
        ll_unique, inv = torch.unique(gallery_ll, dim=0, return_inverse=True)
        group_scores = scores.new_full((scores.shape[0], len(ll_unique)), -float("inf"))
        group_scores.scatter_reduce_(1, inv[None].expand_as(scores), scores,
                                     reduce="amax", include_self=True)
        scores, gallery_ll = group_scores, ll_unique

    v, idx = scores.topk(min(N_CAND, len(gallery_ll)), dim=1)
    ll = gallery_ll[idx]
    if variant == "baseline":
        # Exact reference computation from submit_megaloc_tta.
        xy = torch.stack([ll[..., 1] * M_LON, ll[..., 0] * M_LAT], -1)
        near = torch.cdist(xy, xy) < CONS_M
        w = torch.exp((v - v[:, :1]) / KNN_TEMP).double()
        centre = (near.double() * w.unsqueeze(1)).sum(-1).argmax(1)
        keep = near[torch.arange(len(v), device=v.device), centre]
        sel = keep & (keep.long().cumsum(1) <= KNN_K)
        vd = v.double()
        wk = torch.softmax(torch.where(sel, vd / KNN_TEMP,
                                       torch.full_like(vd, -float("inf"))), dim=1)
        return (wk.unsqueeze(-1) * ll).sum(1)

    # Center local coordinates to avoid cancellation with large GPS values.
    origin = ll[:, :1]
    delta = ll - origin
    xy = torch.stack((delta[..., 1] * M_LON, delta[..., 0] * M_LAT), dim=-1)
    dist = torch.cdist(xy, xy, compute_mode="donot_use_mm_for_euclid_dist")
    vd = v.double()
    visual_w = torch.exp((vd - vd[:, :1]) / KNN_TEMP)
    near = dist < CONS_M
    if soft:
        kernel = torch.exp(-0.5 * (dist / sigma).square()) * near
    else:
        kernel = near.double()
    centre = (kernel * visual_w[:, None]).sum(-1).argmax(1)
    rows = torch.arange(len(v), device=v.device)
    d = dist[rows, centre]
    keep = near[rows, centre]
    logits = vd / KNN_TEMP
    if soft:
        logits = logits - 0.5 * (d / sigma).square()
    logits = logits.masked_fill(~keep, -float("inf"))
    # Select by joint score in the soft variant, visual score otherwise.
    top = logits.topk(min(KNN_K, logits.shape[1]), dim=1).indices
    selected = torch.zeros_like(keep).scatter_(1, top, True) & keep
    weights = torch.softmax(logits.masked_fill(~selected, -float("inf")), dim=1)
    p = _weighted_position(xy, weights, blend if robust else 0.0)
    return origin[:, 0] + torch.stack((p[:, 1] / M_LAT, p[:, 0] / M_LON), dim=-1)


class Model(nn.Module):
    """Buffers have fixed shapes (N_GALLERY), because the backend builds Model() first and then copies
    checkpoint tensors whose shapes match."""

    def __init__(self, weights_path=None, device=None) -> None:
        super().__init__()
        self.net = MegaLoc()
        self.register_buffer("gallery_feat", torch.zeros(N_GALLERY, DESC_DIM, dtype=torch.float16))
        self.register_buffer("gallery_ll", torch.zeros(N_GALLERY, 2, dtype=torch.float64))
        path = Path(weights_path) if weights_path else DEFAULT_WEIGHTS_PATH
        if path.exists():
            ckpt = torch.load(path, map_location="cpu", weights_only=True)
            state = ckpt.get("state_dict", ckpt)
            self.load_state_dict({k[len("module."):] if k.startswith("module.") else k: v for k, v in state.items()})
        self.to(torch.device(device) if device else torch.device("cpu"))
        self.eval()

    @torch.no_grad()
    def embed(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        d = self.net(x)
        for v in five_crops(x):
            d = d + self.net(v)
        return F.normalize(d, dim=1)

    @torch.no_grad()
    def score_gallery(self, x: torch.Tensor) -> torch.Tensor:
        e = self.embed(x)
        g = F.normalize(self.gallery_feat.float(), dim=1)
        return e @ g.T

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return gps_from_scores(self.score_gallery(x), self.gallery_ll)

    @torch.no_grad()
    def predict(self, batch: Iterable[Any], batch_size: int = 32) -> List[List[float]]:
        self.eval()
        if isinstance(batch, torch.Tensor) and batch.dim() == 3:
            batch = batch.unsqueeze(0)
        x = batch if isinstance(batch, torch.Tensor) else torch.stack(list(batch))
        dev = self.gallery_ll.device
        out = [self(x[i:i + batch_size].to(dev)) for i in range(0, len(x), batch_size)]
        return torch.cat(out).cpu().tolist() if out else []


def get_model() -> Model:
    return Model()
