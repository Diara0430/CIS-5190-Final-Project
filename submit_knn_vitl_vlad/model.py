"""Image2GPS submission: frozen DINOv2 vitl14 features + k-nearest-neighbour regression.

Self-contained (torch + torchvision only). The backbone is the public DINOv2 vitl14 checkpoint
(Oquab et al. 2023), used without fine-tuning. The gallery is our team's own photos of the
test region: their features and GPS labels are stored in model.pt. A query is located at the
softmax(similarity / KNN_TEMP)-weighted mean GPS of its KNN_K most similar gallery photos.
Descriptor: VLAD (AnyLoc, Keetha et al. 2023) of the last-block patch tokens over
3 vocabularies of 16 k-means centres learned on our photos.
Built by runs/make_knn_submission.py.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable, List, Sequence

import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch import nn
from torchvision import transforms

IMAGE_MEAN = [0.485, 0.456, 0.406]
IMAGE_STD = [0.229, 0.224, 0.225]
IMAGE_SIZE = (224, 224)
DEFAULT_WEIGHTS_PATH = Path(__file__).with_name("model.pt")
N_MEMBERS = 1  # number of ensembled networks in the submission checkpoint

# Local metric coordinates (keep identical to preprocess.py).
LAT0 = 39.951938629150390
LON0 = -75.19157409667969
EARTH_RADIUS_M = 6_371_000.0
M_PER_DEG_LAT = EARTH_RADIUS_M * math.pi / 180.0
M_PER_DEG_LON = M_PER_DEG_LAT * math.cos(math.radians(LAT0))
TARGET_SCALE_M = 100.0

# ViT-S/14 (DINOv2) hyper-parameters.
EMBED_DIM = 1024
DEPTH = 24
NUM_HEADS = 16
MLP_RATIO = 4
PATCH = 14
GRID = IMAGE_SIZE[0] // PATCH  # 16 -> 256 patch tokens
FEAT_DIM = 2 * EMBED_DIM  # CLS + mean patch
EMB_DIM = 256  # retrieval embedding
GALLERY_MAX = 4096


def xy_to_latlon(x, y):
    return LAT0 + y / M_PER_DEG_LAT, LON0 + x / M_PER_DEG_LON


# --------------------------------------------------------------------------- #
# DINOv2 ViT (parameter names match the official checkpoint)
# --------------------------------------------------------------------------- #
class PatchEmbed(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Conv2d(3, EMBED_DIM, kernel_size=PATCH, stride=PATCH)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class Attention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.qkv = nn.Linear(EMBED_DIM, EMBED_DIM * 3)
        self.proj = nn.Linear(EMBED_DIM, EMBED_DIM)

    def forward(self, x):
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, NUM_HEADS, c // NUM_HEADS).permute(2, 0, 3, 1, 4)
        out = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])
        return self.proj(out.transpose(1, 2).reshape(b, n, c))


class Mlp(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(EMBED_DIM, EMBED_DIM * MLP_RATIO)
        self.fc2 = nn.Linear(EMBED_DIM * MLP_RATIO, EMBED_DIM)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class LayerScale(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.full((EMBED_DIM,), 1e-5))

    def forward(self, x):
        return x * self.gamma


class Block(nn.Module):
    def __init__(self, drop_path: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(EMBED_DIM, eps=1e-6)
        self.attn = Attention()
        self.ls1 = LayerScale()
        self.norm2 = nn.LayerNorm(EMBED_DIM, eps=1e-6)
        self.mlp = Mlp()
        self.ls2 = LayerScale()
        self.drop_path = drop_path

    def _dp(self, x):
        if not self.training or self.drop_path == 0.0:
            return x
        keep = 1.0 - self.drop_path
        mask = x.new_empty(x.shape[0], 1, 1).bernoulli_(keep)
        return x * mask / keep

    def forward(self, x):
        x = x + self._dp(self.ls1(self.attn(self.norm1(x))))
        return x + self._dp(self.ls2(self.mlp(self.norm2(x))))


class DinoViTS14(nn.Module):
    def __init__(self, drop_path: float = 0.0) -> None:
        super().__init__()
        self.patch_embed = PatchEmbed()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, EMBED_DIM))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + GRID * GRID, EMBED_DIM))
        rates = [drop_path * i / max(1, DEPTH - 1) for i in range(DEPTH)]
        self.blocks = nn.ModuleList([Block(r) for r in rates])
        self.norm = nn.LayerNorm(EMBED_DIM, eps=1e-6)

    def forward(self, x):
        x = self.patch_embed(x)
        x = torch.cat([self.cls_token.expand(x.shape[0], -1, -1), x], dim=1) + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        return torch.cat([x[:, 0], x[:, 1:].mean(dim=1)], dim=1)  # (B, FEAT_DIM)

    def load_dinov2(self, path: str | Path) -> None:
        """Load an official dinov2_vits14_pretrain.pth, resizing pos_embed 37x37 -> 16x16."""
        sd = torch.load(path, map_location="cpu", weights_only=True)
        sd.pop("mask_token", None)
        pos = sd["pos_embed"]
        old = int(math.sqrt(pos.shape[1] - 1))
        if old != GRID:
            patch_pos = pos[:, 1:].reshape(1, old, old, EMBED_DIM).permute(0, 3, 1, 2)
            patch_pos = F.interpolate(patch_pos, size=(GRID, GRID), mode="bicubic",
                                      align_corners=False, antialias=True)
            sd["pos_embed"] = torch.cat([pos[:, :1], patch_pos.permute(0, 2, 3, 1).reshape(1, -1, EMBED_DIM)], 1)
        self.load_state_dict(sd, strict=True)


# --------------------------------------------------------------------------- #
# Full model
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# Frozen DINOv2 + k-nearest-neighbour regression over our training photos
# --------------------------------------------------------------------------- #
N_GALLERY = 2254
KNN_K = 8
KNN_TEMP = 0.01
SPLIT_NORM = False  # L2-normalize CLS and mean-patch halves separately before concatenating
VLAD_VOCABS = 3  # 0 = CLS + mean descriptor; else number of VLAD vocabularies (AnyLoc-style)
VLAD_CLUSTERS = 16
VLAD_CLS_W = 1.0  # > 0: append VLAD_CLS_W * [CLS, mean patch] (each L2-normed) to the VLAD vector
GALLERY_DIM = (VLAD_VOCABS * VLAD_CLUSTERS * EMBED_DIM + (FEAT_DIM if VLAD_CLS_W else 0)) if VLAD_VOCABS else FEAT_DIM


def backbone_tokens(bb: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Normed last-block tokens (B, 1 + GRID*GRID, EMBED_DIM) of the DINOv2 backbone: CLS, then patches."""
    x = bb.patch_embed(x)
    x = torch.cat([bb.cls_token.expand(x.shape[0], -1, -1), x], dim=1) + bb.pos_embed
    for blk in bb.blocks:
        x = blk(x)
    return bb.norm(x)


def vlad(tokens: torch.Tensor, cent: torch.Tensor) -> torch.Tensor:
    """Hard-assignment VLAD: per cluster, sum of residuals of L2-normed tokens, intra-normalized."""
    x = F.normalize(tokens, dim=-1)
    oh = F.one_hot((x @ cent.T).argmax(-1), cent.shape[0]).to(x.dtype)
    v = oh.transpose(1, 2) @ x - oh.sum(1).unsqueeze(-1) * cent
    return F.normalize(v, dim=-1).flatten(1)


class Model(nn.Module):
    """kNN regression on frozen DINOv2 features. Buffers have fixed shapes (N_GALLERY), because the
    backend builds Model() first and then copies checkpoint tensors whose shapes match."""

    def __init__(self, weights_path: str | Path | None = None, device: str | torch.device | None = None) -> None:
        super().__init__()
        self.backbone = DinoViTS14()
        self.register_buffer("gallery_feat", torch.zeros(N_GALLERY, GALLERY_DIM, dtype=torch.float16))
        self.register_buffer("vlad_cent", torch.zeros(max(VLAD_VOCABS, 1), VLAD_CLUSTERS, EMBED_DIM))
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
        if VLAD_VOCABS:
            t = backbone_tokens(self.backbone, x.float())
            v = F.normalize(torch.cat([vlad(t[:, 1:], c) for c in self.vlad_cent], 1), dim=1)
            if VLAD_CLS_W:
                g = F.normalize(torch.cat([F.normalize(t[:, 0], dim=1), F.normalize(t[:, 1:].mean(1), dim=1)], 1), dim=1)
                v = torch.cat([v, VLAD_CLS_W * g], 1)
            return F.normalize(v, dim=1)
        f = self.backbone(x.float())
        if SPLIT_NORM:
            f = torch.cat([F.normalize(f[:, :EMBED_DIM], dim=1), F.normalize(f[:, EMBED_DIM:], dim=1)], 1)
        return F.normalize(f, dim=1)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e = self.embed(x)
        g = F.normalize(self.gallery_feat.float(), dim=1)
        v, idx = (e @ g.T).topk(KNN_K, dim=1)
        w = torch.softmax(v / KNN_TEMP, dim=1).double()
        return (w.unsqueeze(-1) * self.gallery_ll[idx]).sum(1)  # (B, 2) raw [lat, lon]

    @torch.no_grad()
    def predict(self, batch: Iterable[Any], batch_size: int = 64) -> List[List[float]]:
        self.eval()
        if isinstance(batch, torch.Tensor) and batch.dim() == 3:
            batch = batch.unsqueeze(0)
        x = batch if isinstance(batch, torch.Tensor) else torch.stack(list(batch))
        dev = self.gallery_ll.device
        out = [self(x[i:i + batch_size].to(dev)) for i in range(0, len(x), batch_size)]
        return torch.cat(out).cpu().tolist() if out else []


def get_model() -> Model:
    return Model()
