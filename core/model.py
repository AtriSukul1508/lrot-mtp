"""Component 1 network: ORTrack, a one-stream ViT tracker (DeiT-Tiny backbone) with a centre head.

We reimplemented the model but kept the layer names of the public ORTrack (CVPR 2025)
checkpoint, so its pretrained weights load with strict=True.

Set TRACKER_DEVICE=cuda to run the backbone on a GPU (any script or the notebook); everything else
stays on the CPU. Results on the GPU can differ slightly from the CPU in the last digits.
"""
import os
from functools import partial
from pathlib import Path

import torch
import torch.nn as nn
from timm.models.vision_transformer import Block

WEIGHTS = Path(__file__).resolve().parent.parent / "models" / "ortrack_deit_tiny_net.pth"
DIM, DEPTH, HEADS = 192, 12, 3
Z_TOK, X_TOK, FEAT = 64, 256, 16  # template 128 px -> 8x8 tokens, search 256 px -> 16x16 tokens
DEVICE = os.environ.get("TRACKER_DEVICE", "cpu")


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(3, DIM, 16, 16)
        self.pos_embed_z = nn.Parameter(torch.zeros(1, Z_TOK, DIM))
        self.pos_embed_x = nn.Parameter(torch.zeros(1, X_TOK, DIM))
        # these two are in the checkpoint but never used; they only exist so loading stays strict
        self.cls_token = nn.Parameter(torch.zeros(1, 1, DIM))
        self.pos_embed = nn.Parameter(torch.zeros(1, 197, DIM))
        norm = partial(nn.LayerNorm, eps=1e-6)
        self.blocks = nn.ModuleList(Block(DIM, HEADS, qkv_bias=True, norm_layer=norm) for _ in range(DEPTH))
        self.norm = norm(DIM)

    def forward(self, z, x):
        z = self.patch_embed.proj(z).flatten(2).transpose(1, 2) + self.pos_embed_z
        x = self.patch_embed.proj(x).flatten(2).transpose(1, 2) + self.pos_embed_x
        tokens = torch.cat([z, x], 1)  # template and search go through the blocks together
        for block in self.blocks:
            tokens = block(tokens)
        return self.norm(tokens)


def conv_bn_relu(c_in, c_out):
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


def sigmoid(t):
    return t.sigmoid().clamp(1e-4, 1 - 1e-4)


class CenterHead(nn.Module):
    """Three small conv branches on the 16x16 search features: centre score, box size and sub-cell offset."""

    BRANCHES = (("ctr", 1), ("offset", 2), ("size", 2))

    def __init__(self, c=256):
        super().__init__()
        widths = [(DIM, c), (c, c // 2), (c // 2, c // 4), (c // 4, c // 8)]
        for name, out in self.BRANCHES:
            for i, (c_in, c_out) in enumerate(widths, 1):
                setattr(self, f"conv{i}_{name}", conv_bn_relu(c_in, c_out))
            setattr(self, f"conv5_{name}", nn.Conv2d(c // 8, out, 1))

    def branch(self, f, name, keep=None):
        for i in range(1, 5):
            f = getattr(self, f"conv{i}_{name}")(f)
            if keep is not None:
                keep.append(f)
        return getattr(self, f"conv5_{name}")(f)

    def forward(self, feat, keep=None):
        """feat [B,192,16,16] -> score [B,1,16,16], size [B,2,16,16] (fraction of the crop), offset [B,2,16,16].

        If `keep` is a list, the intermediate ("neck") features are appended to it. The distillation
        loss in cl.py needs them.
        """
        score = sigmoid(self.branch(feat, "ctr", keep))
        size = sigmoid(self.branch(feat, "size", keep))
        offset = self.branch(feat, "offset", keep)
        return score, size, offset


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone, self.box_head = Backbone(), CenterHead()

    def features(self, z, x):
        """Search-region tokens reshaped to a [B,192,16,16] map. The backbone may sit on a GPU;
        the map always comes back on the CPU, where the head, learning and re-identification run."""
        dev = self.backbone.cls_token.device
        feat = self.backbone(z.to(dev), x.to(dev))[:, -X_TOK:].transpose(1, 2).reshape(-1, DIM, FEAT, FEAT)
        return feat.cpu()

    def forward(self, z, x):
        return self.box_head(self.features(z, x))


def load(path=WEIGHTS):
    net = Net()
    net.load_state_dict(torch.load(path, map_location="cpu"), strict=True)
    net.backbone.to(DEVICE)
    return net.eval()


if __name__ == "__main__":
    net = load()
    score, size, offset = net(torch.zeros(1, 3, 128, 128), torch.zeros(1, 3, 256, 256))
    n_params = sum(p.numel() for p in net.parameters()) / 1e6
    print("weights loaded (strict); outputs", tuple(score.shape), tuple(size.shape), tuple(offset.shape),
          f"{n_params:.1f}M params")
