"""Component 3, learned version: a small GNN that decides which candidate tracklet is the lost target.

This is a single-target take on SUSHI-style association. While the target is lost, one graph is built:
  - node 0 is the target as it looked before the loss (mean of its stored appearances),
  - the other nodes are candidate tracklets, i.e. grid detections linked over the last WINDOW frames,
  - every pair of nodes is connected; an edge carries appearance similarity, mean confidence,
    centre distance (in target sizes), log size ratio and time gap.
Two rounds of message passing (edges, then nodes) and then each target -> candidate edge gets a logit:
how likely that candidate is the target.

Training is in experiments/train_gnn.py.
"""
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

WEIGHTS = Path(__file__).resolve().parent.parent / "models" / "gnn.pth"
WINDOW = 3       # frames per graph while the target is lost
EDGE_FEATS = 5   # cos similarity, mean confidence, distance, log size ratio, time gap


def mlp(c_in, c_out, hidden=64):
    return nn.Sequential(nn.Linear(c_in, hidden), nn.ReLU(), nn.Linear(hidden, c_out))


class AssocGNN(nn.Module):
    def __init__(self, d=64, rounds=2):
        super().__init__()
        self.node_enc, self.edge_enc = mlp(194, d), mlp(EDGE_FEATS, d)  # node input: 192-d embedding + conf + length
        self.edge_up, self.node_up = mlp(3 * d, d), mlp(2 * d, d)
        self.cls, self.rounds = mlp(d, 1), rounds

    def forward(self, x, e, src, dst):
        h, e = self.node_enc(x), self.edge_enc(e)
        for _ in range(self.rounds):
            e = e + self.edge_up(torch.cat([e, h[src], h[dst]], 1))
            in_degree = torch.bincount(dst, minlength=len(h)).clamp(min=1)[:, None]
            agg = torch.zeros_like(h).index_add_(0, dst, e) / in_degree
            h = h + self.node_up(torch.cat([h, agg], 1))
        return self.cls(e).squeeze(1)  # one logit per directed edge


def _centre(b):
    return np.array([b[0] + b[2] / 2, b[1] + b[3] / 2])


def build_graph(target, tracklets):
    """target: dict(emb, box, t). tracklets: lists of (box, emb, conf, t).
    Returns node features, edge features, src, dst, and the indices of the target -> candidate edges
    (in the same order as `tracklets`)."""
    nodes = [dict(emb=target["emb"], conf=1.0, n=1.0, box=target["box"], t=target["t"])]
    for tr in tracklets:
        emb = torch.stack([d[1] for d in tr]).mean(0)
        nodes.append(dict(emb=emb / emb.norm(), conf=float(np.mean([d[2] for d in tr])), n=len(tr) / WINDOW,
                          box=tr[-1][0], t=tr[-1][3]))
    x = torch.stack([torch.cat([n["emb"], torch.tensor([n["conf"], n["n"]])]) for n in nodes])

    scale = math.sqrt(target["box"][2] * target["box"][3])
    src, dst, feats = [], [], []
    for i, a in enumerate(nodes):
        for j, b in enumerate(nodes):
            if i == j:
                continue
            src.append(i)
            dst.append(j)
            distance = np.linalg.norm(_centre(a["box"]) - _centre(b["box"])) / scale
            size_ratio = (a["box"][2] * a["box"][3] + 1) / (b["box"][2] * b["box"][3] + 1)
            feats.append([float(a["emb"] @ b["emb"]), (a["conf"] + b["conf"]) / 2, min(distance, 10) / 10,
                          math.log(size_ratio), abs(a["t"] - b["t"]) / 10])
    target_edges = [k for k, i in enumerate(src) if i == 0]
    return x, torch.tensor(feats, dtype=torch.float32), torch.tensor(src), torch.tensor(dst), target_edges


def load(path=WEIGHTS):
    gnn = AssocGNN()
    gnn.load_state_dict(torch.load(path, map_location="cpu"))
    return gnn.eval()
