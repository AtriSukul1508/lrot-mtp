"""Train the re-identification GNN (gnn.py) on simulated target losses.

Only the dev split is used (every 5th UAV123 sequence), so the other 98 sequences stay unseen.
For each episode the target was last tracked 1-60 frames ago, the tracker holds a wrong box 1-3 target
sizes away, and it searches the 3x3 grid for WINDOW frames. A candidate tracklet is a positive if its
last box overlaps the ground truth with IoU > 0.5.

    python -m experiments.train_gnn > results/gnn_train.log      (writes models/gnn.pth; with TRACKER_DEVICE=cuda models/gnn_cuda.pth)
"""
import math
import random

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from core.gnn import WEIGHTS, WINDOW, AssocGNN, build_graph
from core.model import DEVICE, load
from core.tracker import Tracker, iou, link
from core.uav123 import load_sequences


def make_episodes(per_seq=40, seed=0):
    rng, net, data = random.Random(seed), load(), []
    seqs = load_sequences()
    for name in list(seqs)[::5]:
        frames, gt = seqs[name]
        tracker = Tracker(net, reid=False)  # only its crops and grid are used here
        tracker.init(cv2.imread(str(frames[0])), tuple(gt[0]))
        cache = {}

        def rgb(i):
            if i not in cache:
                cache[i] = cv2.cvtColor(cv2.imread(str(frames[i])), cv2.COLOR_BGR2RGB)
            return cache[i]

        usable = [i for i in range(90, len(gt) - WINDOW) if not np.isnan(gt[i - 90:i + WINDOW]).any()]
        for t0 in rng.sample(usable, min(per_seq, len(usable))):
            seen = t0 - rng.randint(1, 60)  # last frame where the target was tracked
            memory = [tracker._run(rgb(i), list(gt[i]))[2] for i in range(seen - 29, seen + 1, 10)]
            emb = torch.stack(memory).mean(0)

            # put the tracker on a wrong box 1-3 target sizes away from the true one
            g = list(gt[t0 - 1])
            size = math.sqrt(g[2] * g[3])
            angle = rng.uniform(0, 2 * math.pi)
            r = rng.uniform(1, 3) * size
            tracker.box = [g[0] + r * math.cos(angle), g[1] + r * math.sin(angle), g[2], g[3]]

            tracklets = []
            for t in range(t0, t0 + WINDOW):
                detections = [(box, e, s) for s, box, e, _ in tracker._grid(rgb(t))]
                tracklets = link(tracklets, detections, t)
            target = dict(emb=emb / emb.norm(), box=list(gt[seen]), t=seen)
            labels = [float(iou(tr[-1][0], gt[tr[-1][3]]) > 0.5) for tr in tracklets]
            data.append((build_graph(target, tracklets), torch.tensor(labels)))
        print(f"{name}: {len(data)} graphs", flush=True)
    return data


def top1_accuracy(gnn, graphs):
    """How often the top-scored candidate is a true target tracklet (graphs without one are skipped)."""
    with torch.no_grad():
        hits = [y[gnn(x, e, s, d)[k].argmax()].item() for (x, e, s, d, k), y in graphs if y.sum() > 0]
    return np.mean(hits)


if __name__ == "__main__":
    data = make_episodes()
    n_pos = sum(int(y.sum()) for _, y in data)
    n_all = sum(len(y) for _, y in data)
    print(f"{len(data)} graphs, {n_all} candidate tracklets, {n_pos} positives")

    random.Random(1).shuffle(data)
    val, train = data[:len(data) // 5], data[len(data) // 5:]
    gnn = AssocGNN()
    opt = torch.optim.Adam(gnn.parameters(), lr=1e-3)
    pos_weight = torch.tensor((n_all - n_pos) / max(n_pos, 1))  # there are far more negatives than positives

    for epoch in range(30):
        gnn.train()
        for (x, e, s, d, k), y in train:
            loss = F.binary_cross_entropy_with_logits(gnn(x, e, s, d)[k], y, pos_weight=pos_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if epoch % 5 == 4:
            gnn.eval()
            print(f"epoch {epoch + 1}: top-1 re-id accuracy train {top1_accuracy(gnn, train):.3f}  "
                  f"val {top1_accuracy(gnn, val):.3f}")
    path = WEIGHTS if DEVICE == "cpu" else WEIGHTS.with_name(f"gnn_{DEVICE}.pth")  # never overwrite the report's GNN
    torch.save(gnn.state_dict(), path)
    print("saved", path)
