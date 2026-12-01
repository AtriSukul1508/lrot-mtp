"""Full benchmark run (UAV123@10fps by default; the 30 fps UAV123 and UAV20L with --dataset, see core/uav123.py).

    python -m experiments.benchmark --tracker c13                    # all 123 sequences
    python -m experiments.benchmark --tracker c13 --seqs bike1 car1
    python -m experiments.benchmark --tracker c13 --dataset UAV20L     # -> results/c13_UAV20L/
    TRACKER_DEVICE=cuda python -m experiments.benchmark --tracker c13    # backbone on the GPU, -> results/c13_cuda/

Trackers: c1 = Component 1 only, c13 = Components 1+3 (GNN re-identification), c123 = Components 1+2+3, the full
system (Component 2 = continual learning on the head with experience replay and knowledge distillation).
Predictions go to results/<tracker>[_<dataset>][_<device>]/<sequence>.txt.
"""
import argparse
import time
from pathlib import Path

import numpy as np

from core.cl import ContinualLearner
from core.model import DEVICE, load
from core.tracker import Tracker
from core.uav123 import SUBSETS, load_sequences, run, scores

TRACKERS = ["c1", "c13", "c123"]


def make_tracker(kind, net, learner=None):
    if kind == "c1":
        return Tracker(net, reid=False)
    if kind == "c13":
        return Tracker(net)
    return Tracker(net, cl=learner)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracker", default="c123", choices=TRACKERS)
    ap.add_argument("--seqs", nargs="*")
    ap.add_argument("--dataset", default="UAV123_10fps", choices=SUBSETS)
    args = ap.parse_args()

    seqs = load_sequences(args.dataset)
    names = args.seqs or list(seqs)
    tag = args.tracker + ("" if args.dataset == "UAV123_10fps" else f"_{args.dataset}") + ("" if DEVICE == "cpu" else f"_{DEVICE}")
    out = Path("results") / tag
    out.mkdir(parents=True, exist_ok=True)
    net = load()
    # one learner for the whole run, so what it learns carries over from one sequence to the next
    learner = ContinualLearner(net.box_head) if args.tracker == "c123" else None

    results, n_frames, t0 = [], 0, time.time()
    for name in names:
        frames, gt = seqs[name]
        pred = run(make_tracker(args.tracker, net, learner), frames, gt)
        np.savetxt(out / f"{name}.txt", pred, fmt="%.2f", delimiter=",")
        auc, prec = scores(pred, gt)
        results.append((auc, prec))
        n_frames += len(frames)
        print(f"{name:12s} AUC {auc:.3f}  P@20 {prec:.3f}")
    auc, prec = np.mean(results, axis=0)  # mean over sequences, as in OTB / pysot
    print(f"\n{args.tracker}: {len(names)} seqs  AUC {auc:.3f}  P@20 {prec:.3f}  "
          f"{n_frames / (time.time() - t0):.1f} FPS (incl. image loading)")
