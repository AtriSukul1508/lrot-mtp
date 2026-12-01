"""Continual-learning test (Component 2) on a stream of conditions: day -> night -> fog -> day.

Each block is 8 different test sequences (never from the dev split); night and fog are synthetic
(conditions.py). Two numbers from the proposal are reported:
  Average Accuracy = mean AUC over the four blocks,
  Forgetting       = AUC of the first day block minus the AUC on the same sequences again at the end,
                     with the final model and learning switched off.

    python -m experiments.cl_eval > results/cl_eval.log
    python -m experiments.cl_eval c1 > results/cl_eval_c1.log      (Component 1 alone on the same stream)
"""
import sys

import numpy as np

from core.cl import ContinualLearner
from core.conditions import fog, night
from core.model import load
from core.tracker import Tracker
from core.uav123 import load_sequences, run, scores


def day(img):
    return img


def auc(tracker, frames, gt, condition):
    return scores(run(tracker, frames, gt, condition), gt)[0]


if __name__ == "__main__":
    seqs = load_sequences()
    test = [name for i, name in enumerate(seqs) if i % 5]
    pick = [test[i] for i in np.linspace(0, len(test) - 1, 32).astype(int)]  # 32 test sequences, spread out
    blocks = [("day A", day, pick[0:8]), ("night", night, pick[8:16]), ("fog", fog, pick[16:24]),
              ("day B", day, pick[24:32])]

    # (label, confidence needed to learn from a frame or None for no learning, re-identification on)
    if sys.argv[1:] == ["c1"]:
        configs = [("Component 1 only, no re-identification", None, False)]
    else:
        configs = [("Components 1+3, no continual learning", None, True),
                   ("Components 1+2+3, learn from conf >= 0.7", 0.7, True),
                   ("Components 1+2+3, learn from conf >= 0.5", 0.5, True)]

    for label, learn, reid in configs:
        net = load()
        learner = ContinualLearner(net.box_head) if learn else None
        res = {}
        for block, condition, names in blocks:
            res[block] = np.mean([auc(Tracker(net, reid=reid, cl=learner, learn=learn or 0.5), *seqs[n], condition)
                                  for n in names])
        day_a_again = np.mean([auc(Tracker(net, reid=reid), *seqs[n], day) for n in blocks[0][2]])  # learning off
        line = f"{label}: " + "  ".join(f"{k} {v:.3f}" for k, v in res.items())
        line += f"  | Average Accuracy {np.mean(list(res.values())):.3f}  Forgetting {res['day A'] - day_a_again:+.3f}"
        if learner:
            line += f"  ({learner.updates} updates)"
        print(line, flush=True)
