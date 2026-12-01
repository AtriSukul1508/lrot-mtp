"""Score saved predictions (results/<tag>/<sequence>.txt) with the standard OTB/UAV123 toolkit convention.

    python -m experiments.score c1 c13 c123                                           # UAV123@10fps
    python -m experiments.score --dataset UAV20L c1_UAV20L_cuda c13_UAV20L_cuda --per-seq

Each tracker is scored on the sequences its folder holds; the mean row also lists how many that is.
"""
import argparse
from pathlib import Path

import numpy as np

from core.uav123 import SUBSETS, load_sequences, scores

ap = argparse.ArgumentParser()
ap.add_argument("tags", nargs="+")
ap.add_argument("--dataset", default="UAV123_10fps", choices=SUBSETS)
ap.add_argument("--per-seq", action="store_true")
args = ap.parse_args()

seqs = load_sequences(args.dataset)
table = {}  # tag -> {sequence: (auc, precision)}
for tag in args.tags:
    folder = Path("results") / tag
    table[tag] = {n: scores(np.loadtxt(folder / f"{n}.txt", delimiter=","), gt)
                  for n, (_, gt) in seqs.items() if (folder / f"{n}.txt").exists()}

print(f"{args.dataset}: success AUC / precision at 20 px (target-absent frames count as failures for success)")
print(f"{'':12s}" + "".join(f"{t:>24s}" for t in args.tags))
if args.per_seq:
    for n in seqs:
        print(f"{n:12s}" + "".join(f"{table[t][n][0]:24.3f}" if n in table[t] else f"{'-':>24s}" for t in args.tags))
print(f"{'mean':12s}" + "".join(
    f"{'%.3f / %.3f (%d)' % (*np.mean(list(table[t].values()), 0), len(table[t])):>24s}" for t in args.tags))
