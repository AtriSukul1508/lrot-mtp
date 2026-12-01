"""UAV123 benchmarks: loading the sequences, the standard OPE scores, and running a tracker over one sequence.

UAV123@10fps (the default, used for every result in the report) is expected in a folder `Dataset_UAV123_10fps`
next to this repository or in any parent folder. The original 30 fps UAV123 and the long-term UAV20L come in
one release (folder `UAV123` with `configSeqs.m`, `anno/`, `data_seq/`); set UAV123_ROOT to that folder.
"""
import os
import re
from pathlib import Path

import cv2
import numpy as np


ROOT = next(p / "Dataset_UAV123_10fps" / "UAV123_10fps" for p in Path(__file__).resolve().parents
            if (p / "Dataset_UAV123_10fps").exists())
FULL_ROOT = Path(os.environ.get("UAV123_ROOT", "UAV123"))
SUBSETS = ["UAV123_10fps", "UAV123", "UAV20L"]


def load_sequences(subset="UAV123_10fps"):
    """{name: (frame paths, ground truth [N, 4] with NaN where the target is not visible)}, read from configSeqs.m.
    subset: UAV123_10fps (default), UAV123 (30 fps) or UAV20L."""
    root = ROOT if subset == "UAV123_10fps" else FULL_ROOT
    config = (root / "configSeqs.m").read_text()
    block = re.search(rf"seq{subset}\s*=\s*\{{(.*?)\}};", config, re.S).group(1)
    pattern = r"'name','(\w+)','path','[^']*\\(\w+)\\(\w+)\\','startFrame',(\d+),'endFrame',(\d+)"
    seqs = {}
    for name, data_dir, folder, start, end in re.findall(pattern, block):
        frames = [root / "data_seq" / data_dir / folder / f"{i:06d}.jpg" for i in range(int(start), int(end) + 1)]
        gt = np.genfromtxt(root / "anno" / subset / f"{name}.txt", delimiter=",", dtype=float)
        assert len(gt) == len(frames), name
        seqs[name] = (frames, gt)
    return seqs


def iou(a, b):
    """Row-wise IoU of two [N, 4] arrays of (x, y, w, h) boxes."""
    x1, y1 = np.maximum(a[:, 0], b[:, 0]), np.maximum(a[:, 1], b[:, 1])
    x2 = np.minimum(a[:, 0] + a[:, 2], b[:, 0] + b[:, 2])
    y2 = np.minimum(a[:, 1] + a[:, 3], b[:, 1] + b[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    return inter / (a[:, 2] * a[:, 3] + b[:, 2] * b[:, 3] - inter)


def scores(pred, gt):
    """Success AUC and precision at 20 px over all frames, as in the OTB/UAV123 toolkits used by published work:
    a frame where the target is not visible gets overlap -1 (a failure for success) and centre error -1
    (which those toolkits count as a hit for precision)."""
    ok = ~np.isnan(gt).any(1)
    overlap = np.full(len(gt), -1.0)
    overlap[ok] = iou(pred[ok], gt[ok])
    centre_error = np.full(len(gt), -1.0)
    centre_error[ok] = np.linalg.norm((pred[ok, :2] + pred[ok, 2:] / 2) - (gt[ok, :2] + gt[ok, 2:] / 2), axis=1)
    auc = np.mean([(overlap > t).mean() for t in np.linspace(0, 1, 21)])
    return auc, (centre_error <= 20).mean()


def run(tracker, frames, gt, condition=None):
    """One-pass evaluation: start from the ground-truth box in frame 0, then track to the end.
    `condition` optionally changes every image first (see conditions.py)."""
    read = (lambda p: condition(cv2.imread(str(p)))) if condition else (lambda p: cv2.imread(str(p)))
    pred = np.zeros_like(gt)
    pred[0] = gt[0]
    tracker.init(read(frames[0]), tuple(gt[0]))
    for i in range(1, len(frames)):
        pred[i] = tracker.update(read(frames[i]))
    return pred


def first_gap(gt):
    """(first frame where the target is hidden, first frame where it is visible again)."""
    hidden = np.isnan(gt[:, 0])
    start = int(np.argmax(hidden))
    return start, start + int(np.argmax(~hidden[start:]))
