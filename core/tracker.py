"""The tracking loop.

Component 1 is ORTrack (DeiT-Tiny backbone, official weights) from model.py.
Component 2 is continual learning on the head (cl.py): passed in as `cl`, it learns from confident frames during
tracking, with experience replay and knowledge distillation against forgetting.
Component 3 (re-identification) kicks in when the confidence drops below `lost`: candidates from a 3x3 grid of crops
are linked into tracklets and a small GNN (gnn.py) picks the one that is the target.
"""
import copy
import math

import cv2
import numpy as np
import torch

from core.cl import ContinualLearner
from core.gnn import WINDOW, build_graph
from core.gnn import load as load_gnn
from core.model import FEAT, load

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
_hann_1d = 0.5 * (1 - torch.cos(2 * math.pi / (FEAT + 1) * torch.arange(1, FEAT + 1)))
HANN = torch.outer(_hann_1d, _hann_1d)  # cosine window over the score map, same as OSTrack / ORTrack


def crop(img, box, factor, out):
    """Square crop of side ceil(sqrt(w*h) * factor) around the box centre, zero padded, resized to out x out.
    Also returns the resize factor."""
    x, y, w, h = box
    side = max(math.ceil(math.sqrt(w * h) * factor), 1)
    x1, y1 = round(x + w / 2 - side / 2), round(y + h / 2 - side / 2)
    H, W = img.shape[:2]
    patch = np.zeros((side, side, 3), img.dtype)
    sx1, sy1, sx2, sy2 = max(x1, 0), max(y1, 0), min(x1 + side, W), min(y1 + side, H)
    if sx2 > sx1 and sy2 > sy1:
        patch[sy1 - y1:sy2 - y1, sx1 - x1:sx2 - x1] = img[sy1:sy2, sx1:sx2]
    return cv2.resize(patch, (out, out)), out / side


def to_tensor(patch):
    return (torch.from_numpy(patch).float().permute(2, 0, 1)[None] / 255 - MEAN) / STD


def iou(a, b):
    """IoU of two (x, y, w, h) boxes."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    inter = max(x2 - x1, 0) * max(y2 - y1, 0)
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


def link(tracklets, detections, t):
    """Add this frame's detections (box, emb, conf) to the tracklets by overlap, most confident first.
    Tracklets that got nothing for WINDOW frames are dropped."""
    used = set()
    for box, emb, conf in sorted(detections, key=lambda d: -d[2]):
        k = next((k for k, tr in enumerate(tracklets) if k not in used and iou(tr[-1][0], box) > 0.3), None)
        if k is None:
            tracklets.append([])
            k = len(tracklets) - 1
        tracklets[k].append((box, emb, conf, t))
        used.add(k)
    return [tr for tr in tracklets if t - tr[-1][3] < WINDOW]


class Tracker:
    """reid=False gives Component 1 alone; reid=True adds Component 3 (GNN re-identification);
    cl=ContinualLearner(net.box_head) adds Component 2, continual learning on the head."""

    def __init__(self, net=None, reid=True, cl=None, lost=0.3, learn=0.5, remember=0.7, mem_size=8, mem_every=10):
        self.net = net or load()
        self.reid, self.cl = reid, cl
        self.gnn = load_gnn() if reid else None
        self.lost_thr = lost          # below this the target counts as lost and the next frame re-identifies
        self.learn = learn            # min confidence for a frame to become a learning sample
        self.remember = remember      # min confidence for a frame to update the target memory
        self.mem_size, self.mem_every = mem_size, mem_every

    @torch.no_grad()
    def _run(self, img, around):
        """Run the network on one search crop centred on `around`.
        Returns (peak score, box in image coordinates, unit embedding of the chosen cell, extras)."""
        patch, scale = crop(img, around, 4, 256)
        x = to_tensor(patch)
        feat = self.net.features(self.z, x)
        score, size, off = self.net.box_head(feat)
        response = score[0, 0] * HANN
        iy, ix = divmod(int(response.argmax()), FEAT)
        cx = (ix + off[0, 0, iy, ix].item()) / FEAT * 256 / scale
        cy = (iy + off[0, 1, iy, ix].item()) / FEAT * 256 / scale
        w, h = size[0, 0, iy, ix].item() * 256 / scale, size[0, 1, iy, ix].item() * 256 / scale
        half = 128 / scale
        cx += around[0] + around[2] / 2 - half
        cy += around[1] + around[3] / 2 - half
        box = [cx - w / 2, cy - h / 2, w, h]
        emb = feat[0, :, iy, ix]  # 192-d appearance of the predicted cell
        extras = dict(feat=feat, cell=(iy, ix), size=size[0, :, iy, ix], off=off[0, :, iy, ix], score=score[0, 0])
        return float(score.max()), box, emb / emb.norm(), extras

    def init(self, img, box):
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.box = [float(v) for v in box]
        self.z = to_tensor(crop(img, self.box, 2, 128)[0])
        self.score, self.lost, self.frame = 1.0, False, 0
        self.tracklets = []
        self.last_good = (self.box, 0)
        _, _, emb, _ = self._run(img, self.box)
        self.memory = [emb]  # memory[0] is the first-frame appearance and is never dropped
        if self.cl:
            self.cl.start_sequence()

    def _grid(self, img):
        """Candidates from a 3x3 grid of same-size crops around the last box; index 4 is the normal crop."""
        x, y, w, h = self.box
        step = 0.75 * math.ceil(math.sqrt(w * h) * 4)
        return [self._run(img, [x + dx * step, y + dy * step, w, h]) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]

    def _reidentify(self, img):
        candidates = self._grid(img)
        self.tracklets = link(self.tracklets, [(c[1], c[2], c[0]) for c in candidates], self.frame)
        emb = torch.stack(self.memory).mean(0)
        target = dict(emb=emb / emb.norm(), box=self.last_good[0], t=self.last_good[1])
        x, e, src, dst, target_edges = build_graph(target, self.tracklets)
        with torch.no_grad():
            p = self.gnn(x, e, src, dst)[target_edges].sigmoid()
        j = int(p.argmax())
        last = self.tracklets[j][-1]
        if p[j] >= 0.5 and last[3] == self.frame:  # the GNN picked a tracklet that is visible in this frame
            return next(c for c in candidates if c[1] is last[0])
        return candidates[4]

    def update(self, img):
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        H, W = img.shape[:2]
        self.frame += 1
        if self.reid and self.lost:
            s, box, emb, extras = self._reidentify(img)
        else:
            s, box, emb, extras = self._run(img, self.box)
            self.tracklets = []
        self.score, self.conf = s, extras["score"].numpy()
        self.lost = s < self.lost_thr

        # clip to the frame, keeping at least 10 px inside
        prev_box = self.box
        x1, y1 = min(max(box[0], 0), W - 10), min(max(box[1], 0), H - 10)
        self.box = [x1, y1, max(10, min(box[0] + box[2], W) - x1), max(10, min(box[1] + box[3], H) - y1)]

        steady = iou(self.box, prev_box) >= 0.3  # the box did not jump
        if s >= self.remember and steady:
            self.last_good = (self.box, self.frame)
            if self.frame % self.mem_every == 0:  # keep the first look plus the latest mem_size - 1 looks
                self.memory = self.memory[:1] + self.memory[1:][-(self.mem_size - 2):] + [emb]
        if self.cl:
            self.cl.observe(extras, s >= self.learn and steady)
        return tuple(self.box)


def full_system(net):
    """Components 1+2+3 with a fresh learner on its own copy of the network, so the head it fine-tunes is not shared
    with other trackers in the same run (each video starts from the original head)."""
    net = copy.deepcopy(net)
    return Tracker(net, cl=ContinualLearner(net.box_head))
