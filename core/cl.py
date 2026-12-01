"""Component 2: continual learning on the head, with experience replay plus knowledge distillation.

The backbone stays frozen, so a sample is just its 16x16 feature map (stored in FP16) and replay is cheap.
Only the centre head is trained.

- New samples come from confident frames where the box did not jump. The label is the tracker's own
  prediction; there are no human labels during tracking.
- The loss is the tracker's usual training loss: focal heatmap + 2 * GIoU + 5 * L1 (as in OSTrack/ORTrack).
- Every update also trains on a batch drawn from a reservoir of samples from earlier sequences.
- At the start of every sequence the head is copied and frozen as the teacher. On replayed samples the
  student's neck features are pulled towards the teacher's: L_KD = sum_k ||G_k(teacher) - G_k(student)||^2.
"""
import copy
import math
import random

import torch
import torch.nn.functional as F
from torchvision.ops import generalized_box_iou

from core.model import FEAT


def focal_loss(p, g):
    """CenterNet focal loss between a predicted heatmap p and a gaussian target g."""
    pos = g.eq(1)
    pos_loss = (torch.log(p) * (1 - p) ** 2)[pos].sum()
    neg_loss = (torch.log(1 - p) * p ** 2 * (1 - g) ** 4)[~pos].sum()
    return -(pos_loss + neg_loss) / pos.sum().clamp(min=1)


def cxcywh_to_xyxy(t):
    return torch.cat([t[:2] - t[2:] / 2, t[:2] + t[2:] / 2])[None]


class ContinualLearner:
    def __init__(self, head, every=20, steps=5, batch=8, replay_size=256, lr=1e-5, lam_kd=1.0, keep_every=3, seed=0):
        self.head = head
        self.every = every              # update after this many new samples
        self.steps, self.batch = steps, batch
        self.replay_size = replay_size
        self.lam_kd = lam_kd
        self.keep_every = keep_every    # only every 3rd good frame becomes a sample (neighbours are near duplicates)
        self.opt = torch.optim.Adam(head.parameters(), lr=lr)
        self.rng = random.Random(seed)  # fixed seed so replay sampling is repeatable
        self.new, self.replay = [], []
        self.seen = 0      # samples that have gone through the reservoir
        self.n_frames = 0
        self.updates = 0
        yy, xx = torch.meshgrid(torch.arange(FEAT), torch.arange(FEAT), indexing="ij")
        self.grid = (yy.float(), xx.float())

    def start_sequence(self):
        """Each new sequence is treated as a new task: the current head becomes the frozen teacher."""
        self.teacher = copy.deepcopy(self.head).eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)

    def observe(self, extras, good):
        self.n_frames += 1
        if not good or self.n_frames % self.keep_every:
            return
        iy, ix = extras["cell"]
        self.new.append(dict(feat=extras["feat"].half(), iy=iy, ix=ix,
                             size=extras["size"].clone(), off=extras["off"].clone()))
        if len(self.new) >= self.every:
            self._update()

    def _heatmap(self, s):
        """Gaussian at the target cell; the radius comes from the box size (min IoU 0.7), as in CenterNet/OSTrack."""
        w, h = (s["size"] * FEAT).tolist()
        a, b, c = 1, w + h, w * h * 0.3 / 1.7
        r = max(0, int((b - math.sqrt(b * b - 4 * a * c)) / 2))
        sigma = (2 * r + 1) / 6
        return torch.exp(-((self.grid[0] - s["iy"]) ** 2 + (self.grid[1] - s["ix"]) ** 2) / (2 * sigma ** 2))

    def _loss(self, samples, kd):
        feat = torch.cat([s["feat"].float() for s in samples])
        neck = []
        score, size, off = self.head(feat, keep=neck)
        loss = 0.0
        for b, s in enumerate(samples):
            iy, ix = s["iy"], s["ix"]
            pred = torch.cat([(torch.tensor([ix, iy]) + off[b, :, iy, ix]) / FEAT, size[b, :, iy, ix]])
            target = torch.cat([(torch.tensor([ix, iy]) + s["off"]) / FEAT, s["size"]])
            giou = 1 - generalized_box_iou(cxcywh_to_xyxy(pred), cxcywh_to_xyxy(target))[0, 0]
            loss = loss + focal_loss(score[b, 0], self._heatmap(s)) + 2 * giou + 5 * F.l1_loss(pred, target)
        loss = loss / len(samples)
        if kd:
            with torch.no_grad():
                teacher_neck = []
                self.teacher(feat, keep=teacher_neck)
            loss = loss + self.lam_kd * sum(F.mse_loss(a, b) for a, b in zip(neck, teacher_neck))
        return loss

    def _update(self):
        self.head.eval()  # BatchNorm keeps its running statistics; only the weights change
        for _ in range(self.steps):
            loss = self._loss(self.rng.sample(self.new, min(self.batch, len(self.new))), kd=False)
            if self.replay:
                old = self.rng.sample(self.replay, min(self.batch, len(self.replay)))
                loss = loss + self._loss(old, kd=True)
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
        # reservoir sampling: the buffer stays a uniform sample of everything seen so far
        for s in self.new:
            self.seen += 1
            if len(self.replay) < self.replay_size:
                self.replay.append(s)
            else:
                j = self.rng.randrange(self.seen)
                if j < self.replay_size:
                    self.replay[j] = s
        self.new = []
        self.updates += 1
