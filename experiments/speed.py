"""Tracker speed without image decoding: the first 300 frames of car4 (UAV123, 30 fps), images loaded beforehand.

    python -m experiments.speed                          # CPU
    TRACKER_DEVICE=cuda python -m experiments.speed      # backbone on the GPU
"""
import time

import cv2
import torch

from core.model import DEVICE, load
from core.tracker import Tracker, full_system
from core.uav123 import load_sequences

net = load()
frames, gt = load_sequences("UAV123")["car4"]
images = [cv2.imread(str(p)) for p in frames[:300]]

for name, make in (("c1", lambda: Tracker(net, reid=False)), ("c13", lambda: Tracker(net)), ("c123", lambda: full_system(net))):
    tracker = make()
    tracker.init(images[0], gt[0])
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    start = time.time()
    for img in images[1:]:
        tracker.update(img)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    print(f"{name:6s} {(len(images) - 1) / (time.time() - start):.1f} FPS ({DEVICE})")
