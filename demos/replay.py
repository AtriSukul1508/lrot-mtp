"""Side-by-side demo of two saved runs (no tracking is done): ground truth in green, the first run in yellow,
the second in magenta (with three runs: blue, yellow, magenta), with each run's overlap with the ground truth.

    python -m demos.replay --dataset UAV20L --seq person20 c13_UAV20L_cuda c123_UAV20L_cuda --at 300 900 1500

The runs are folders in results/. Writes demo/<seq>_<run1>_vs_<run2>.mp4 and a .jpg strip of the --at frames.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from core.tracker import iou
from core.uav123 import SUBSETS, load_sequences
from demos.demo import GREEN, MAGENTA, YELLOW, draw_box, put_text

NAMES = {"c1": "Baseline: ORTrack (DeiT-Tiny)", "c13": "Components 1+3", "c123": "Ours: Components 1+2+3"}

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="UAV20L", choices=SUBSETS)
ap.add_argument("--seq", required=True)
ap.add_argument("runs", nargs="+", help="two or three result folders")
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--end", type=int)
ap.add_argument("--at", type=int, nargs="*", default=[])
args = ap.parse_args()
assert len(args.runs) in (2, 3), "give two or three runs"
BLUE = (255, 150, 40)
colours = (YELLOW, MAGENTA) if len(args.runs) == 2 else (BLUE, YELLOW, MAGENTA)

frames, gt = load_sequences(args.dataset)[args.seq]
preds = [np.loadtxt(Path("results") / r / f"{args.seq}.txt", delimiter=",") for r in args.runs]
labels = [NAMES.get(r.split("_UAV")[0].removesuffix("_cuda"), r) for r in args.runs]
end = args.end or len(frames)
scale = 960 / cv2.imread(str(frames[0])).shape[1]

out = Path("demo")
out.mkdir(exist_ok=True)
name = f"{args.seq}_" + "_vs_".join(r.split("_UAV")[0].removesuffix("_cuda") for r in args.runs)
writer, strip = None, {}
for i in range(args.start, end):
    img = cv2.imread(str(frames[i]))
    img = cv2.resize(img, None, fx=scale, fy=scale)
    draw_box(img, gt[i], GREEN, scale)
    for k, (label, pred, colour) in enumerate(zip(labels, preds, colours)):
        draw_box(img, pred[i], colour, scale, 3)
    img = cv2.copyMakeBorder(img, 26 * len(preds) + 10, 0, 0, 0, cv2.BORDER_CONSTANT, value=(25, 25, 25))  # labels above the frame
    for k, (label, pred, colour) in enumerate(zip(labels, preds, colours)):
        overlap = "-" if np.isnan(gt[i]).any() else f"{iou(pred[i], gt[i]):.2f}"
        put_text(img, f"{label}  IoU {overlap}", (12, 28 + 26 * k), colour, 0.7, 2)
    put_text(img, f"{args.seq}  frame {i}   green: ground truth", (12, img.shape[0] - 14), scale=0.6)
    if writer is None:
        writer = cv2.VideoWriter(str(out / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, img.shape[1::-1])
    writer.write(img)
    if i in args.at:
        strip[i] = img
writer.release()
if strip:
    cv2.imwrite(str(out / f"{name}.jpg"), np.hstack([strip[i] for i in sorted(strip)]), [cv2.IMWRITE_JPEG_QUALITY, 85])
print("wrote", out / f"{name}.mp4", "and the strip" if strip else "")
