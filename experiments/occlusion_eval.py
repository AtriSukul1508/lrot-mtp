"""Does the tracker get the target back after it was fully hidden? Baseline (Component 1) vs the full system,
in day, night and fog (rain and snow are in weather_eval).

Score: mean IoU from the end of the first occlusion (first gap in the ground truth) to the end of the video.
Also renders three of the cases as demo videos.

    python -m experiments.occlusion_eval > results/occlusion.log
"""
import json

import cv2
import numpy as np

from core.conditions import CONDITIONS
from core.model import load
from core.tracker import Tracker, full_system, iou
from core.uav123 import first_gap, load_sequences
from demos.demo import track_video

SEQS = ["person14_1", "car7", "car14", "person16", "uav1_2"]  # target fully hidden once, then comes back
SHOW = [("person14_1", "none"), ("car7", "night"), ("person16", "fog")]
CONDS = ["none", "night", "fog"]


def per_frame_iou(net, frames, gt, cond, full):
    effect, hidden = CONDITIONS[cond], np.isnan(gt[:, 0])
    tracker = full_system(net) if full else Tracker(net, reid=False)
    tracker.init(effect(cv2.imread(str(frames[0]))), tuple(gt[0]))
    values = [1.0]
    for k, path in enumerate(frames[1:], 1):
        if hidden[k]:  # frames without ground truth are skipped (the tracker does not see them)
            values.append(np.nan)
        else:
            values.append(iou(tracker.update(effect(cv2.imread(str(path)))), gt[k]))
    return np.array(values)


if __name__ == "__main__":
    seqs, net = load_sequences(), load()
    for name in SEQS:
        back = first_gap(seqs[name][1])[1]
        for cond in CONDS:
            base, ours = (np.nanmean(per_frame_iou(net, *seqs[name], cond, full)[back:]) for full in (False, True))
            print(f"{name:12s} {cond:6s} vit {base:.2f}  ours {ours:.2f}", flush=True)

    summary = {}
    for name, cond in SHOW:
        frames, gt = seqs[name]
        start, back = first_gap(gt)
        base, ours = (per_frame_iou(net, frames, gt, cond, full) for full in (False, True))
        # summary frames: before, during the occlusion, ours back while the baseline is still lost, last frame
        recovered = [k for k in range(back, len(frames)) if ours[k] > 0.5 and base[k] < 0.1]
        snaps = [max(start - 3, 1), (start + back) // 2,
                 recovered[len(recovered) // 3] if recovered else back + 20, len(frames) - 1]
        trackers = {"Baseline: ORTrack (DeiT-Tiny)": Tracker(net, reid=False), "Ours (Components 1+2+3)": full_system(net)}
        res, _ = track_video(frames, tuple(gt[0]), f"demo/occlusion_{name}_{cond}.mp4", cond, gt,
                             trackers=trackers, snaps_at=snaps)
        summary[f"{name}_{cond}"] = dict(gap=[start, back], snaps=snaps, baseline=res["Baseline: ORTrack (DeiT-Tiny)"],
                                         ours=res["Ours (Components 1+2+3)"])
    with open("demo/occlusion_summary.json", "w") as f:
        json.dump(summary, f, indent=1)
