"""Conditions that change during the video, baseline vs our full system (Components 1+2+3).

Each condition takes an equal share of the video: about 60% held, 40% cross-faded into the next.

    python -m demos.demo_cycle > results/cycle.log
        night -> fog -> day -> fog -> day -> night -> day, on the 5 occlusion videos   ->  demo/cycle_<seq>.mp4
    python -m demos.demo_cycle --weather car7
        day -> light, heavy, fast rain -> rain + fog -> night + rain + fog -> slow, heavy, fast snow -> snow + fog
        -> night + snow + fog -> day, on car7, person14_1 and bike1                   ->  demo/weather_<seq>.mp4

We can name the sequences to run. The rain and snow particles and the night noise carry on from one video
to the next within a run, so results/weather_sequence.log was made with one sequence per run:
    python -m demos.demo_cycle --weather car7; ... person14_1; ... bike1
For videos with an occlusion the log also gives the mean IoU after the target comes back.
"""
import argparse
import math

import numpy as np

from core.conditions import schedule
from core.model import load
from core.tracker import Tracker, full_system
from core.uav123 import first_gap, load_sequences
from demos.demo import track_video

CYCLE = ["night", "fog", "none", "fog", "none", "night", "none"]
CYCLE_SEQS = ["person14_1", "car7", "person16", "car14", "uav1_2"]
WEATHER = ["none", "rain_light", "rain_heavy", "rain_fast", "rain_fog", "night_rain_fog",
           "snow_slow", "snow_heavy", "snow_fast", "snow_fog", "night_snow_fog", "none"]
WEATHER_SEQS = ["car7", "person14_1", "bike1"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weather", action="store_true")
    ap.add_argument("seqs", nargs="*", help="sequences to run (default: all of the list above)")
    args = ap.parse_args()
    order, names, prefix = (WEATHER, WEATHER_SEQS, "weather") if args.weather else (CYCLE, CYCLE_SEQS, "cycle")
    names = args.seqs or names

    seqs = load_sequences()
    for name in names:
        frames, gt = seqs[name]
        occluded = np.isnan(gt[:, 0]).any()
        start, back = first_gap(gt)  # hidden in frames start .. back-1
        segment = math.ceil(len(frames) / len(order))
        fade = segment * 2 // 5
        net = load()
        trackers = {"Baseline: ORTrack (DeiT-Tiny)": Tracker(net, reid=False),
                    "Ours (Components 1+2+3)": full_system(net)}
        snaps = [max(start - 3, 1), (start + back) // 2, min(back + 15, len(frames) - 1), len(frames) - 1] if occluded else None
        per_frame = {}
        res, _ = track_video(frames, tuple(gt[0]), f"demo/{prefix}_{name}.mp4", schedule(order, segment - fade, fade), gt,
                             trackers=trackers, snaps_at=snaps, per_frame=per_frame)
        line = f"{name:11s} " + " | ".join(f"{k}: all {res[k]:.4f}" for k in res)
        if occluded:
            # per_frame starts at frame 1, so frame `back` is index back - 1
            line += f" | hidden {start}-{back - 1}, after: " + " | ".join(
                f"{k} {np.nanmean(v[back - 1:]):.4f}" for k, v in per_frame.items())
        print(line, flush=True)
