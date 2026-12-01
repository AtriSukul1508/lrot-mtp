"""Each synthetic condition on its own: mean success AUC on 5 test sequences (spread over the non-dev split),
for Component 1, Components 1+3 and Components 1+2+3.

    python -m experiments.weather_eval [condition ...]      (default: every condition in COND)

The report's table is one run of every condition on the GPU (the night noise generator is shared within a run,
so the night numbers depend on which conditions run before them):
    TRACKER_DEVICE=cuda python -m experiments.weather_eval > results/weather_eval.log
"""
import sys

import numpy as np

from core.conditions import CONDITIONS
from core.model import load
from core.tracker import Tracker, full_system
from core.uav123 import load_sequences, run, scores

COND = ["none", "rain", "rain_light", "rain_heavy", "rain_slow", "rain_fast", "snow", "snow_light", "snow_heavy",
        "snow_slow", "snow_fast", "rain_fog", "snow_fog", "night_rain_fog", "night_snow_fog"]


def mean_auc(make_tracker, names, seqs, condition):
    return np.mean([scores(run(make_tracker(), *seqs[n], condition), seqs[n][1])[0] for n in names])


if __name__ == "__main__":
    seqs = load_sequences()
    test = [name for i, name in enumerate(seqs) if i % 5]
    names = [test[i] for i in np.linspace(0, len(test) - 1, 5).astype(int)]
    net = load()
    for c in sys.argv[1:] or COND:
        condition = CONDITIONS[c]
        c1 = mean_auc(lambda: Tracker(net, reid=False), names, seqs, condition)
        c13 = mean_auc(lambda: Tracker(net), names, seqs, condition)
        full = mean_auc(lambda: full_system(net), names, seqs, condition)
        print(f"{c:15s} C1 {c1:.3f}  C1+3 {c13:.3f}  C1+2+3 {full:.3f}   sequences: {' '.join(names)}", flush=True)
