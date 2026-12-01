# Long-range object tracking on drones with continual learning and graph re-identification

M.Tech project implementation <br/>
Atri Sukul (CS25M206)  <br/>
**Guide: Dr. Chalavadi Vishnu**

## Problem statement

A drone should keep following one chosen object, such as a person or a vehicle, for an entire flight,
using only its on-board hardware. Seen from the air, such targets are often 10-20 pixels, move fast, get occluded,
and face changing light and weather, and the tracker must still run in real time. Existing lightweight UAV trackers are
frozen after training: they cannot adapt during the flight, and they cannot re-find a target once it is lost; fine-tuning
them on the stream makes them forget what they knew. This project adds continual learning during the flight, with
experience replay and knowledge distillation against forgetting, and graph-based re-identification after a loss,
evaluated on UAV123@10fps and the long-term UAV20L.

## Approach

| | What it does | Code |
| --- | --- | --- |
| Component 1 | Baseline: ORTrack (CVPR 2025), a one-stream ViT tracker with a DeiT-Tiny backbone (8.08M parameters: 5.59M backbone, 2.49M head). Our own reimplementation of the model, loading the official ORTrack weights unchanged. Not our contribution. | `core/model.py`, `core/tracker.py` |
| Component 2 | Continual learning on the prediction head during tracking. Confident, steady frames (s >= 0.5, every 3rd) become samples with the tracker's own box as label; every 20 samples the head takes 5 Adam steps (lr 1e-5) on 8 new + 8 replayed samples. Experience replay: a 256-sample reservoir over all earlier videos. Knowledge distillation: the head's 12 neck maps are pulled towards a frozen copy taken at each new video. The backbone stays frozen. | `core/cl.py` |
| Component 3 | Re-identification when the confidence drops below 0.3: a 3x3 grid of same-size crops, candidates linked into tracklets, and a small GNN (54,337 parameters, 2 message-passing rounds) that compares them with a memory of the target's appearance and picks one if p >= 0.5. | `core/tracker.py`, `core/gnn.py` |

## Results

Scores use the standard OTB/UAV123 toolkit convention of published work (frames where the target is out of view
count as failures for success and as hits for precision). Every number below is reproduced from the saved
predictions by `python -m experiments.score ...` (`results/scores_UAV123_10fps.log`, `results/scores_UAV20L.log`).

UAV123@10fps, all 123 sequences (best published lightweight: EATrack-DeiT 0.674 / 0.854):

| Tracker | Success AUC | Precision@20 |
| --- | --- | --- |
| Component 1 (baseline), `c1` | 0.669 | 0.859 |
| Components 1+3, `c13` | 0.677 | 0.868 |
| **Components 1+2+3, `c123`** | **0.682** | **0.872** |

On the 98 sequences outside the development split: 0.673, 0.679 and 0.686 (precision 0.863, 0.870, 0.879).

UAV20L, 20 long videos (GPU), with the best published lightweight trackers (as reported in AVTrack, Table III):

| Tracker | Success AUC | Precision@20 |
| --- | --- | --- |
| AVTrack-DeiT (published) | 0.682 | 0.856 |
| Aba-ViTrack (published) | 0.679 | 0.852 |
| Component 1 (baseline), `c1` | 0.675 | 0.883 |
| Components 1+3, `c13` | 0.682 | 0.892 |
| **Components 1+2+3, `c123`** | **0.695** | **0.907** |

Continual learning helps most after occlusions and on long videos (UAV20L car1 0.500 -> 0.711; UAV123@10fps
person14_1 0.165 -> 0.582, car7 0.369 -> 0.701, wakeboard6 0.604 -> 0.833); on UAV123@10fps 9 sequences are better by
more than 0.02 and 14 worse, one by a lot (truck2 0.784 -> 0.341). Forgetting stays near zero on a
day -> night -> fog -> day stream of 32 test sequences (`results/cl_eval.log`: +0.005 after 71 updates, -0.006 after 117).

Speed, tracker only (`python -m experiments.speed`, first 300 frames of car4, images loaded beforehand):

| Tracker | CPU frames/s | CPU ms/frame | GPU frames/s | GPU ms/frame |
| --- | --- | --- | --- | --- |
| Component 1 | 25.2 | 39.7 | 44.1 | 22.7 |
| Components 1+3 | 25.4 | 39.4 | 46.0 | 21.7 |
| Components 1+2+3 | 17.6 | 56.8 | 25.8 | 38.8 |

Between head updates the full system is as fast as Component 1; an update (once every 60 or more frames) blocks
tracking for about 2 s.

Development split: every 5th UAV123@10fps sequence (25). The GNN was trained on simulated losses from these
(888 graphs: 711 for training, 177 held out; 30 epochs, Adam, learning rate 1e-3; 97.6% correct on the held-out
graphs). The learning rate and distillation weight of Component 2 were chosen on a development stream; the other
settings are defaults. The remaining 98 sequences are test-only.

Other logs in `results/` (they compare trackers on the same frames and skip frames where the target is out of view):
`occlusion.log` (recovery after a full occlusion by day, at night and in fog), `weather_eval.log` (each synthetic
condition alone), `cycle.log` and `weather_sequence.log` (conditions changing during a video).

## Setup

    pip install -r requirements.txt

The dataset (UAV123@10fps) is expected in a folder called `Dataset_UAV123_10fps` next to this one or in
any parent folder. `models/` holds the ORTrack weights and our trained GNN. The original 30 fps UAV123 and the
long-term UAV20L come in one release; set `UAV123_ROOT` to its `UAV123` folder and add `--dataset UAV123` or
`--dataset UAV20L` to the benchmark.

`models/ortrack_deit_tiny_net.pth` is the network part of ORTrack's released checkpoint
`deit_tiny_patch16_224/ORTrack_ep0300.pth.tar` (the full 12-block model, not the distilled ORTrack-D),
unchanged. Source: [ORTrack](https://github.com/wuyou3474/ORTrack) (Wu et al., "Learning
Occlusion-Robust Vision Transformers for Real-Time UAV Tracking", CVPR 2025, MIT licence), from the
"Models & Raw Results" folder on [Google Drive](https://drive.google.com/drive/folders/1pXq5HHezldjOyFCj6DUrXl5H8r4KiGv3?usp=sharing).

GPU (optional): install the CUDA build of the same torch (`torch==2.7.1+cu128`, `torchvision==0.22.1+cu128`
from https://download.pytorch.org/whl/cu128) and set `TRACKER_DEVICE=cuda` before any command below
(PowerShell: `$env:TRACKER_DEVICE="cuda"`). Only the backbone moves to the GPU. UAV123@10fps was run on the CPU;
UAV20L and the stress tests on an RTX 2050. Repeated runs on the same machine give identical boxes; another device
rounds slightly differently, which can change single videos while the means stay close.

## Running

Run everything from this folder:

    python -m core.model                                   # check that the weights load
    python -m experiments.benchmark --tracker c123         # c1 | c13 | c123
    python -m experiments.benchmark --tracker c123 --dataset UAV20L
    python -m experiments.score c1 c13 c123 --per-seq      # score saved predictions
    python -m experiments.score --dataset UAV20L c1_UAV20L_cuda c13_UAV20L_cuda c123_UAV20L_cuda
    python -m experiments.speed                            # tracker speed
    python -m experiments.cl_eval                          # continual learning: day -> night -> fog -> day
    python -m experiments.occlusion_eval                   # getting the target back after a full occlusion
    python -m experiments.weather_eval rain_heavy          # one or more conditions (all if none given)
    python -m experiments.train_gnn                        # retrain the GNN on the dev split
    python -m demos.demo --seq car13 --cond night          # demo video in demo/
    python -m demos.demo --video clip.mp4 --box x,y,w,h    # video file
    python -m demos.demo_cycle                             # day/night/fog changing during the video
    python -m demos.demo_cycle --weather car7              # rain and snow sequence, one video per run
    python -m demos.replay --dataset UAV20L --seq car1 c1_UAV20L_cuda c123_UAV20L_cuda --start 1440   # saved runs side by side

## Folders

    core/         the tracker, continual learning, the GNN, synthetic conditions, dataset loading and metrics
    experiments/  scripts that produce the numbers in the report
    demos/        scripts that render the videos
    models/       weights
    results/      predictions and logs of the runs in the report
