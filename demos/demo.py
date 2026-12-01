"""Demo video: the frame, what the network sees, and the output, for the baseline (ORTrack, DeiT-Tiny backbone) and our system.

    python -m demos.demo --seq car13 --cond night              # a UAV123 sequence, ground truth drawn in green
    python -m demos.demo --seq car7 --cond cycle               # conditions changing over time (conditions.CYCLE)
    python -m demos.demo --video clip.mp4 --box x,y,w,h        # any video, box of the target in the first frame

Writes demo/<name>.mp4 and demo/<name>.jpg (four frames side by side).
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from core.conditions import CONDITIONS, schedule
from core.model import load
from core.tracker import Tracker, full_system, crop, iou

GREEN, YELLOW, MAGENTA, WHITE = (80, 200, 80), (0, 215, 255), (255, 80, 255), (240, 240, 240)
H, PANEL = 540, 320  # video height and width of the side panel


def frames_from(source):
    """BGR frames from a list of image paths or from a video file."""
    if isinstance(source, (list, tuple)):
        for path in source:
            yield cv2.imread(str(path))
        return
    cap = cv2.VideoCapture(str(source))
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        yield frame
    cap.release()


def count_frames(source):
    if isinstance(source, (list, tuple)):
        return len(source)
    return int(cv2.VideoCapture(str(source)).get(cv2.CAP_PROP_FRAME_COUNT))


def make_trackers():
    """The baseline, and our full system."""
    net = load()
    return {"Baseline: ORTrack (DeiT-Tiny)": Tracker(net, reid=False),
            "Ours (Components 1+2+3)": full_system(net)}


def put_text(img, text, org, color=WHITE, scale=0.55, thickness=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def draw_box(img, box, color, scale, thickness=2):
    if box is not None and not np.isnan(box).any():
        x, y, w, h = (np.array(box) * scale).astype(int)
        cv2.rectangle(img, (x, y), (x + w, y + h), color, thickness)


def confidence_plot(histories, w=PANEL - 20, h=110):
    plot = np.full((h, w, 3), 30, np.uint8)
    cv2.line(plot, (0, int(h * 0.7)), (w, int(h * 0.7)), (70, 70, 70), 1)  # the 0.3 re-identification threshold
    for history, color in histories:
        v = np.array(history[-w:])
        if len(v) > 1:
            points = np.stack([np.arange(len(v)), h - 1 - v * (h - 2)], 1).astype(np.int32)
            cv2.polylines(plot, [points], False, color, 1, cv2.LINE_AA)
    return plot


def side_panel(full, model_input, histories, colours, searching):
    panel = np.full((H, PANEL, 3), 22, np.uint8)
    conf = cv2.resize(full.conf.clip(0, 1).astype(np.float32), (256, 256), interpolation=cv2.INTER_CUBIC).clip(0, 1)
    heat = cv2.applyColorMap((conf * 255).astype(np.uint8), cv2.COLORMAP_JET)
    alpha = (0.65 * conf / max(conf.max(), 1e-6))[..., None]
    put_text(panel, "MODEL INPUT  256x256 search crop", (10, 22), scale=0.45)
    panel[32:288, 32:288] = (model_input * (1 - alpha) + heat * alpha).astype(np.uint8)
    put_text(panel, f"magenta confidence = {full.score:.2f}", (10, 308), scale=0.45)
    put_text(panel, "CONFIDENCE OVER TIME", (10, 336), scale=0.45)
    panel[346:456, 10:PANEL - 10] = confidence_plot([(histories[k], colours[k]) for k in histories])
    put_text(panel, "MAGENTA TRACKER STATE", (10, 484), scale=0.45)
    put_text(panel, "searching 9 crops" if searching else "tracking", (10, 506), MAGENTA, 0.45)
    if getattr(full, "cl", None):
        put_text(panel, f"continual-learning updates: {full.cl.updates}", (10, 528), scale=0.45)
    return panel


def open_writer(path, size, fps):
    for codec in ("avc1", "mp4v"):  # H.264 plays everywhere; mp4v if this OpenCV build has no H.264
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
        if writer.isOpened():
            break
    return writer


def track_video(source, box, out, cond="none", gt=None, fps=10, trackers=None, snaps_at=None, per_frame=None):
    """Run two trackers on `source` and write the annotated video to `out` plus a 4-frame summary .jpg.

    cond is a name from CONDITIONS or a function f(img, frame index) -> (img, label), e.g. schedule().
    snaps_at picks the frames for the summary (default: evenly spaced).
    If per_frame is a dict it is filled with {tracker name: IoU per frame, NaN where the target is hidden}.
    Returns ({tracker name: mean IoU against gt, or None}, frames per second).
    """
    trackers = trackers or make_trackers()
    (base_name, _), (full_name, full) = trackers.items()
    colours = {base_name: YELLOW, full_name: MAGENTA}
    effect = cond if callable(cond) else (lambda img, i: (CONDITIONS[cond](img), cond))
    total = count_frames(source)
    snap_at = set(snaps_at or np.linspace(1, total - 1, 4).astype(int))
    ious = {k: [] for k in trackers}
    histories = {k: [] for k in trackers}
    snaps, writer, t0 = [], None, time.time()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)

    for i, frame in enumerate(frames_from(source)):
        img, cond_label = effect(frame, i)
        if i == 0:
            for t in trackers.values():
                t.init(img, box)
            scale = H / img.shape[0]
            W = int(img.shape[1] * scale)
            writer = open_writer(out, (W + PANEL, H), fps)
            continue

        model_input = crop(img, full.box, 4, 256)[0]  # exactly what the network gets this frame
        boxes = {k: t.update(img) for k, t in trackers.items()}
        for k, t in trackers.items():
            histories[k].append(t.score)
            if gt is not None and not np.isnan(gt[i]).any():
                ious[k].append(iou(boxes[k], gt[i]))
            if per_frame is not None and gt is not None:
                per_frame.setdefault(k, []).append(np.nan if np.isnan(gt[i]).any() else ious[k][-1])

        view = cv2.resize(img, (W, H))
        if gt is not None:
            draw_box(view, gt[i], GREEN, scale)
            put_text(view, "Ground truth", (12, H - 64), GREEN)
        for j, (k, b) in enumerate(boxes.items()):
            draw_box(view, b, colours[k], scale, 2 + j)
            mean_iou = f"   mean IoU {np.mean(ious[k]):.4f}" if ious[k] else ""
            put_text(view, f"{k}{mean_iou}", (12, H - 40 + 24 * j), colours[k])
        put_text(view, f"{out.stem}   condition: {cond_label}   frame {i}/{total - 1}", (12, 26), scale=0.6, thickness=2)
        searching = full.lost and getattr(full, "reid", True)  # Component 1 alone marks `lost` but never searches
        if searching:
            put_text(view, "LOW CONFIDENCE -> SEARCHING 9 CROPS", (12, 56), MAGENTA, 0.6, 2)

        canvas = np.hstack([view, side_panel(full, model_input, histories, colours, searching)])
        writer.write(canvas)
        if i in snap_at:
            snaps.append(canvas)

    writer.release()
    if len(snaps) == 4:
        summary = np.vstack([np.hstack(snaps[:2]), np.hstack(snaps[2:])])
        cv2.imwrite(str(out.with_suffix(".jpg")), summary, [cv2.IMWRITE_JPEG_QUALITY, 90])
    mean_ious = {k: (float(np.mean(v)) if v else None) for k, v in ious.items()}
    return mean_ious, (total - 1) / (time.time() - t0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq")
    ap.add_argument("--video")
    ap.add_argument("--box", help="x,y,w,h of the target in the first frame (with --video)")
    ap.add_argument("--cond", default="none", choices=list(CONDITIONS) + ["cycle"])
    args = ap.parse_args()

    if args.seq:
        from core.uav123 import load_sequences
        frames, gt = load_sequences()[args.seq]
        source, box, name = frames, tuple(gt[0]), args.seq
    else:
        source, box, gt, name = args.video, tuple(float(v) for v in args.box.split(",")), None, Path(args.video).stem
    suffix = "" if args.cond == "none" else f"_{args.cond}"
    cond = schedule() if args.cond == "cycle" else args.cond
    res, speed = track_video(source, box, f"demo/{name}{suffix}.mp4", cond, gt)

    if gt is not None:  # keep the scores of every demo (the report uses them)
        path = Path("demo/summary.json")
        summary = json.loads(path.read_text()) if path.exists() else {}
        summary[f"{name}{suffix}"] = dict(zip(("baseline", "ours"), res.values()))
        path.write_text(json.dumps(summary, indent=1))
    print(f"{name}{suffix}: " + " | ".join(f"{k}: mean IoU {v:.4f}" for k, v in res.items() if v is not None),
          f"| {speed:.1f} FPS (both trackers + rendering)")
