"""Synthetic weather and lighting, applied to the frames (ImageNet-C style).

We had no real night, fog, rain or snow drone footage, so these are painted on top of UAV123 frames:
night, fog, rain and snow, and combinations of them. In a combination fog goes on first, rain or snow
falls in front of the haze, and night darkens everything last.

Note: night() draws its noise from one module-level generator, so night results depend on how many
night frames were made before in the same run.
"""
import cv2
import numpy as np

_rng = np.random.default_rng(0)


def night(img):
    dark = 255 * (img / 255.0) ** 2.2 * 0.5
    return np.clip(dark + _rng.normal(0, 6, img.shape), 0, 255).astype(np.uint8)


def fog(img):
    haze = np.clip(img * 0.45 + 0.55 * 210, 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(haze, (5, 5), 0)


class Precip:
    """Rain or snow made of particles that keep falling from one frame to the next (one object = one shower).

    volume scales the number of drops or flakes. speed scales how far they fall per frame; fast rain also
    gets longer streaks and fast snow drifts sideways. Each particle has a depth z: near ones fall faster
    and look bigger.
    """

    def __init__(self, kind, volume=1.0, speed=1.0, seed=0):
        self.kind, self.volume, self.speed = kind, volume, speed
        self.rng, self.p = np.random.default_rng(seed), None

    def _scatter(self, h, w):
        n = int((1500 if self.kind == "rain" else 1000) * self.volume * w / 1280)
        self.p = dict(hw=(h, w), x=self.rng.uniform(0, w, n), y=self.rng.uniform(0, h, n),
                      z=self.rng.uniform(0.5, 1.0, n), ph=self.rng.uniform(0, 2 * np.pi, n), t=0)

    def __call__(self, img):
        h, w = img.shape[:2]
        sc, rain = h / 720, self.kind == "rain"
        if self.p is None or self.p["hw"] != (h, w):
            self._scatter(h, w)
        p = self.p
        p["t"] += 1
        vy = (28 if rain else 3.5) * self.speed * p["z"] * sc
        if rain:
            vx = 0.27 * vy
        else:
            vx = (1.2 * (self.speed - 0.5) + np.sin(p["ph"] + 0.15 * p["t"]) * p["z"]) * sc

        layer = np.zeros((h, w), np.float32)
        if rain:
            streak = 0.6 + 0.4 * self.speed  # how far a drop falls while the shutter is open
            for x, y, dx, dy in zip(p["x"], p["y"], vx * streak, vy * streak):
                cv2.line(layer, (int(x), int(y)), (int(x - dx), int(y - dy)), 1.0, 1)
            layer = cv2.GaussianBlur(layer, (3, 3), 0)[..., None] * 0.5
            base, colour = img * (0.85 - 0.04 * self.volume) + 20, 200  # overcast: darker and flatter
        else:
            radius = np.maximum(1, np.round((1 + 2 * (p["z"] - 0.5) * 2) * sc)).astype(int)
            for x, y, dx, dy, r in zip(p["x"], p["y"], vx, vy, radius):
                end = (int(x - dx * self.speed * 0.5), int(y - dy * self.speed * 0.5))  # fast flakes smear
                cv2.line(layer, (int(x), int(y)), end, 1.0, int(2 * r))
            layer = cv2.GaussianBlur(layer, (5, 5), 0)[..., None]
            base, colour = img * 0.75 + 0.25 * 200, 245  # snow light: brighter, less contrast

        p["x"] = (p["x"] + vx) % w
        p["y"] = p["y"] + vy
        fell = p["y"] >= h  # particles that left the bottom come back in at the top
        p["y"][fell] -= h
        p["x"][fell] = self.rng.uniform(0, w, fell.sum())
        return np.clip(base * (1 - layer) + colour * layer, 0, 255).astype(np.uint8)


def chain(*effects):
    def apply(img):
        for effect in effects:
            img = effect(img)
        return img
    return apply


# name: (kind, volume, speed)
PRECIP = {"rain": ("rain", 1, 1), "rain_light": ("rain", 0.4, 1), "rain_heavy": ("rain", 2.5, 1.1),
          "rain_slow": ("rain", 1, 0.5), "rain_fast": ("rain", 1.2, 1.8),
          "snow": ("snow", 1, 1), "snow_light": ("snow", 0.4, 1), "snow_heavy": ("snow", 2.5, 1),
          "snow_slow": ("snow", 1, 0.4), "snow_fast": ("snow", 1.3, 2.2)}
CONDITIONS = {"none": lambda img: img, "night": night, "fog": fog,
              **{name: Precip(*args) for name, args in PRECIP.items()},
              "rain_fog": chain(fog, Precip("rain")), "night_rain": chain(Precip("rain"), night),
              "night_rain_fog": chain(fog, Precip("rain"), night),
              "snow_fog": chain(fog, Precip("snow")), "night_snow_fog": chain(fog, Precip("snow"), night)}
CYCLE = ["none", "night", "fog", "none", "fog", "none", "night", "night", "none"]


def label(name):
    return "day" if name == "none" else name


def schedule(names=CYCLE, hold=60, fade=40):
    """A condition that changes over time. Each one is held for `hold` frames and then cross-faded into the
    next over `fade` frames; the list repeats. Returns f(img, frame index) -> (img, label)."""
    def apply(img, i):
        k, t = divmod(i, hold + fade)
        a, b = names[k % len(names)], names[(k + 1) % len(names)]
        w = max(0, t - hold + 1) / fade  # 0 while holding, then up to 1 during the fade
        if w == 0 or a == b:
            return CONDITIONS[a](img), label(a)
        mixed = cv2.addWeighted(CONDITIONS[a](img), 1 - w, CONDITIONS[b](img), w, 0)
        return mixed, f"{label(a)} -> {label(b)} {w:.0%}"
    return apply


if __name__ == "__main__":
    # check that the schedule holds, fades and repeats as intended
    f, img = schedule(hold=2, fade=2), np.full((4, 4, 3), 128, np.uint8)
    labels = [f(img, i)[1] for i in range(8)]
    assert labels[:2] == ["day", "day"] and labels[2].startswith("day -> night") and labels[4] == "night", labels
    assert (f(img, 0)[0] == img).all()
    print(labels)
