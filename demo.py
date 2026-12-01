import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch import nn

from benchmark import DATA, load, score
from model import spectra


def suppress(ranked):
    keep = []
    for point in ranked:
        if all(np.sum((point - other) ** 2) >= 16 for other in keep):
            keep.append(point)
            if len(keep) == 35:
                break
    return np.array(keep).reshape(-1, 2)


def thresholded(centers, p, threshold):
    valid = np.flatnonzero(p >= threshold)
    return suppress(centers[valid[np.argsort(p[valid])[::-1]]])


class Detectors:
    def __init__(self):
        config = json.loads((DATA / "demo-baselines.json").read_text())
        self.logit, self.geom = config["logistic"], config["mlp"]
        self.fast = cv2.FastFeatureDetector_create(threshold=20, nonmaxSuppression=True)
        self.qnn, self.cut = load("Schmidt", 1281)
        self.mlp = nn.Sequential(nn.Linear(4, 4), nn.Tanh(), nn.Linear(4, 1), nn.Flatten(0))
        self.mlp.load_state_dict({k: torch.tensor(v) for k, v in self.geom["weights"].items()})
        self.mlp.eval()

    def __call__(self, image):
        windows = np.lib.stride_tricks.sliding_window_view(image, (9, 9))[::2, ::2]
        yy, xx = np.indices(windows.shape[:2])
        centers = 4 + 2 * np.stack((xx, yy), -1).reshape(-1, 2)
        x = spectra(np.ascontiguousarray(windows.reshape(-1, 9, 9)))
        a, b = x.clip(0).T
        s = a + b
        log = self.logit
        coords = np.column_stack((np.log(s + 1e-8), (4*a*b / (s*s + 1e-8)).clip(0, 1)))
        z = ((coords - np.float32(log["mean"])) / np.float32(log["std"])).clip(-3, 3)
        lp = 1 / (1 + np.exp(-((z * log["w"]).sum(1) + log["b"])))
        a, b, s = map(torch.from_numpy, (a, b, s))
        mu = torch.where(s > 1e-8, a/s.clamp_min(1e-8), 1.).clamp(1e-6, 1-1e-6)
        eta = torch.where(s > 1e-8, 4*a*b / (s*s).clamp_min(1e-8), 0.).clamp(0, 1)
        geom = torch.stack((mu.sqrt(), (1-mu).sqrt(), s.log1p(), eta), 1).numpy()
        geom -= self.geom["mean"]
        geom /= self.geom["std"]
        keypoints = self.fast.detect(np.uint8(image * 255), None)
        ordered = sorted(((k.response, *k.pt) for k in keypoints), reverse=True)
        return {
            "Logistic": thresholded(centers, lp, log["threshold"]),
            "FAST": suppress(np.asarray([p[1:] for p in ordered])),
            "MLP": thresholded(centers, score(self.mlp, geom), self.geom["threshold"]),
            "Schmidt-QPP": thresholded(centers, score(self.qnn, x), self.cut),
        }


def frame(image, gt, detections, sigma):
    canvas = Image.new("RGB", (470, 570), "#ffffff")
    pen = ImageDraw.Draw(canvas)
    title, font = (ImageFont.load_default(size=n) for n in (19, 15))
    ink, muted = "#192731", "#435765"
    pen.text((16, 8), "Corner detection in Gaussian noise", font=title, fill=ink)
    pen.text((16, 36), f"Noise SD  {sigma:.3f}", font=font, fill=muted)
    pen.ellipse((193, 41, 203, 51), outline="#13894c", width=2)
    pen.text((210, 36), "True corner", font=font, fill=muted)
    pen.line((326, 41, 334, 49), fill="#cd3530", width=2)
    pen.line((326, 49, 334, 41), fill="#cd3530", width=2)
    pen.text((342, 36), "Detection", font=font, fill=muted)
    tile = Image.fromarray(np.uint8(image * 255)).resize((192, 192), Image.Resampling.NEAREST)
    for k, (name, points) in enumerate(detections.items()):
        x0, y0 = 16 + (k % 2) * 235, 63 + (k // 2) * 254
        hit = int(np.any(np.linalg.norm(points - gt, axis=1) <= 3))
        pen.text((x0, y0), name, font=title, fill=ink)
        y0 += 28
        canvas.paste(tile, (x0, y0))
        for x, y in points:
            px, py = x0 + 1 + 3*x, y0 + 1 + 3*y
            pen.line((px-3, py-3, px+3, py+3), fill="#f24b35", width=2)
            pen.line((px-3, py+3, px+3, py-3), fill="#f24b35", width=2)
        px, py = x0 + 1 + 3*gt[0], y0 + 1 + 3*gt[1]
        pen.ellipse((px-6, py-6, px+6, py+6), outline="#29dc79", width=2)
        pen.text((x0, y0+194), f"{hit} hit  /  {len(points)-hit} false", font=font, fill=muted)
    return canvas


def render():
    torch.set_num_threads(1)
    with np.load(DATA / "corner.npz") as d:
        clean, gt = d["image"], d["xy"][0]
    field = np.random.default_rng(67).standard_normal(clean.shape).astype(np.float32)
    detectors = Detectors()
    frames = []
    for sigma in np.linspace(0, .08, 41):
        image = np.clip(clean + float(sigma)*field, 0, 1)
        frames.append(frame(image, gt, detectors(image), sigma))
    durations = [130] * len(frames)
    durations[0], durations[20], durations[-1] = 500, 1100, 700
    path = Path(__file__).parent / "media/gaussian-comparison.gif"
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0, disposal=2)


if __name__ == "__main__":
    render()
