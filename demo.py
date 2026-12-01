from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from benchmark import DATA, load, score
from model import spectra


def detect(image, model, threshold):
    patches = np.lib.stride_tricks.sliding_window_view(image, (9,9))[::2,::2]
    yy, xx = np.indices(patches.shape[:2])
    centers = np.stack((4+2*xx, 4+2*yy), -1).reshape(-1,2)
    p = score(model,spectra(np.ascontiguousarray(patches.reshape(-1,9,9))))
    valid = np.flatnonzero(p >= threshold)
    keep = []
    for i in valid[np.argsort(p[valid])[::-1]]:
        if all(((centers[i]-pt)**2).sum() >= 16 for pt in keep):
            keep.append(centers[i])
            if len(keep) == 35:
                break
    return keep


def render():
    torch.set_num_threads(1)
    with np.load(DATA / "corner.npz") as d:
        clean, gt = d["image"], d["xy"][0]
    field = np.random.default_rng(67).standard_normal(clean.shape).astype(np.float32)
    model, threshold = load("Schmidt",1281)
    frames = []
    font = ImageFont.load_default(size=15)
    for sigma in np.linspace(0,.08,41):
        image = np.clip(clean+float(sigma)*field,0,1)
        points = detect(image,model,threshold)
        canvas = Image.new("RGB",(560,342),"#ffffff")
        pen = ImageDraw.Draw(canvas)
        pen.text((16,8),f"Schmidt-QPP   |   Gaussian noise SD {sigma:.3f}",font=font,fill="#172326")
        gray = Image.fromarray(np.uint8(image*255)).resize((256,256),Image.Resampling.NEAREST)
        for left,label in ((16,"Input"),(288,f"Detections: {len(points)}")):
            pen.text((left,37),label,font=font,fill="#172326")
            canvas.paste(gray,(left,60))
        for x,y in points:
            x,y = 290+4*x,62+4*y
            pen.line((x-4,y-4,x+4,y+4),fill="#ff503c",width=2)
            pen.line((x-4,y+4,x+4,y-4),fill="#ff503c",width=2)
        x,y = 290+4*gt[0],62+4*gt[1]
        pen.ellipse((x-7,y-7,x+7,y+7),outline="#50e384",width=2)
        pen.text((16,320),"Green ring: annotation     Red crosses: thresholded detections",font=font,fill="#172326")
        frames.append(canvas)
    path = Path(__file__).parent / "media/gaussian.gif"
    path.parent.mkdir(exist_ok=True)
    frames[0].save(path,save_all=True,append_images=frames[1:],duration=110,loop=0,disposal=2)


if __name__ == "__main__":
    render()
