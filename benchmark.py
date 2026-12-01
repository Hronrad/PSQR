import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score

from model import Circuit

DATA = Path(__file__).resolve().parent / "data"


def load(name, seed):
    fit = json.loads((DATA / "weights.json").read_text())[f"{name}-{seed}"]
    model = Circuit(name, fit["axis"])
    model.load_state_dict({k: torch.tensor(v) for k,v in fit["weights"].items()})
    return model.eval(), fit["threshold"]


@torch.inference_mode()
def score(model, x):
    return torch.cat([model(batch).sigmoid() for batch in torch.from_numpy(x).split(128)]).numpy()


def benchmark():
    torch.set_num_threads(1)
    with np.load(DATA / "spectra.npz") as d:
        train, test, y = d["train"], d["test"], d["y_test"]
    std = train.std(0)
    angles = np.pi*np.clip((test-train.mean(0))/np.where(std<1e-8,1.,std),-3.,3.)/3.
    print("Model       F1 (mean +/- SD)   AP (mean +/- SD)")
    for family in ("Schmidt","Separable","Reupload","IQP","HEA"):
        runs = []
        for seed in range(1281,1286):
            model, threshold = load(family,seed)
            pred = score(model,test if family=="Schmidt" else angles)
            runs.append((f1_score(y,pred>=threshold), average_precision_score(y,pred)))
        m, s = np.mean(runs,0), np.std(runs,0,ddof=1)
        print(f"{family:10}  {m[0]:.4f} +/- {s[0]:.4f}  {m[1]:.4f} +/- {s[1]:.4f}")


if __name__ == "__main__":
    benchmark()
