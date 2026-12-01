import json

import numpy as np

from pathlib import Path


def replay():
    panel = json.loads((Path(__file__).parent / "data/hardware.json").read_text())
    head, ideal = panel["head"], np.array(list(panel["ideal"].values()))
    for chip, runs in panel["counts"].items():
        freq = {k: np.array(v) / sum(v) for k,v in runs.items()}
        # Calibration names use q0q1; measured bit strings are ordered q1q0.
        cal = np.column_stack([freq["cal_pre_"+k] for k in ("00","10","01","11")])
        for mode in ("raw","corrected"):
            def distribution(name):
                if mode == "raw":
                    return freq[name]
                f = np.linalg.solve(cal, freq[name]).clip(0)
                return f/f.sum()
            scores = []
            for idx in panel["ideal"]:
                z, x = (distribution(f"c2_{idx}_{b}") for b in ("Z","X0"))
                obs = 1-2*np.array([z[1]+z[3], z[1]+z[2], z[2]+z[3], x[1]+x[3]])
                scores.append(1/(1+np.exp(-np.dot(head["head_weight"],obs)-head["head_bias"])))
            p, t = np.asarray(scores), head["threshold"]
            print(f"{chip:10} {mode:10} {sum((p>=t)==(ideal>=t))}/{len(p)}  MAE {np.abs(p-ideal).mean():.5f}")


if __name__ == "__main__":
    replay()
