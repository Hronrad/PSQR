import csv
import gzip
from collections import defaultdict
from pathlib import Path
from statistics import mean

DATA = Path(__file__).parent / "data"


def replay():
    counts = defaultdict(lambda: [0,0,0])
    with gzip.open(DATA / "spatial.csv.gz","rt") as f:
        for r in csv.DictReader(f):
            v = counts[r["model"],r["seed"],r["draw"]]
            for i,k in enumerate(("tp","fp","fn")):
                v[i] += int(r[k])
    f1 = defaultdict(list)
    for (model,_,_), (tp,fp,fn) in counts.items():
        f1[model].append(2*tp/(2*tp+fp+fn))
    for k,v in f1.items():
        print(f"{k:10} Gaussian spatial F1: {mean(v):.3f}")
    ap = defaultdict(list)
    with (DATA / "impulse.csv").open() as f:
        for r in csv.DictReader(f):
            ap[r["model"],r["regime"]].append(float(r["ap"]))
    for model in ("Schmidt","MLP-geom"):
        gain = mean(ap[model,"mixed"])-mean(ap[model,"clean"])
        print(f"{model:10} Impulse AP gain: {100*gain:.2f} percentage points")


if __name__ == "__main__":
    replay()
