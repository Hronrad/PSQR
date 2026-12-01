import argparse
import copy

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score
from torch.utils.data import DataLoader, TensorDataset

from benchmark import DATA, score
from model import Circuit


def train(seed, epochs):
    if epochs < 1:
        raise ValueError("epochs must be positive")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    model = Circuit("Schmidt","YY")
    with np.load(DATA / "spectra.npz") as d:
        x,y,v,z = (d[k] for k in ("train","y_train","val","y_val"))
    ds = TensorDataset(torch.tensor(x),torch.tensor(y,dtype=torch.float32))
    torch.manual_seed(seed)
    loader = DataLoader(ds,batch_size=128,shuffle=True)
    loss = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(len(y)-y.sum())/y.sum()],dtype=torch.float32))
    opt = torch.optim.Adam(model.parameters(),lr=.025)
    best, stale = -1., 0
    for _ in range(epochs):
        model.train()
        for xb,yb in loader:
            opt.zero_grad(set_to_none=True)
            loss(model(xb),yb).backward()
            opt.step()
        pred = score(model.eval(),v)
        ap = average_precision_score(z,pred)
        if ap > best:
            best, weights, stale = ap, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale == 8:
                break
    model.load_state_dict(weights)
    p = score(model.eval(),v).astype(np.float64)
    grid = np.unique(p)
    if len(grid) > 512:
        grid = np.quantile(p,np.linspace(0,1,512))
    grid = np.unique(np.r_[p.min()-1e-9,grid,p.max()+1e-9])
    threshold = max(grid,key=lambda t: f1_score(z,p>=t))
    print(f"Validation AP {best:.4f}; threshold {threshold:.6f}")
    return model, threshold


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,default=1281)
    parser.add_argument("--epochs",type=int,default=32)
    args = parser.parse_args()
    train(args.seed,args.epochs)
