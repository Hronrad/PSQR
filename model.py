import numpy as np
import torch
from torch import nn


def psqr(matrix, *, full):
    """Row-major vec(sqrt(A/Tr A)) or its eigenbasis-independent Schmidt state."""
    a = np.asarray(matrix, dtype=np.complex128)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or not np.isfinite(a).all():
        raise ValueError("Expected a finite square matrix")
    scale = np.max(np.abs(a), initial=0.0)
    if scale == 0 or not np.allclose(a / scale, a.conj().T / scale):
        raise ValueError("Expected a nonzero Hermitian matrix")
    w, u = np.linalg.eigh(a / scale)
    if w.min() < -1e-12 * np.max(abs(w)):
        raise ValueError("Expected a positive-semidefinite matrix")
    w = w.clip(0)
    s = np.sqrt(w / w.sum())
    return ((u * s) @ u.conj().T if full else np.diag(s[::-1])).ravel()


def spectra(patches):
    y, x = np.gradient(np.asarray(patches, np.float32), axis=(1, 2))
    xx, xy, yy = ((a*b).sum(axis=(1, 2)) for a, b in ((x,x),(x,y),(y,y)))
    a = np.stack((xx, xy, xy, yy), axis=-1).reshape(-1, 2, 2)
    return np.linalg.eigvalsh(a.astype(np.float64))[:, ::-1].astype(np.float32)


def rotate(state, axis, q, angle):
    a = angle / 2
    if axis == "y":
        c, s = a.cos(), a.sin()
        entries = (c, -s, s, c)
    else:
        z = torch.exp(-1j * a)
        zero = torch.zeros_like(z)
        entries = (z, zero, zero, z.conj())
    gate = torch.stack(entries, -1).to(torch.complex64).reshape(-1, 2, 2)
    v = state.reshape(-1, 2, 2).movedim(q+1, -1)
    v = torch.einsum("bij,b...j->b...i", gate.expand(len(v), -1, -1), v)
    return v.movedim(-1, q+1).reshape(-1, 4)


class Circuit(nn.Module):
    """Two layers, 25 trainable parameters. Forward returns the pre-sigmoid score."""
    def __init__(self, family="Schmidt", axis="XX"):
        super().__init__()
        if family not in {"Schmidt","HEA","Separable","IQP","Reupload"} or axis not in {"XX","YY"}:
            raise ValueError((family, axis))
        self.family, self.axis = family, axis
        self.theta = nn.Parameter(.05 * torch.randn(2, 2, 3))
        if family == "Schmidt":
            self.energy_scale = nn.Parameter(.05 * torch.randn(2, 2))
            self.eta_scale = nn.Parameter(.05 * torch.randn(2, 2))
        else:
            self.gains = nn.Parameter(torch.zeros(2, 2, 2))
        self.head = nn.Linear(4, 1)

    def _encode(self, state, x):
        for q in range(2):
            a = x[:, q]
            state = rotate(state, "y", q, torch.full_like(a, torch.pi/2) if self.family == "IQP" else a)
            state = rotate(state, "z", q, a)
        if self.family == "IQP":
            phase = torch.exp(-.5j * x.prod(1))
            state = state * torch.stack((phase, phase.conj(), phase.conj(), phase), 1)
        for q in range(2):
            for k, axis in enumerate("yz"):
                state = rotate(state, axis, q, (x*self.gains[q,k]).sum(1))
        return state

    def forward(self, x):
        state = torch.zeros((len(x), 4), dtype=torch.complex64, device=x.device)
        state[:, 0] = 1
        if self.family == "Schmidt":
            a, b = x.clamp_min(0).T
            energy = a+b
            mu = torch.where(energy > 1e-8, a/energy.clamp_min(1e-8), 1.).clamp(1e-6, 1-1e-6)
            eta = torch.where(energy > 1e-8, 4*a*b/energy.square().clamp_min(1e-8), 0.).clamp(0, 1)
            state = rotate(state, "y", 0, 2*mu.sqrt().acos())[:, [0,1,3,2]]
        elif self.family != "Reupload":
            state = self._encode(state, x)
        for layer in range(2):
            if self.family == "Reupload":
                state = self._encode(state, x)
            for q in range(2):
                if self.family == "Schmidt":
                    state = rotate(state, "z", q, self.energy_scale[layer,q]*energy.log1p())
                    state = rotate(state, "y", q, self.eta_scale[layer,q]*eta)
                for angle, axis in zip(self.theta[layer,q], "zyz"):
                    state = rotate(state, axis, q, angle)
            if self.family != "Separable":
                state = state[:, [0,1,3,2]]
        p = (state.conj()*state).real
        signs = p.new_tensor([[1,1,-1,-1], [1,-1,1,-1], [1,-1,-1,1]])
        corr1 = state[:,0].conj()*state[:,3]
        corr2 = state[:,1].conj()*state[:,2]
        obs = [p @ row for row in signs] + [2*(corr1+corr2 if self.axis == "XX" else corr2-corr1).real]
        return self.head(torch.stack(obs, 1)).flatten()
