"""E8: our per-dimension progressive bounds vs EAHR's Per-Vector Scalar quantisation (PVS) bound.

PVS (arXiv 2608.07152, sec. 2.3.1): v ~ s_v z_v with s_v = |v|_inf/127, z_v int8; the same for q;
|q.v - qhat.vhat| <= |e_q||v| + |qhat||e_v|. For L2: |q-v|^2 = |q|^2 + |v|^2 - 2 q.v, so the
inner-product interval gives a distance lower bound. Reported: fraction of vectors whose lower bound
does not exclude them from the exact top-10 (they must be read in float32), and first-pass bytes."""

import sys

import h5py
import numpy as np


def load(path, n, nq, angular):
    if path.endswith(".npy"):
        return np.load(path)[:n].astype(np.float64), np.load(path.replace("_docs", "_queries"))[
            :nq
        ].astype(np.float64)
    f = h5py.File(path)
    X = np.asarray(f["train"][:n], np.float64)
    Q = np.asarray(f["test"][:nq], np.float64)
    if angular:
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    return X, Q


def pvs(v):
    s = np.abs(v).max(-1, keepdims=True) / 127.0
    s[s == 0] = 1.0
    z = np.clip(np.round(v / s), -127, 127)
    return s, z


path, n, nq, angular = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4] == "1"
X, Q = load(path, n, nq, angular)
d = X.shape[1]
sx, zx = pvs(X)
ex = np.linalg.norm(X - sx * zx, axis=1)
xn2, xn = (X**2).sum(1), np.linalg.norm(X, axis=1)
fr = []
for q in Q:
    sq, zq = pvs(q[None])[0][0], pvs(q[None])[1][0]
    qh = sq * zq
    eq = np.linalg.norm(q - qh)
    c = (zx @ zq) * sx[:, 0] * sq
    err = eq * xn + np.linalg.norm(qh) * ex
    ip_hi = c + err
    lb = np.maximum(q @ q + xn2 - 2 * ip_hi, 0)
    dist = xn2 - 2 * X @ q + q @ q
    tau = np.partition(dist, 9)[9]
    fr.append((lb <= tau).mean())
print(
    f"{path.split('/')[-1]} n={n} d={d}: EAHR-PVS bound leaves {np.mean(fr) * 100:.2f}% to refine; "
    f"first pass reads {d + 4} B/vector ({(d + 4) * n / 1e6:.1f} MB/query)"
)
