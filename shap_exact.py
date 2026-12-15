"""Fast exact SHAP for a linear SVC with probability=True (same values KernelExplainer gives)."""
import numpy as np
from math import factorial

def make_proba_table(model, n=20000):
    """predict_proba depends only on the decision value, so tabulate it once."""
    w = model.coef_.ravel(); b = float(model.intercept_[0])
    span = np.abs(w).sum() * 1.5 + 5
    t = np.linspace(-span, span, n)                 # decision values f = b + t
    pts = np.outer(t, w / (w @ w))                  # points whose decision value is b + t
    p = model.predict_proba(pts)[:, 1]
    return np.c_[t + b, p]                          # columns: f, P(At Risk)

M_MASKS = {}
def _masks(M):
    if M not in M_MASKS:
        idx = np.arange(2 ** M)
        masks = ((idx[:, None] >> np.arange(M)) & 1).astype(float)
        size = masks.sum(1).astype(int)
        wt = np.array([factorial(s) * factorial(M - s - 1) / factorial(M) if s < M else 0 for s in range(M + 1)])
        M_MASKS[M] = (idx, masks, size, wt)
    return M_MASKS[M]

def exact_shap(X, background, w, b, table):
    """X: (n, M) scaled rows. Returns (n, M) SHAP values for P(At Risk) and the base value."""
    X = np.asarray(X, float); B = np.asarray(background, float)
    n, M = X.shape
    idx, masks, size, wt = _masks(M)
    fgrid, pgrid = table[:, 0], table[:, 1]
    base_b = B @ w + b
    out = np.zeros((n, M))
    for i in range(n):
        D = (X[i] - B) * w
        F = base_b[None, :] + masks @ D.T
        v = np.interp(F, fgrid, pgrid).mean(axis=1)
        for j in range(M):
            s0 = idx[(idx >> j) & 1 == 0]
            out[i, j] = (wt[size[s0]] * (v[s0 | (1 << j)] - v[s0])).sum()
    base = np.interp(base_b, fgrid, pgrid).mean()
    return out, base
