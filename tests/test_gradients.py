#!/usr/bin/env python3
"""
Numerical gradient check for the hand-written RNN and LSTM.

Analytic gradients from backward() are compared against central finite
differences of the actual loss (L = MSE). For float64 and h=1e-5 the two
must agree to a relative error < 1e-5 - anything larger means the BPTT
derivation is wrong.

Run from the repository root:  python tests/test_gradients.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "source"))
from models import LSTM, RNN, mse_loss_grad  # noqa: E402

RNG = np.random.default_rng(7)
B, T, D, H = 2, 5, 3, 4
H_PERTURB = 1e-5
REL_TOL = 1e-5


def numeric_grad(model, X, y, key, idx) -> float:
    """Central difference for one parameter element."""
    p = model.params[key]
    orig = p[idx]
    p[idx] = orig + H_PERTURB
    loss_plus, _ = mse_loss_grad(model.forward(X)[0], y)
    p[idx] = orig - H_PERTURB
    loss_minus, _ = mse_loss_grad(model.forward(X)[0], y)
    p[idx] = orig
    return (loss_plus - loss_minus) / (2.0 * H_PERTURB)


def check_model(name: str, model, X, y) -> float:
    pred, cache = model.forward(X)
    loss, dL_dy = mse_loss_grad(pred, y)
    grads = model.backward(cache, dL_dy)

    worst = 0.0
    for key, g in grads.items():
        g = np.asarray(g)
        flat = g.ravel()
        n_idx = min(15, flat.size)
        picks = RNG.choice(flat.size, size=n_idx, replace=False)
        for j in picks:
            idx = np.unravel_index(j, g.shape)
            a = float(g[idx])
            n = numeric_grad(model, X, y, key, idx)
            rel = abs(a - n) / max(abs(a), abs(n), 1e-8)
            if rel > worst:
                worst = rel
                worst_desc = f"{key}{idx}"
        print(f"  [{name}] {key:<4} checked {n_idx} elements")
    print(f"  [{name}] worst relative error: {worst:.3e} ({worst_desc})")
    assert worst < REL_TOL, (
        f"{name}: analytic and numeric gradients disagree ({worst:.3e}) - "
        f"the backward pass has a bug at {worst_desc}"
    )
    return worst


def main() -> int:
    rng = np.random.default_rng(42)
    X = rng.standard_normal((B, T, D))
    y = rng.standard_normal((B, 1))

    print(f"gradient check: B={B}, T={T}, D={D}, H={H}, "
          f"central difference h={H_PERTURB}, tolerance {REL_TOL:g}")
    e1 = check_model("RNN", RNN(D, H, seed=1), X.copy(), y.copy())
    e2 = check_model("LSTM", LSTM(D, H, seed=1), X.copy(), y.copy())
    print(f"PASS: analytic BPTT gradients match numerical gradients for both models")
    return 0


if __name__ == "__main__":
    sys.exit(main())
