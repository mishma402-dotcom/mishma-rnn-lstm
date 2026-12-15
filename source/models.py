#!/usr/bin/env python3
"""
Elvan RNN and LSTM implemented from scratch in pure NumPy.

No deep-learning framework is used anywhere in this project: every weight,
every activation and the full backpropagation-through-time (BPTT) maths are
hand-written. Gradients are validated numerically in tests/test_gradients.py.

Notation (batch-first)
----------------------
X  : (B, T, D) input sequences, B batch, T time steps, D input features
h  : (B, H) hidden state, c : (B, H) cell state (LSTM only)
y  : (B, 1) prediction, produced from the LAST hidden state h_T

Vanilla RNN cell
----------------
    h_t = tanh(x_t . Wxh + h_{t-1} . Whh + bh)          Wxh (D,H), Whh (H,H)
    y   = h_T . Why + by                                 Why (H,1)

LSTM cell (four gates computed jointly)
---------------------------------------
    z   = x_t . Wx  + h_{t-1} . Wh  + b                  Wx (D,4H), Wh (H,4H)
    i_t = sigmoid(z_i)   input gate
    f_t = sigmoid(z_f)   forget gate
    o_t = sigmoid(z_o)   output gate
    g_t = tanh(z_g)      candidate cell content
    c_t = f_t * c_{t-1} + i_t * g_t
    h_t = o_t * tanh(c_t)
    y   = h_T . Wy + by                                  Wy (H,1)

Backpropagation
---------------
The loss is MSE over the batch:  L = mean((y_hat - y)^2).
The caller passes dL/dy_hat and each backward() unrolls BPTT over the T
steps exactly as derived on paper (see the report, Section 3).
"""

from __future__ import annotations

import numpy as np

EPS = 1e-12


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _xavier(rng: np.random.Generator, fan_in: int, fan_out: int) -> np.ndarray:
    """Xavier/Glorot initialisation - keeps activation scales stable at t=0."""
    limit = np.sqrt(6.0 / (fan_in + fan_out))
    return rng.uniform(-limit, limit, size=(fan_in, fan_out))


def _orthogonal(rng: np.random.Generator, rows: int, cols: int) -> np.ndarray:
    """Orthogonal initialisation for recurrent weights (QR of a Gaussian)."""
    m = rng.standard_normal((rows, cols))
    q, _ = np.linalg.qr(m)
    return q[:, :cols]


class Adam:
    """Adam optimiser (Kingma & Ba, 2015) - hand-written, state kept per array."""

    def __init__(self, params: dict, lr: float = 1e-3,
                 beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        self.params = params
        self.lr, self.beta1, self.beta2, self.eps = lr, beta1, beta2, eps
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, grads: dict) -> None:
        self.t += 1
        b1t = 1.0 - self.beta1 ** self.t
        b2t = 1.0 - self.beta2 ** self.t
        for k, g in grads.items():
            p = self.params[k]
            self.m[k] = self.beta1 * self.m[k] + (1.0 - self.beta1) * g
            self.v[k] = self.beta2 * self.v[k] + (1.0 - self.beta2) * (g * g)
            m_hat = self.m[k] / b1t
            v_hat = self.v[k] / b2t
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def clip_grads_global(grads: dict, max_norm: float) -> float:
    """Global-norm gradient clipping across ALL parameter tensors."""
    total = 0.0
    for g in grads.values():
        total += float(np.sum(g * g))
    norm = float(np.sqrt(total))
    if norm > max_norm > 0:
        scale = max_norm / (norm + EPS)
        for k in grads:
            grads[k] = grads[k] * scale
    return norm


# ======================================================================
# Vanilla RNN
# ======================================================================
class RNN:
    """Single-layer tanh RNN with a linear read-out from the last hidden state."""

    def __init__(self, input_dim: int, hidden_dim: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        D, H = input_dim, hidden_dim
        self.params = {
            "Wxh": _xavier(rng, D, H).astype(np.float64),   # (D, H)
            "Whh": _orthogonal(rng, H, H).astype(np.float64),  # (H, H)
            "bh": np.zeros(H, dtype=np.float64),
            "Why": _xavier(rng, H, 1).astype(np.float64),   # (H, 1)
            "by": np.zeros(1, dtype=np.float64),
        }

    # ------------------------------------------------------------------
    def forward(self, X: np.ndarray):
        """X (B, T, D) -> returns prediction y (B, 1) and a cache for backward."""
        Wxh, Whh, bh = self.params["Wxh"], self.params["Whh"], self.params["bh"]
        B, T, _ = X.shape
        H = bh.shape[0]

        h_prev = np.zeros((B, H), dtype=np.float64)
        cache = []
        for t in range(T):
            x_t = X[:, t, :] @ Wxh + h_prev @ Whh + bh
            h_t = np.tanh(x_t)
            cache.append((X[:, t, :].copy(), h_prev.copy(), h_t))
            h_prev = h_t

        y = h_prev @ self.params["Why"] + self.params["by"]      # (B, 1)
        return y, cache

    # ------------------------------------------------------------------
    def backward(self, cache: list, dL_dy: np.ndarray) -> dict:
        """dL_dy (B, 1). Unrolls BPTT; returns gradients for every parameter."""
        Why = self.params["Why"]
        Whh = self.params["Whh"]
        B, T = dL_dy.shape[0], len(cache)

        grads = {k: np.zeros_like(v) for k, v in self.params.items()}
        grads["Why"] = cache[-1][2].T @ dL_dy                  # h_T.T @ dL/dy
        grads["by"] = dL_dy.sum(axis=0)

        dh = dL_dy @ Why.T                                     # (B, H)
        for t in range(T - 1, -1, -1):
            x_t, h_prev, h_t = cache[t]
            dpre = dh * (1.0 - h_t ** 2)                       # tanh'
            grads["Wxh"] += x_t.T @ dpre
            grads["Whh"] += h_prev.T @ dpre
            grads["bh"] += dpre.sum(axis=0)
            dh = dpre @ Whh.T                                  # flow to t-1
        return grads

    # ------------------------------------------------------------------
    def n_params(self) -> int:
        return int(sum(v.size for v in self.params.values()))


# ======================================================================
# LSTM
# ======================================================================
class LSTM:
    """Single-layer LSTM with a linear read-out from the last hidden state.

    The four gate pre-activations are computed as one (B, 4H) matrix product;
    blocks are ordered [input | forget | output | candidate].
    """

    def __init__(self, input_dim: int, hidden_dim: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        D, H = input_dim, hidden_dim
        # Xavier for input weights, orthogonal blocks for recurrent weights
        Wx = _xavier(rng, D, 4 * H)
        Wh = np.hstack([_orthogonal(rng, H, H) for _ in range(4)])
        b = np.zeros(4 * H, dtype=np.float64)
        b[H:2 * H] = 1.0          # forget-gate bias = 1  (standard trick:
        #                           remember longer by default early in training)
        self.params = {
            "Wx": Wx.astype(np.float64),
            "Wh": Wh.astype(np.float64),
            "b": b,
            "Wy": _xavier(rng, H, 1).astype(np.float64),
            "by": np.zeros(1, dtype=np.float64),
        }

    # ------------------------------------------------------------------
    def forward(self, X: np.ndarray):
        Wx, Wh, b = self.params["Wx"], self.params["Wh"], self.params["b"]
        B, T, _ = X.shape
        H = self.params["Wy"].shape[0]

        h_prev = np.zeros((B, H), dtype=np.float64)
        c_prev = np.zeros((B, H), dtype=np.float64)
        cache = []
        for t in range(T):
            z = X[:, t, :] @ Wx + h_prev @ Wh + b              # (B, 4H)
            i = sigmoid(z[:, 0 * H:1 * H])
            f = sigmoid(z[:, 1 * H:2 * H])
            o = sigmoid(z[:, 2 * H:3 * H])
            g = np.tanh(z[:, 3 * H:4 * H])
            c = f * c_prev + i * g
            tanh_c = np.tanh(c)
            h = o * tanh_c
            cache.append((X[:, t, :].copy(), h_prev.copy(), c_prev.copy(),
                          i, f, o, g, c, tanh_c, h))
            h_prev, c_prev = h, c

        y = h_prev @ self.params["Wy"] + self.params["by"]      # (B, 1)
        return y, cache

    # ------------------------------------------------------------------
    def backward(self, cache: list, dL_dy: np.ndarray) -> dict:
        """dL_dy (B, 1). Full BPTT for the LSTM cell, exactly as derived on paper."""
        Wh, Wy = self.params["Wh"], self.params["Wy"]
        B, T = dL_dy.shape[0], len(cache)
        H = Wy.shape[0]

        grads = {k: np.zeros_like(v) for k, v in self.params.items()}
        grads["Wy"] = cache[-1][9].T @ dL_dy                    # h_T.T @ dL/dy
        grads["by"] = dL_dy.sum(axis=0)

        dh = dL_dy @ Wy.T                                       # (B, H)
        dc_next = np.zeros((B, H), dtype=np.float64)
        for t in range(T - 1, -1, -1):
            x_t, h_prev, c_prev, i, f, o, g, c, tanh_c, h_t = cache[t]

            do = dh * tanh_c                                    # via h = o * tanh(c)
            dc = dc_next + dh * o * (1.0 - tanh_c ** 2)         # via tanh(c), + future c

            df = dc * c_prev                                    # via c = f*c_prev + i*g
            di = dc * g
            dg = dc * i

            dz = np.concatenate([
                di * i * (1.0 - i),          # sigmoid'
                df * f * (1.0 - f),          # sigmoid'
                do * o * (1.0 - o),          # sigmoid'
                dg * (1.0 - g ** 2),         # tanh'
            ], axis=1)                                        # (B, 4H)

            grads["Wx"] += x_t.T @ dz
            grads["Wh"] += h_prev.T @ dz
            grads["b"] += dz.sum(axis=0)

            dc_next = dc * f                                   # c_{t-1} via forget gate
            dh = dz @ Wh.T                                     # h_{t-1} via all 4 gates
        return grads

    # ------------------------------------------------------------------
    def n_params(self) -> int:
        return int(sum(v.size for v in self.params.values()))


# ======================================================================
# Loss + model persistence
# ======================================================================
def mse_loss_grad(pred: np.ndarray, target: np.ndarray):
    """MSE loss and its gradient w.r.t. the prediction, averaged over the batch."""
    diff = pred - target
    loss = float(np.mean(diff ** 2))
    dL_dy = (2.0 / diff.size) * diff                          # shape (B, 1)
    return loss, dL_dy


def save_model(model, path) -> None:
    np.savez(path, **model.params)


def load_model(arch: str, input_dim: int, hidden_dim: int, path, seed: int = 0):
    model = {"rnn": RNN, "lstm": LSTM}[arch](input_dim, hidden_dim, seed=seed)
    with np.load(path) as z:
        for k in model.params:
            model.params[k] = z[k].astype(np.float64)
    return model
