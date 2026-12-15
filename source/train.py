#!/usr/bin/env python3
"""
Step 3 - Train the RNN and the LSTM on the IDENTICAL chronological splits.

Both models see exactly the same windows (data/splits/windows.npz produced by
prepare_data.py), the same loss (MSE on the standardised target) and the same
optimiser (Adam). Training is deterministic: fixed seeds for init, shuffling.

Outputs (per model):
    weights/<model>_weights.npz                    best (early-stopped) weights
    results/training_history_<model>.json          per-epoch curves + config

Run from the repository root:
    python source/train.py --model rnn
    python source/train.py --model lstm
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import LSTM, RNN, Adam, clip_grads_global, load_model, mse_loss_grad, save_model  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def load_windows(split: str):
    z = np.load(ROOT / "data" / "splits" / "windows.npz")
    X = z[f"X_{split}"].astype(np.float64)
    y = z[f"y_scaled_{split}"].astype(np.float64).reshape(-1, 1)
    y_raw = z[f"y_raw_{split}"]
    dates = z[f"dates_{split}"]
    return X, y, y_raw, dates


def scaler_for_target() -> tuple[float, float]:
    meta = json.loads((ROOT / "data" / "splits" / "split_metadata.json").read_text())
    return (meta["standardization"]["mean"]["temp"],
            meta["standardization"]["std"]["temp"])


def predict_in_chunks(model, X, chunk=512) -> np.ndarray:
    outs = []
    for i in range(0, len(X), chunk):
        pred, _ = model.forward(X[i:i + chunk])
        outs.append(pred)
    return np.vstack(outs)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["rnn", "lstm"], required=True)
    ap.add_argument("--hidden", type=int, default=48)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--clip", type=float, default=5.0)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    (ROOT / "weights").mkdir(exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)

    X_train, y_train, y_train_raw, _ = load_windows("train")
    X_val, y_val, y_val_raw, _ = load_windows("val")
    y_mu, y_sd = scaler_for_target()

    in_dim = X_train.shape[2]
    model = {"rnn": RNN, "lstm": LSTM}[args.model](in_dim, args.hidden, seed=args.seed)
    opt = Adam(model.params, lr=args.lr)
    rng = np.random.default_rng(args.seed)

    print(f"[train] model={args.model}  params={model.n_params():,}  "
          f"hidden={args.hidden}  lr={args.lr}  batch={args.batch}  "
          f"train={len(X_train)}  val={len(X_val)}")

    best_val = np.inf
    best_state = None
    best_epoch = -1
    history = []
    started = time.time()

    for epoch in range(1, args.epochs + 1):
        order = rng.permutation(len(X_train))
        ep_loss = 0.0
        for i in range(0, len(order), args.batch):
            idx = order[i:i + args.batch]
            Xb, yb = X_train[idx], y_train[idx]
            pred, cache = model.forward(Xb)
            loss, dL_dy = mse_loss_grad(pred, yb)
            grads = model.backward(cache, dL_dy)
            clip_grads_global(grads, args.clip)
            opt.step(grads)
            ep_loss += loss * len(idx)
        train_loss = ep_loss / len(X_train)

        val_pred = predict_in_chunks(model, X_val)
        val_loss = float(np.mean((val_pred - y_val) ** 2))
        val_mae = float(np.mean(np.abs(
            (val_pred.ravel() - y_val.ravel()) * y_sd)))      # back to deg C

        history.append({"epoch": epoch, "train_loss": round(train_loss, 6),
                        "val_loss": round(val_loss, 6),
                        "val_mae_c": round(val_mae, 4),
                        "grad_clip": args.clip, "lr": args.lr})

        if val_loss < best_val - 1e-6:
            best_val, best_epoch = val_loss, epoch
            best_state = {k: v.copy() for k, v in model.params.items()}
            patience_left = args.patience
            star = "  *"
        else:
            patience_left -= 1
            star = ""
        print(f"[train] epoch {epoch:3d}  train_mse={train_loss:.4f}  "
              f"val_mse={val_loss:.4f}  val_mae={val_mae:.3f} C{star}")

        if patience_left <= 0:
            print(f"[train] early stopping (no val improvement for "
                  f"{args.patience} epochs)")
            break

    # restore best weights and persist
    if best_state is not None:
        model.params = best_state
    save_model(model, ROOT / "weights" / f"{args.model}_weights.npz")

    hist = {
        "model": args.model,
        "config": {"input_dim": int(in_dim), "hidden": args.hidden,
                   "seq_len": int(X_train.shape[1]), "epochs": args.epochs,
                   "batch": args.batch, "lr": args.lr,
                   "grad_clip": args.clip, "patience": args.patience,
                   "seed": args.seed, "optimizer": "adam",
                   "loss": "mse_on_standardized_target"},
        "n_params": model.n_params(),
        "best_epoch": int(best_epoch),
        "best_val_mse": round(float(best_val), 6),
        "best_val_mae_c": round(float(np.mean(np.abs(
            (predict_in_chunks(model, X_val).ravel() - y_val.ravel()) * y_sd))), 4),
        "wall_seconds": round(time.time() - started, 1),
        "history": history,
    }
    hist_path = ROOT / "results" / f"training_history_{args.model}.json"
    hist_path.write_text(json.dumps(hist, indent=2))
    print(f"[train] saved weights/{args.model}_weights.npz and "
          f"results/training_history_{args.model}.json "
          f"(best epoch {best_epoch}, best val MAE {hist['best_val_mae_c']:.3f} C)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
