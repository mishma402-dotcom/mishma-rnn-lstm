#!/usr/bin/env python3
"""
Step 4 - Evaluate both models on the SAME held-out test set.

Loads the early-stopped weights of the RNN and the LSTM, predicts the
352 test windows and reports:
  * MAE / RMSE in degrees C vs the persistence baseline
    ("tomorrow = today's temperature" - the forecast to beat)
  * per-month MAE (where each model struggles)
  * example predictions table + publication-quality figures

Outputs:
    results/metrics.json
    results/test_predictions.csv          (all test windows)
    results/example_predictions.csv       (24 sampled rows, readable table)
    results/figures/fig1_training_curves.png
    results/figures/fig2_test_predictions.png
    results/figures/fig3_error_analysis.png
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import load_model  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
HIDDEN = 48

# chart palette (low-saturation, colourblind-friendly pair for the two models)
C_TEXT, C_ACTUAL, C_LSTM, C_RNN, C_PERS = "#243447", "#243447", "#4C6EF5", "#C6866A", "#94A3B8"


def style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.08, linewidth=0.8)
    ax.tick_params(colors=C_TEXT, labelsize=10)


def predict_in_chunks(model, X, chunk=512):
    outs = []
    for i in range(0, len(X), chunk):
        pred, _ = model.forward(X[i:i + chunk])
        outs.append(pred)
    return np.vstack(outs)


def load_windows(split):
    z = np.load(ROOT / "data" / "splits" / "windows.npz")
    return (z[f"X_{split}"].astype(np.float64),
            z[f"y_raw_{split}"], z[f"last_temp_raw_{split}"],
            z[f"dates_{split}"])


def main() -> int:
    (ROOT / "results" / "figures").mkdir(parents=True, exist_ok=True)
    meta = json.loads((ROOT / "data" / "splits" / "split_metadata.json").read_text())
    y_mu, y_sd = (meta["standardization"]["mean"]["temp"],
                  meta["standardization"]["std"]["temp"])

    X_test, y_raw, last_temp, dates = load_windows("test")
    y = y_raw.astype(np.float64)
    persistence = last_temp.astype(np.float64)

    rnn = load_model("rnn", X_test.shape[2], HIDDEN,
                     ROOT / "weights" / "rnn_weights.npz", seed=42)
    lstm = load_model("lstm", X_test.shape[2], HIDDEN,
                      ROOT / "weights" / "lstm_weights.npz", seed=42)
    pred_rnn = predict_in_chunks(rnn, X_test).ravel() * y_sd + y_mu
    pred_lstm = predict_in_chunks(lstm, X_test).ravel() * y_sd + y_mu

    def mae(a, b): return float(np.mean(np.abs(a - b)))
    def rmse(a, b): return float(np.sqrt(np.mean((a - b) ** 2)))

    results = {
        "n_test_windows": int(len(y)),
        "test_date_range": [str(dates[0]), str(dates[-1])],
        "metric_units": "degrees Celsius",
        "rnn": {"mae": round(mae(pred_rnn, y), 3), "rmse": round(rmse(pred_rnn, y), 3)},
        "lstm": {"mae": round(mae(pred_lstm, y), 3), "rmse": round(rmse(pred_lstm, y), 3)},
        "persistence": {"mae": round(mae(persistence, y), 3),
                        "rmse": round(rmse(persistence, y), 3)},
    }
    print(f"[eval] test windows: {len(y)}  ({dates[0]} .. {dates[-1]})")
    print(f"[eval] MAE  deg C  ->  RNN: {results['rnn']['mae']:.3f}  "
          f"LSTM: {results['lstm']['mae']:.3f}  persistence: {results['persistence']['mae']:.3f}")
    print(f"[eval] RMSE deg C  ->  RNN: {results['rnn']['rmse']:.3f}  "
          f"LSTM: {results['lstm']['rmse']:.3f}  persistence: {results['persistence']['rmse']:.3f}")

    # monthly MAE breakdown
    dts = pd.to_datetime(pd.Series(dates))
    month = dts.dt.strftime("%Y-%m")
    monthly = {}
    for m in sorted(month.unique()):
        sel = (month == m).to_numpy()
        monthly[m] = {
            "rnn": round(mae(pred_rnn[sel], y[sel]), 3),
            "lstm": round(mae(pred_lstm[sel], y[sel]), 3),
            "persistence": round(mae(persistence[sel], y[sel]), 3),
        }
    results["monthly_mae"] = monthly

    # ------------------------------------------------------------------
    # predictions tables
    # ------------------------------------------------------------------
    df_all = pd.DataFrame({
        "target_date": dates,
        "actual_temp_c": y.round(2),
        "persistence_c": persistence.round(2),
        "rnn_pred_c": pred_rnn.round(2),
        "lstm_pred_c": pred_lstm.round(2),
    })
    df_all["rnn_abs_err"] = (df_all.rnn_pred_c - df_all.actual_temp_c).abs().round(2)
    df_all["lstm_abs_err"] = (df_all.lstm_pred_c - df_all.actual_temp_c).abs().round(2)
    df_all.to_csv(ROOT / "results" / "test_predictions.csv", index=False)

    n_show = 24
    sel_idx = np.linspace(0, len(y) - 1, n_show).astype(int)
    df_all.iloc[sel_idx].to_csv(ROOT / "results" / "example_predictions.csv", index=False)

    (ROOT / "results" / "metrics.json").write_text(json.dumps(results, indent=2))
    print(f"[eval] wrote results/metrics.json, test_predictions.csv, "
          f"example_predictions.csv")

    # ------------------------------------------------------------------
    # Figure 1 - training curves (train loss + val MAE per epoch)
    # ------------------------------------------------------------------
    hist = {}
    for m in ("rnn", "lstm"):
        hist[m] = json.loads((ROOT / "results" / f"training_history_{m}.json").read_text())

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.3), constrained_layout=True)
    for ax, key, ylab, title in (
        (axes[0], "train_loss", "training MSE (standardised)",
         "Training loss falls smoothly for both models"),
        (axes[1], "val_mae_c", "validation MAE (deg C)",
         "Validation MAE: both models plateau together"),
    ):
        ax.plot([h["epoch"] for h in hist["rnn"]["history"]],
                [h[key] for h in hist["rnn"]["history"]], color=C_RNN, lw=2, label="RNN")
        ax.plot([h["epoch"] for h in hist["lstm"]["history"]],
                [h[key] for h in hist["lstm"]["history"]], color=C_LSTM, lw=2, label="LSTM")
        best_ep = hist["rnn"]["best_epoch"]
        ax.axvline(best_ep, color=C_RNN, lw=1, ls="--", alpha=0.5)
        ax.axvline(hist["lstm"]["best_epoch"], color=C_LSTM, lw=1, ls="--", alpha=0.5)
        ax.set_xlabel("epoch", color=C_TEXT)
        ax.set_ylabel(ylab, color=C_TEXT)
        ax.set_title(title, color=C_TEXT, fontsize=12, loc="left")
        style_ax(ax)
    axes[1].legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 1.02))
    fig.savefig(ROOT / "results" / "figures" / "fig1_training_curves.png", dpi=200)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2 - one-step-ahead predictions on a continuous test slice
    # ------------------------------------------------------------------
    slice_len = 90
    start = int(np.argmax(dts.dt.strftime("%Y-%m-%d").to_numpy() >= "2025-01-15"))
    sl = slice(start, start + slice_len)
    dd = dts.iloc[sl]
    fig, ax = plt.subplots(figsize=(11.4, 4.6), constrained_layout=True)
    ax.plot(dd, y[sl], color=C_ACTUAL, lw=2.0, label="actual")
    ax.plot(dd, persistence[sl], color=C_PERS, lw=1.2, ls="--", alpha=0.9,
            label=f"persistence (MAE {mae(persistence[sl], y[sl]):.2f})")
    ax.plot(dd, pred_rnn[sl], color=C_RNN, lw=1.6,
            label=f"RNN (MAE {mae(pred_rnn[sl], y[sl]):.2f})")
    ax.plot(dd, pred_lstm[sl], color=C_LSTM, lw=1.6,
            label=f"LSTM (MAE {mae(pred_lstm[sl], y[sl]):.2f})")
    ax.set_ylabel("daily mean temperature (deg C)", color=C_TEXT)
    ax.set_title("One-day-ahead forecasts, Lahore, 15 Jan - 15 Apr 2025 (test period)",
                 color=C_TEXT, fontsize=12, loc="left")
    ax.legend(frameon=False, ncol=2, loc="lower right")
    style_ax(ax)
    fig.savefig(ROOT / "results" / "figures" / "fig2_test_predictions.png", dpi=200)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 3 - actual vs predicted scatter, both models
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.6), sharex=True, sharey=True,
                             constrained_layout=True)
    lims = [y.min() - 2, y.max() + 2]
    for ax, pred, name, color in (
        (axes[0], pred_rnn, "RNN", C_RNN),
        (axes[1], pred_lstm, "LSTM", C_LSTM),
    ):
        ax.scatter(y, pred, s=14, alpha=0.45, color=color, edgecolors="none")
        ax.plot(lims, lims, color=C_TEXT, lw=1, ls="--", alpha=0.6)
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_title(f"{name}: MAE {mae(pred, y):.2f} deg C, "
                     f"RMSE {rmse(pred, y):.2f} deg C", color=C_TEXT,
                     fontsize=12, loc="left")
        ax.set_xlabel("actual temp (deg C)", color=C_TEXT)
        style_ax(ax)
    axes[0].set_ylabel("predicted temp (deg C)", color=C_TEXT)
    fig.savefig(ROOT / "results" / "figures" / "fig3_error_analysis.png", dpi=200)
    plt.close(fig)

    print("[eval] wrote 3 figures to results/figures/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
