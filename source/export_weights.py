#!/usr/bin/env python3
"""
Step 5 - Export the trained weights for the browser demo.

The Vercel demo is a fully static page: the RNN and LSTM weights are written
to JSON and the forward passes are re-implemented in plain JavaScript
(demo/app.js mirrors source/models.py exactly).

Outputs:
    demo/model_weights.json   both models + scaler parameters
    demo/examples.json        sample test windows (scaled input + raw temps
                              for the chart + reference predictions)
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
HIDDEN = 48


def arr(a, nd=6):
    return np.round(np.asarray(a, dtype=np.float64), nd).tolist()


def export_model(arch: str) -> dict:
    with np.load(ROOT / "weights" / f"{arch}_weights.npz") as z:
        return {k: arr(v) for k, v in z.items()}


def main() -> int:
    (ROOT / "demo").mkdir(exist_ok=True)
    meta = json.loads((ROOT / "data" / "splits" / "split_metadata.json").read_text())
    mu_t = meta["standardization"]["mean"]["temp"]
    sd_t = meta["standardization"]["std"]["temp"]

    weights = {
        "architectures": {"rnn": "tanh RNN, linear read-out from h_T",
                          "lstm": "LSTM with input/forget/output gates + linear read-out"},
        "input_dim": int(meta["features"].__len__()),
        "seq_len": int(meta["seq_len"]),
        "hidden": HIDDEN,
        "feature_order": meta["features"],
        "target_index_in_features": meta["features"].index("temp"),
        "scaler": {"mean": meta["standardization"]["mean"],
                   "std": meta["standardization"]["std"]},
        "rnn": export_model("rnn"),
        "lstm": export_model("lstm"),
    }
    wpath = ROOT / "demo" / "model_weights.json"
    wpath.write_text(json.dumps(weights))
    print(f"[export] wrote {wpath.relative_to(ROOT)} "
          f"({wpath.stat().st_size/1024:.0f} KB)")

    # ------------------------------------------------------------------
    # example windows for the demo
    # ------------------------------------------------------------------
    z = np.load(ROOT / "data" / "splits" / "windows.npz")
    X = z["X_test"]                        # (N, 30, 8) standardised
    dates = z["dates_test"]
    preds = pd.read_csv(ROOT / "results" / "test_predictions.csv")

    n = len(X)
    sel = np.linspace(0, n - 1, 40).astype(int)
    examples = []
    for i in sel:
        row = preds.iloc[i]
        examples.append({
            "target_date": str(dates[i]),
            "input_temps_raw": arr(X[i, :, 0] * sd_t + mu_t, 2),   # for the chart
            "X_scaled": arr(X[i], 6),                              # for JS inference
            "actual": float(row["actual_temp_c"]),
            "persistence": float(row["persistence_c"]),
            "rnn_pred": float(row["rnn_pred_c"]),
            "lstm_pred": float(row["lstm_pred_c"]),
        })
    epath = ROOT / "demo" / "examples.json"
    epath.write_text(json.dumps({"examples": examples}))
    print(f"[export] wrote {epath.relative_to(ROOT)} ({len(examples)} windows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
