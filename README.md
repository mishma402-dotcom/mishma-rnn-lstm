# From-Scratch RNN vs LSTM: Next-Day Temperature Forecasting for Lahore

A vanilla RNN and an LSTM implemented **entirely from scratch in NumPy** (hand-written forward passes and full backpropagation-through-time, no deep-learning framework), trained on a **self-collected dataset** of daily weather for Lahore, Pakistan, and compared on the **same chronological test split**.

| System | Test MAE (deg C) | Test RMSE (deg C) | Params |
|---|---|---|---|
| Vanilla RNN | **1.346** | 1.796 | 2,785 |
| LSTM | **1.333** | 1.766 | 10,993 |
| Persistence (tomorrow = today) | 1.396 | 1.874 | 0 |

Both models beat the baseline; the LSTM is clearly more robust during the May 2025 heat anomaly (monthly MAE 1.85 vs 2.15 deg C). Full analysis in [`docs/Part_A_Report.docx`](docs/Part_A_Report.docx).

## Links

- **Live demo (Vercel):** [add URL after deploying - see docs/PUBLISHING_GUIDE.md]
- **GitHub repository:** [add URL after publishing]
- **YouTube presentation:** [add URL after uploading]
- **LinkedIn post:** [add URL after posting]

## Dataset (self-collected)

- **Source:** Meteostat open archive, queried programmatically by `source/collect_data.py` (no prepared download).
- **Station:** 41640 - Lahore City, Punjab, Pakistan.
- **Window:** 1 January 2019 - 12 December 2025, 2,538 consecutive days, **zero missing values** in retained features.
- **Features (per day):** mean/min/max temperature, relative humidity, wind speed, sea-level pressure + seasonal sin/cos encoding of day-of-year (8 inputs). Precipitation is excluded (49% missing - see report Section 2.1).
- **Task:** sliding window of 30 days -> next-day mean temperature.
- **Splits:** chronological 70/15/15 (train 1,746 / val 350 / test 352 windows), built **inside contiguous chunks** so no window ever sees the future. Both models load the identical `data/splits/windows.npz`.
- **Licence:** Meteostat data is CC BY-NC-SA 4.0; attribution in `data/raw/collection_metadata.json`.

## Repository structure

```
rnn-lstm-weather-forecast/
├── README.md                        <- you are here
├── requirements.txt
├── data/
│   ├── raw/                         raw CSV (as fetched) + provenance metadata
│   ├── processed/                   cleaned daily table
│   └── splits/                      windows.npz + split_metadata.json (identical for both models)
├── source/
│   ├── collect_data.py              step 1 - programmatic dataset collection
│   ├── prepare_data.py              step 2 - cleaning, features, chronological splits
│   ├── models.py                    step 3 - RNN + LSTM cells, hand-written BPTT, Adam
│   ├── train.py                     step 4 - training (per model)
│   ├── evaluate.py                  step 5 - test metrics, tables, figures
│   └── export_weights.py            step 6 - weights -> JSON for the browser demo
├── tests/
│   └── test_gradients.py            numerical gradient check (both cells must pass)
├── weights/
│   ├── rnn_weights.npz              best-validation RNN weights
│   └── lstm_weights.npz             best-validation LSTM weights
├── results/
│   ├── metrics.json                 test MAE/RMSE + monthly breakdown
│   ├── training_history_*.json      per-epoch curves
│   ├── test_predictions.csv         all 352 test predictions
│   └── figures/                     Figures 1-3 (curves, forecasts, scatter)
├── demo/                            static Vercel demo (JS inference, no build step)
└── docs/
    ├── Part_A_Report.docx           project report
    ├── presentation.pptx            slide deck
    ├── narration_script.md          word-for-word narration (~9.5 min)
    ├── narration_audio.mp3          combined narration track (+ per-slide WAVs)
    ├── PUBLISHING_GUIDE.md          how to publish GitHub/Vercel/YouTube/LinkedIn
    └── linkedin_post.md             ready-to-post text
```

## Reproduce (about 10 minutes, no GPU)

```bash
pip install -r requirements.txt
python source/collect_data.py        # collects the raw dataset from Meteostat
python source/prepare_data.py        # cleaning, features, chronological windows
python tests/test_gradients.py       # analytic BPTT vs numerical gradients (must pass)
python source/train.py --model rnn   # trains RNN, saves weights/rnn_weights.npz
python source/train.py --model lstm  # trains LSTM, saves weights/lstm_weights.npz
python source/evaluate.py            # metrics + figures on the shared test set
python source/export_weights.py      # refreshes demo/model_weights.json + examples
cd demo && python -m http.server 8000   # open http://localhost:8000
```

Training configs (identical except tuned learning rate): hidden 48, Adam, batch 64, grad-clip 5.0, early stopping patience 12, seed 42; learning-rate sweep `{5e-4, 1e-3, 2e-3}` selected on validation only (see `results/hp_search.json`).

## Implementation notes

- Every gradient is hand-derived: the LSTM backward pass propagates `dc` through the forget gate and `dh` through all four gates, exactly as written on paper. The numerical gradient check caught one real bug during development (output-projection gradient using `tanh(c)` instead of `o*tanh(c)`); after the fix the worst relative error is 5.6e-09 (RNN) and 1.2e-07 (LSTM).
- The demo re-implements both forward passes in plain JavaScript (`demo/app.js`), loads `demo/model_weights.json`, and matches the NumPy predictions to within 0.005 deg C on all 40 example windows.

## Licence and attribution

- Code: MIT (see `LICENSE`).
- Weather data: Meteostat, CC BY-NC-SA 4.0 - https://meteostat.net (derived from NOAA/GHCN and METAR sources).
# mishma-rnn-lstm
