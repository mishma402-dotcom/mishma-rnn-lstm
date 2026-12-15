# LinkedIn post (ready to use)

Attach one image: `results/figures/fig2_test_predictions.png` (the forecast
chart) or `docs/demo_screenshot.png` (the live demo). Replace the bracketed
placeholders before posting. Tag your instructor by typing their name and
selecting their profile.

---

I just shipped my Part A course project: a vanilla RNN and an LSTM written
completely from scratch in NumPy - no PyTorch, no TensorFlow - trained to
forecast the next day's mean temperature for Lahore.

What made it interesting:

- I collected the dataset myself: a script downloads 7 years of daily weather
  for Lahore (2,538 consecutive days) from the Meteostat archive, with a
  documented coverage rule and an honest decision to drop precipitation (49%
  missing values).
- Every gradient is hand-derived. The full backpropagation-through-time maths
  for both cells is written by hand and verified with numerical gradient
  checks (worst relative error: 1.2e-07). The check even caught a real bug
  before training.
- Both models trained on strictly identical chronological splits - 70/15/15
  with no shuffling, so the test set is purely the most recent year.

Results on the 352 held-out windows:

- LSTM: 1.33 deg C MAE (best)
- RNN: 1.35 deg C MAE
- Persistence baseline: 1.40 deg C

The story behind the average is the best part: in calm months the tiny
2,785-parameter RNN matches the LSTM within 0.03 deg C, but during the
May 2025 pre-monsoon heat anomaly the RNN fell to 2.15 deg C monthly MAE -
worse than just predicting "tomorrow = today" - while the LSTM's gated cell
state kept it at 1.85 deg C. Gated memory earns its keep exactly when the
weather stops cooperating.

Try the live demo (both forward passes re-implemented in JavaScript, runs in
your browser): [Vercel URL]
Full code, dataset, weights and report: [GitHub URL]
10-minute presentation: [YouTube URL]

Thanks to [Instructor Name] for the guidance throughout the course.

#DeepLearning #MachineLearning #RNN #LSTM #NumPy #TimeSeries #Python #StudentProject
