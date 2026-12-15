# Narration Script - From-Scratch RNN vs LSTM

Word-for-word narration for the recorded presentation. One block per slide;
the same text is provided as per-slide MP3 audio in `narration_audio/` and as
a single combined track `narration_audio.mp3`. Total: ~1,244 words (~9.5 min
at a relaxed pace). Record your screen with these slides while reading, or
use the audio tracks directly.

## Slide 1 - Cover - From-Scratch RNN vs LSTM

**[audio: narration_audio/slide_01.wav]**

Good morning, everyone. My name is [Your Name], roll number [Roll Number], and this is my project for [Course Name]. In one sentence: I built a vanilla recurrent neural network and an LSTM completely from scratch in pure NumPy — no PyTorch, no TensorFlow — and trained them to forecast Lahore's daily mean temperature one day ahead, using a weather dataset I collected myself: 2,538 consecutive days of observations, evaluated on 352 held-out test windows. Here is the roadmap for the next few minutes. First, the forecasting task and the self-collected dataset. Second, the chronological splits and the two hand-written architectures, including backpropagation through time. Third, training and test results, including where each model struggles. And finally, a live demo you can try in your own browser. Let's start with the task itself.

## Slide 2 - The Task - One-Day-Ahead Forecasting

**[audio: narration_audio/slide_02.wav]**

Let me frame the problem in plain words. Every morning, the model looks back at a window of thirty consecutive days of weather — mean, minimum and maximum temperature, humidity, wind, pressure, plus the seasonal position encoded as sine and cosine — and from that single window it must output exactly one number: the mean temperature of day thirty-one, which is tomorrow. So a thirty-by-eight matrix goes in, one scalar comes out. We score it with mean absolute error in degrees Celsius, because that unit is directly readable — "we were off by one point three degrees" — and RMSE is reported only as a secondary metric. Crucially, there is an honest baseline to beat: persistence, which simply predicts that tomorrow equals today. Persistence scores 1.40 degrees Celsius test MAE. Any architecture that cannot beat that number is not really using its thirty-step memory.

## Slide 3 - Self-Collected Dataset

**[audio: narration_audio/slide_03.wav]**

A quick word on what "self-collected" means here: this is not a prepared download. I wrote a script, collect_data.py, that queries the Meteostat archive for daily observations over Lahore. I compared two stations — 41640 Lahore City and 41641 Airport — and selected the City station purely on its missing-data profile, saving the raw CSV together with a provenance JSON file. Then came the coverage rule: the pre-2019 years are sparse, with only three to five percent daily coverage, so I kept the longest suffix of years with at least ninety percent coverage. That yields 1 January 2019 through 12 December 2025 — 2,538 consecutive days with zero missing values in the retained features. And one honest exclusion: precipitation is dropped, because forty-nine percent of its rows are missing, and imputing it would fabricate half the signal. Finally, standardisation uses train-chunk statistics only.

## Slide 4 - Chronological Splits

**[audio: narration_audio/slide_04.wav]**

Why chronological splits instead of a random shuffle? Because this is a time series: if rows from the future leaked into training, the model would effectively be graded on answers it has already seen. Time flows left to right here — seventy percent for training, then fifteen percent validation, then fifteen percent test, ending at the most recent year of data. Windowing is done chunk-first: the daily table is cut into three contiguous chunks, and all thirty-day windows are built strictly inside each chunk, so no window ever crosses a split boundary and leakage is impossible by construction. There is no shuffling anywhere in the pipeline. And for a fair head-to-head comparison, both the RNN and the LSTM load the identical windows.npz file — same windows, same standardisation, same order — so any difference in results is purely architectural.

## Slide 5 - Architectures From Scratch

**[audio: narration_audio/slide_05.wav]**

Both networks are written by hand: plain NumPy forward passes, and full backpropagation through time derived and implemented manually — no framework, no autograd anywhere. The vanilla RNN, with 2,785 parameters, keeps one hidden state that is overwritten at every step — thirty overwrites between day one and the prediction — and that repeated squashing makes gradients fragile. The LSTM adds a cell state that accumulates information through learned gates, and because the cell state updates additively, it acts as a gradient highway the RNN simply lacks; the forget bias is initialised to 1.0 so the cell remembers by default. Every gradient was verified numerically — analytic BPTT against central differences with a tolerance of 1e-05 — and that process earned its keep: it caught a subtle bug where I had applied tanh to the cell state, which blocked the highway until the gradient check flagged it.

## Slide 6 - Training Curves

**[audio: narration_audio/slide_06.wav]**

Both networks were trained with exactly the same recipe, so the head-to-head stays fair: Adam as the optimiser, batch size 64, gradients clipped at 5.0, and early stopping with a patience of 12 epochs. The only hyper-parameter we tuned was the learning rate. We swept 5e-4, 1e-3 and 2e-3, judged each run on the validation chunk, and both models picked 2e-3. Early stopping matters here: validation MAE bottoms out fast and then plateaus, so we keep the best epoch rather than the last one. On validation the vanilla RNN actually looks slightly better — 1.195 degrees at epoch 21 versus 1.215 for the LSTM at epoch 11. Hold that thought, because the held-out test set tells a different story.

## Slide 7 - Test Results

**[audio: narration_audio/slide_07.wav]**

This is the moment of truth: the 352 test windows covering 26 December 2024 to 12 December 2025 — the most recent year of our dataset, and neither model ever saw those days during training. Both models beat the persistence baseline of 1.40 degrees. The RNN lands at 1.35 MAE with 1.80 RMSE; the LSTM edges ahead at 1.33 MAE with 1.77 RMSE. Notice the ranking flipped since validation — exactly why we keep an untouched final test set. Let me read one row aloud: on 11 April 2025 the actual mean temperature was 25.5 degrees; the RNN predicted 31.06 and the LSTM 30.73. Both overshoot that spring jump, but the LSTM overshoots less, and that pattern is what separates them across the full test year.

## Slide 8 - Where Each Model Struggles

**[audio: narration_audio/slide_08.wav]**

So where does the gap actually come from? Look at May 2025, the pre-monsoon heat. Monthly MAE: the RNN is 2.15 degrees — worse than persistence at 2.12 — while the LSTM holds 1.85. The cell state keeps tracking the seasonal climb even when a heat anomaly breaks the recent pattern. To be fair to the RNN, it is the cheaper machine: 2,785 parameters, fast to train, and in calm months it sits within 0.03 degrees of the LSTM — in December 2024 it scored 1.07 against 1.10. Its failure is memory: it over-trusts the last few days, so the abrupt cold snaps in mid-February 2025 produce large misses. The LSTM pays with capacity: four times the parameters on only 1,746 training windows, so its advantage is thin in easy months. And both share one honest weakness: they under-predict sharp reversals — a fixed 30-day window cannot see a reversal coming.

## Slide 9 - Demo, Links and Close

**[audio: narration_audio/slide_09.wav]**

Everything you have seen today is live. On the Vercel demo, both forward passes — the hand-written RNN and the hand-written LSTM — are re-implemented in JavaScript, so your browser runs the same maths as our NumPy training code. You can choose from 40 example windows of real Lahore weather and drag the live what-if slider to perturb an input day, watching both predictions respond instantly. Everything is public: the GitHub repository has the code, the self-collected dataset and the trained weights, and the links on screen take you to the demo, the YouTube presentation and the LinkedIn post. If you want to reproduce the whole pipeline yourself, it is about ten minutes and six commands — no GPU needed, pure NumPy. That is everything from my side. Thank you very much for listening — I am happy to take your questions.
