# Publishing Guide - from ZIP to submission

Everything below takes about 30-40 minutes. Do the steps in order; each one
gives you a URL that slots into the next step.

## 0. Before you start

Open the project folder and use Find & Replace (any editor) to replace the
placeholders everywhere you want them personalised:

| Placeholder | Replace with |
|---|---|
| `[Your Name]` | your full name |
| `[Roll Number]` | your roll number |
| `[Course Name]` | course title and section |
| `[Instructor Name]` | instructor's full name (used for the LinkedIn tag) |
| `[GitHub URL]`, `[Vercel URL]`, `[YouTube URL]`, `[LinkedIn URL]` | the URLs you create in steps 1-4 |

Files containing placeholders: `README.md`, `docs/Part_A_Report.docx` (cover
page - edit in Word), `docs/linkedin_post.md`, and the link list on slide 9 of
`docs/presentation.pptx` (edit in PowerPoint).

## 1. Publish the GitHub repository (public)

1. Create a free account at github.com if you do not have one.
2. Click **New repository** -> name: `rnn-lstm-weather-forecast` -> set to
   **Public** -> do NOT initialise with a README -> Create.
3. From inside the project folder run:

```bash
git init
git add .
git commit -m "Part A project: from-scratch RNN vs LSTM on self-collected Lahore weather data"
git branch -M main
git remote add origin https://github.com/<your-username>/rnn-lstm-weather-forecast.git
git push -u origin main
```

4. Refresh the repo page - it must show the README, dataset, weights, source
   and docs. Copy the repo URL -> replace `[GitHub URL]` everywhere.

Checklist for the marker: source code (source/, tests/), dataset + dataset
link (data/, README "Dataset" section), both weight files (weights/), README
with reproduction instructions - all present.

## 2. Deploy the demo on Vercel

Option A (easiest, no CLI): go to vercel.com/new -> **drag and drop the
`demo/` folder** (it is a fully static site: index.html + app.js + JSON) ->
Deploy. Copy the `https://<project>.vercel.app` URL.

Option B (CLI): `npm i -g vercel`, then inside `demo/` run `vercel --prod`.

Sanity-check the deployed page: pick an example window, confirm the two
predictions render, and drag the what-if slider. Replace `[Vercel URL]`.

## 3. Record and upload the YouTube presentation

1. Open `docs/presentation.pptx` and read `docs/narration_script.md` - it is a
   word-for-word script (~9.5 minutes) with one block per slide; the same text
   is recorded as per-slide WAV audio in `docs/narration_audio/` and combined
   into `docs/narration_audio.mp3`.
2. Record one of two ways:
   - PowerPoint: Slide Show -> **Record Slide Show** -> speak each block -> export as MP4.
   - OBS Studio / Zoom screen-share: show the slides full-screen and read the
     script (or play `narration_audio.mp3` while advancing slides).
3. Upload to YouTube: title `From-Scratch RNN vs LSTM: Next-Day Temperature
   Forecasting (NumPy, no framework)`; visibility **Public** (or **Unlisted**
   if the course prefers it - both satisfy the brief). Suggested description
   first line: "Course project for [Course Name] - a vanilla RNN and an LSTM
   implemented from scratch in NumPy, trained on a self-collected Lahore
   weather dataset. Code: [GitHub URL] | Live demo: [Vercel URL]".
4. Replace `[YouTube URL]` everywhere.

## 4. Post on LinkedIn

1. Create the post using the ready text in `docs/linkedin_post.md`.
2. Attach one project image - `results/figures/fig2_test_predictions.png`
   (forecast chart) or `docs/demo_screenshot.png` (the deployed demo) both work.
3. Include the GitHub link and demo link in the post body, and **tag your
   instructor** by typing their name and selecting them (replace
   `[Instructor Name]` first).
4. After posting, copy the post URL -> replace `[LinkedIn URL]`.

## 5. Final submission checklist

- [ ] Repository is **public** and shows README + dataset + weights + code
- [ ] Vercel demo loads and predicts
- [ ] YouTube video is Public/Unlisted with the links in the description
- [ ] LinkedIn post is live with image, links and instructor tag
- [ ] Report placeholders ([Your Name], etc.) replaced in the DOCX
- [ ] Slide 9 links updated in the PPTX
- [ ] README links updated and pushed (`git add README.md && git commit -m "add links" && git push`)
