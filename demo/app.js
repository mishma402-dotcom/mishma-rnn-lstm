/* Live browser inference for the from-scratch RNN and LSTM.
 * Mirrors source/models.py exactly (same gate order, same read-out).
 * Weights: model_weights.json (exported from the NumPy training run). */

const sigmoid = x => 1 / (1 + Math.exp(-x));

/* ---------- forward passes (batch of 1: X is [T][D]) ---------- */
function rnnForward(W, X) {
  const H = W.bh.length, T = X.length;
  let h = new Float64Array(H);
  const Wxh = W.Wxh, Whh = W.Whh, bh = W.bh;
  for (let t = 0; t < T; t++) {
    const nh = new Float64Array(H);
    for (let j = 0; j < H; j++) {
      let s = bh[j];
      for (let d = 0; d < X[t].length; d++) s += X[t][d] * Wxh[d][j];
      for (let k = 0; k < H; k++) s += h[k] * Whh[k][j];
      nh[j] = Math.tanh(s);
    }
    h = nh;
  }
  let y = W.by[0];
  for (let k = 0; k < H; k++) y += h[k] * W.Why[k][0];
  return y;
}

function lstmForward(W, X) {
  const H = W.Wy.length, T = X.length;
  let h = new Float64Array(H), c = new Float64Array(H);
  const Wx = W.Wx, Wh = W.Wh, b = W.b;
  for (let t = 0; t < T; t++) {
    const nh = new Float64Array(H), nc = new Float64Array(H);
    for (let j = 0; j < H; j++) {
      let z = b[j];                       // input gate
      for (let d = 0; d < X[t].length; d++) z += X[t][d] * Wx[d][j];
      for (let k = 0; k < H; k++) z += h[k] * Wh[k][j];
      const i = sigmoid(z);
      let zf = b[H + j];                  // forget gate
      for (let d = 0; d < X[t].length; d++) zf += X[t][d] * Wx[d][H + j];
      for (let k = 0; k < H; k++) zf += h[k] * Wh[k][H + j];
      const f = sigmoid(zf);
      let zo = b[2 * H + j];              // output gate
      for (let d = 0; d < X[t].length; d++) zo += X[t][d] * Wx[d][2 * H + j];
      for (let k = 0; k < H; k++) zo += h[k] * Wh[k][2 * H + j];
      const o = sigmoid(zo);
      let zg = b[3 * H + j];              // candidate
      for (let d = 0; d < X[t].length; d++) zg += X[t][d] * Wx[d][3 * H + j];
      for (let k = 0; k < H; k++) zg += h[k] * Wh[k][3 * H + j];
      const g = Math.tanh(zg);
      nc[j] = f * c[j] + i * g;
      nh[j] = o * Math.tanh(nc[j]);
    }
    h = nh; c = nc;
  }
  let y = W.by[0];
  for (let k = 0; k < H; k++) y += h[k] * W.Wy[k][0];
  return y;
}

/* unstandardise the scaled prediction -> degrees C */
const toC = (y, W) => y * W.scaler.std.temp + W.scaler.mean.temp;

/* ---------- chart ---------- */
function svgChart(temps, targetDate) {
  const w = 460, hgt = 170, pad = 26;
  const min = Math.min(...temps) - 1.5, max = Math.max(...temps) + 1.5;
  const px = i => pad + (i / (temps.length - 1)) * (w - 2 * pad);
  const py = v => hgt - pad - ((v - min) / (max - min)) * (hgt - 2 * pad);
  const pts = temps.map((v, i) => `${px(i).toFixed(1)},${py(v).toFixed(1)}`).join(" ");
  const ticks = [];
  for (const [i, label] of [[0, "day 1"], [14, "day 15"], [29, "day 30"]]) {
    ticks.push(`<text x="${px(i)}" y="${hgt - 6}" font-size="10" fill="#64748B" text-anchor="${i === 0 ? "start" : i === 29 ? "end" : "middle"}">${label}</text>`);
  }
  return `<svg viewBox="0 0 ${w} ${hgt}" width="100%" height="auto">
    <polyline points="${pts}" fill="none" stroke="#243447" stroke-width="2"/>
    <circle cx="${px(29)}" cy="${py(temps[29])}" r="4.5" fill="#4C6EF5"/>
    <text x="${px(29) - 8}" y="${py(temps[29]) - 10}" font-size="11" fill="#4C6EF5" text-anchor="end" font-weight="700">${temps[29].toFixed(1)}°C</text>
    ${ticks.join("")}
  </svg>`;
}

/* ---------- UI ---------- */
let W = null, EXAMPLES = null, idx = 0;

function errBar(err, maxRef) {
  const pct = Math.min(100, (err / maxRef) * 100);
  return `<div class="errbar"><span style="width:${pct.toFixed(0)}%"></span></div>`;
}

function predict(example, delta) {
  const X = example.X_scaled.map(r => r.slice());
  const ti = W.target_index_in_features;
  X[29][ti] = (example.input_temps_raw[29] + delta - W.scaler.mean.temp) / W.scaler.std.temp;
  return {
    rnn: toC(rnnForward(W.rnn, X), W),
    lstm: toC(lstmForward(W.lstm, X), W),
  };
}

function render() {
  const e = EXAMPLES[idx];
  const delta = parseFloat(document.getElementById("whatif").value);
  document.getElementById("delta").textContent = delta.toFixed(1) + " °C";
  document.getElementById("chart").innerHTML = svgChart(e.input_temps_raw, e.target_date);
  document.getElementById("winhint").innerHTML =
    `Window ends <b>${e.input_temps_raw[29].toFixed(1)} °C</b> — predicting the daily mean for <b>${e.target_date}</b>.`;
  document.getElementById("actual").textContent = e.actual.toFixed(1) + " °C";

  const p = predict(e, delta);
  const rows = [
    { name: "Persistence", color: "#94A3B8", pred: e.persistence, ref: e.persistence },
    { name: "RNN (live JS)", color: "#C6866A", pred: p.rnn, ref: e.rnn_pred },
    { name: "LSTM (live JS)", color: "#4C6EF5", pred: p.lstm, ref: e.lstm_pred },
  ];
  const maxErr = 3;
  const best = Math.min(...rows.map(r => Math.abs(r.pred - e.actual)));
  document.getElementById("rows").innerHTML = rows.map(r => {
    const err = Math.abs(r.pred - e.actual);
    const win = Math.abs(err - best) < 1e-9 ? '<span class="chip win">closest</span>' : "";
    return `<tr>
      <td>${r.name}${win}</td>
      <td class="num" style="color:${r.color}">${r.pred.toFixed(2)} °C</td>
      <td class="num">${err.toFixed(2)}</td>
      <td>${errBar(err, maxErr)}</td>
    </tr>`;
  }).join("");
}

async function init() {
  [W, EXAMPLES] = await Promise.all([
    fetch("model_weights.json").then(r => r.json()),
    fetch("examples.json").then(r => r.json()),
  ]);
  EXAMPLES = EXAMPLES.examples;
  const sel = document.getElementById("sel");
  sel.innerHTML = EXAMPLES.map((e, i) =>
    `<option value="${i}">${e.target_date}  (input ends ${e.input_temps_raw[29].toFixed(1)} °C)</option>`).join("");
  sel.onchange = () => { idx = +sel.value; render(); };
  document.getElementById("prev").onclick = () => { idx = (idx - 1 + EXAMPLES.length) % EXAMPLES.length; sel.value = idx; render(); };
  document.getElementById("next").onclick = () => { idx = (idx + 1) % EXAMPLES.length; sel.value = idx; render(); };
  document.getElementById("whatif").oninput = render;
  render();
}

init();
