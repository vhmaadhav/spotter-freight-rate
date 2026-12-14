// Build slides/spotter_freight_slides.pptx from docs/data.json.
// Run: cd slides && npm install && node build_slides.js
const path = require("path");
const fs = require("fs");
const pptxgen = require("pptxgenjs");

const ROOT = path.resolve(__dirname, "..");
const D = JSON.parse(fs.readFileSync(path.join(ROOT, "docs/data.json"), "utf8"));

const THEME = {
  name: "Spotter Freight",
  headFontFace: "Calibri",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1D2B30", lt1: "FFFFFF", dk2: "064A56", lt2: "EEF5F6",
    accent1: "064A56", accent2: "2A8C99", accent3: "E4572E", accent4: "F2A541",
    accent5: "3E7CB1", accent6: "5B6B70", hlink: "2A8C99", folHlink: "5B6B70",
  },
};
const HEX = { teal: "064A56", teal2: "2A8C99", mint: "8FC9C9", coral: "E4572E", amber: "F2A541", blue: "3E7CB1", slate: "5B6B70", text: "1D2B30", grid: "E3EAEC", tint: "EEF5F6", white: "FFFFFF" };

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 in
pres.author = "Maadhav";
pres.title = "Predicting truckload spot rates";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

// ---------------------------------------------------------------- layouts
pres.defineSlideMaster({
  title: "DARK",
  background: { color: HEX.teal },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.0, w: 11.7, h: 1.4, fontSize: 46, bold: true, color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.5, w: 11.7, h: 0.8, fontSize: 20, color: "CFE5E8", align: "left", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: HEX.white },
  margin: [0.5, 0.6, 0.6, 0.6],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.4, w: 12.1, h: 0.75, fontSize: 32, bold: true, color: C.text2, valign: "top", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.6, y: 1.15, w: 12.1, h: 0.45, fontSize: 16, color: C.accent6, valign: "top", align: "left", margin: 0 }, text: "" } },
    { text: { text: "Freight rate prediction · Spotter AI MLE assessment", options: { x: 0.6, y: 7.05, w: 8, h: 0.3, fontSize: 10, color: HEX.slate, margin: 0 } } },
  ],
  slideNumber: { x: 12.3, y: 7.05, w: 0.5, h: 0.3, fontSize: 10, color: HEX.slate, align: "right" },
});

function content(section, title, sub) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  if (sub) s.addText(sub, { placeholder: "body" });
  return s;
}
function card(s, x, y, w, h, name) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12, fill: { color: HEX.tint }, line: { color: HEX.tint }, objectName: name });
}
function bullets(s, items, opts) {
  s.addText(
    items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1, paraSpaceAfter: 8 } })),
    Object.assign({ fontSize: 16, color: C.text1, valign: "top", isTextBox: true }, opts)
  );
}
function chip(s, text, x, y, w, color) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h: 0.5, rectRadius: 0.25, fill: { color: color || HEX.teal }, line: { color: color || HEX.teal } });
  s.addText(text, { x, y, w, h: 0.5, fontSize: 15, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true });
}
function stat(s, big, label, x, y, w, dark) {
  s.addText(big, { x, y, w, h: 0.85, fontSize: 40, bold: true, color: dark ? C.background1 : C.text2, margin: 0, isTextBox: true });
  s.addText(label, { x, y: y + 0.85, w, h: 0.6, fontSize: 14, color: dark ? "CFE5E8" : HEX.slate, margin: 0, valign: "top", isTextBox: true });
}
const axisBase = () => ({
  catAxisLabelColor: HEX.slate, valAxisLabelColor: HEX.slate, catAxisLabelFontSize: 12, valAxisLabelFontSize: 11,
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt", titleFontFace: "+mn-lt",
  valGridLine: { color: HEX.grid, size: 0.75 }, catGridLine: { style: "none" }, catAxisLineColor: "9DAFB3", valAxisLineShow: false,
});

const L = Object.fromEntries(D.ladder.map((r) => [r.key, r]));
const stock = L.stage0_naive_stock_lgbm_all_raw, final = L.stage3_static_optimal_ensemble;
const pct = Math.round((1 - final.clean_mae / stock.clean_mae) * 100);
const money = (v) => "$" + v.toFixed(2);

// ---------------------------------------------------------------- 1 title
pres.addSection({ title: "Intro" });
let s = pres.addSlide({ masterName: "DARK", sectionTitle: "Intro" });
s.addText("Predicting truckload spot rates", { placeholder: "title" });
s.addText("Spotter AI · Machine Learning Engineer assessment · Maadhav", { placeholder: "body" });
stat(s, `${money(stock.clean_mae)} → ${money(final.clean_mae)}`, `error per load, stock model → final (−${pct}%)`, 0.8, 5.0, 4.6, true);
stat(s, `${final.clean_mape.toFixed(2)}%`, "mean absolute % error on four future months", 5.8, 5.0, 3.2, true);
stat(s, "−22%", "error on cities never seen in training", 9.4, 5.0, 3.2, true);
s.addNotes(`Hi, I'm Maadhav. This is my solution to the freight rate assessment. Headline: on months the model never saw, error per load goes from ${money(stock.clean_mae)} with a stock model to ${money(final.clean_mae)}, about ${final.clean_mape.toFixed(1)} percent of the rate.`);

// ---------------------------------------------------------------- 2 task
s = content("Intro", "This is a forecast, not a random split", "Labels stop in October; every prediction is for November or December");
const inputs = [
  ["train_test.csv", "48,000 labelled loads, Jan–Oct 2025"],
  ["validation.csv", "12,000 loads to price, Nov–Dec 2025"],
  ["December chart", "one lane, 31 days, only the date changes"],
];
inputs.forEach(([h, t], i) => {
  const y = 1.95 + i * 1.25;
  card(s, 0.6, y, 4.9, 1.05, "input" + i);
  s.addText(h, { x: 0.85, y: y + 0.12, w: 4.4, h: 0.4, fontSize: 18, bold: true, color: C.text2, margin: 0, isTextBox: true });
  s.addText(t, { x: 0.85, y: y + 0.52, w: 4.4, h: 0.4, fontSize: 15, color: C.text1, margin: 0, isTextBox: true });
});
const months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
months.forEach((m, i) => {
  const x = 6.1 + i * 0.55;
  const isPred = i >= 10;
  s.addShape(pres.shapes.RECTANGLE, { x, y: 2.6, w: 0.5, h: 1.0, fill: { color: isPred ? HEX.coral : HEX.mint }, line: { color: HEX.white } });
  s.addText(m, { x: x - 0.05, y: 3.7, w: 0.6, h: 0.35, fontSize: 12, color: HEX.slate, align: "center", margin: 0, isTextBox: true });
});
s.addText("labelled (train + validate)", { x: 6.1, y: 2.1, w: 5.4, h: 0.4, fontSize: 14, color: HEX.teal2, bold: true, margin: 0, isTextBox: true });
s.addText("predict", { x: 11.6, y: 2.1, w: 1.2, h: 0.4, fontSize: 14, color: HEX.coral, bold: true, margin: 0, isTextBox: true });
bullets(s, [
  "8 of the cities in Nov–Dec never appear in training (12% of loads)",
  "No December in the training data at all",
  "So every check has to train on the past and test on the future",
], { x: 6.1, y: 4.5, w: 6.6, h: 2.0 });
s.addNotes("The labelled data runs January to October and the loads to price are November and December, so this is a forecasting problem. Twelve percent of those loads come from cities the training data never saw, and there is no December at all. That shapes everything: every check trains on the past and tests on the future.");

// ---------------------------------------------------------------- 3 quote_signal
pres.addSection({ title: "Findings" });
s = content("Findings", "quote_signal copies the label, then turns to noise", "Correlation of quote_signal with rate per mile, by month");
const q = D.quote_signal;
const qSeries = (reg) => q.corr_rpm.slice(0, 10).map((v, i) => (q.regime[i] === reg ? v : 0));
s.addChart(pres.charts.BAR, [
  { name: "copy of label", labels: months.slice(0, 10), values: qSeries("direct") },
  { name: "mirrored copy", labels: months.slice(0, 10), values: qSeries("inverted") },
  { name: "noise", labels: months.slice(0, 10), values: qSeries("pure") },
], Object.assign(axisBase(), {
  x: 0.6, y: 1.75, w: 7.4, h: 4.9, barDir: "col", barGrouping: "stacked", barGapWidthPct: 45,
  chartColors: [HEX.teal2, HEX.amber, HEX.coral], valAxisMinVal: -1, valAxisMaxVal: 1, valAxisMajorUnit: 0.5, valAxisLabelFormatCode: "0.0",
  showLegend: true, legendPos: "b", legendFontSize: 12, legendColor: HEX.slate, objectName: "quote_signal chart",
}));
bullets(s, [
  "Jan, Feb, Mar, Jun, Sep: a near-exact copy of rate per mile (r ≈ +0.93)",
  "Apr, May, Jul, Oct: the same copy with the sign flipped (r ≈ −0.95)",
  "Aug and Nov–Dec: pure noise, uncorrelated with distance or equipment",
  "Pooled over the year it looks harmless (r ≈ 0)",
], { x: 8.4, y: 1.9, w: 4.3, h: 3.6, fontSize: 15 });
chip(s, "Decision: drop quote_signal", 8.4, 5.9, 4.2, HEX.coral);
s.addNotes("First finding. quote_signal is a copy of the target in some months, a mirrored copy in others, and pure noise in August and in November-December. Pooled over the year the correlation is near zero, so it is easy to miss. A model that uses it learns something that does not exist when it has to predict, so I dropped it.");

// ---------------------------------------------------------------- 4 market_index
s = content("Findings", "market_index is real, but its level drifts", "Daily market_index vs the lane-adjusted rate level (7-day mean)");
const dd = D.daily;
const lvl = dd.rate_level_pct;
const roll = lvl.map((_, i) => {
  const w = lvl.slice(Math.max(0, i - 3), i + 4).filter((v) => v !== null);
  return w.length >= 3 && lvl[i] !== null ? +(w.reduce((a, b) => a + b, 0) / w.length).toFixed(3) : null;
});
const step = 2;
const idx = dd.dates.map((_, i) => i).filter((i) => i % step === 0 && dd.dates[i] < "2025-11-01");
const MN = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"];
const lab = idx.map((i, k) => (k === 0 || dd.dates[i].slice(5, 7) !== dd.dates[idx[k - 1]].slice(5, 7) ? MN[+dd.dates[i].slice(5, 7) - 1] : " "));
s.addChart(
  [
    { type: pres.charts.LINE, data: [{ name: "market_index", labels: lab, values: idx.map((i) => dd.market_index[i]) }], options: { chartColors: [HEX.amber], lineSize: 1.5, lineDataSymbol: "none" } },
    { type: pres.charts.LINE, data: [{ name: "rate level (%)", labels: lab, values: idx.map((i) => (roll[i] === null ? 0 : roll[i])) }], options: { chartColors: [HEX.teal], lineSize: 3, lineDataSymbol: "none", secondaryValAxis: true, secondaryCatAxis: true } },
  ],
  Object.assign(axisBase(), {
    x: 0.6, y: 1.75, w: 7.9, h: 4.9, showLegend: true, legendPos: "b", legendFontSize: 12, legendColor: HEX.slate,
    catAxisLabelFontSize: 11,
    valAxes: [{ showValAxisTitle: true, valAxisTitle: "market_index", valAxisTitleColor: HEX.amber, valAxisMinVal: 0.75, valAxisMaxVal: 1.45, valAxisLabelFormatCode: "0.00" }, { showValAxisTitle: true, valAxisTitle: "rate level %", valAxisTitleColor: HEX.teal, valGridLine: { style: "none" }, valAxisMinVal: -5, valAxisMaxVal: 6 }],
    catAxes: [{ catAxisTitle: "2025" }, { catAxisHidden: true }],
    objectName: "market_index chart",
  })
);
bullets(s, [
  "Day to day, rates move with market_index (r = 0.70)",
  "But rates trend up about 7.5% a year while the index cycles: Sep looks like Jan to the index, not to rates",
  "Trees can't extrapolate that, so a raw market_index doubled the error",
], { x: 8.9, y: 1.9, w: 3.8, h: 3.6, fontSize: 15 });
chip(s, "Fix: model time separately", 8.9, 5.9, 3.8, HEX.teal);
s.addNotes("Second finding. market_index is a real signal: day-to-day moves line up with rates. But rates also trend up about seven and a half percent a year while the index cycles, so September looks like January to the index but not to the rates. Trees cannot extrapolate that, and giving them the raw index doubled the out-of-time error. The fix is to model time separately.");

// ---------------------------------------------------------------- 5 data quality
s = content("Findings", "Data-quality issues and how I handled them", "Planted problems found during exploration");
const dq = D.data, vv = D.validation;
const hdr = (t) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: HEX.teal } } });
s.addTable(
  [
    [hdr("Issue"), hdr("Size"), hdr("Fix")],
    ["Rate outliers (some 3–13× the lane norm)", `${vv.outlier_rows.toLocaleString()} rows (${(vv.outlier_fraction * 100).toFixed(1)}%)`, "Robust two-pass detector; excluded from training, reported separately"],
    ["Negative weights", `${dq.neg_weight}`, "Absolute value + flag"],
    ["Weights capped at 47,500 lb", `${dq.capped_weight.toLocaleString()}`, "Kept + flag"],
    ["Missing weight / market_index", `${dq.missing_weight} / ${dq.missing_mi}`, "Flags; market_index filled with the day's mean"],
    ["Distance ≫ straight line", "≈110", "Not an error: a 70-mile minimum. Kept"],
    ["Cities unseen in training", "8 cities, 12.1% of Nov–Dec", "Coordinates and geometry instead of city IDs"],
  ],
  { x: 0.6, y: 1.8, w: 12.1, colW: [4.0, 2.7, 5.4], fontSize: 15, color: HEX.text, border: { type: "solid", pt: 0.75, color: HEX.grid }, fill: { color: HEX.white }, rowH: 0.62, valign: "middle", margin: [0.06, 0.12, 0.06, 0.12] }
);
s.addNotes("The data has several planted problems. About three and a half percent of rates are far off their lane, some three to thirteen times too high. There are sign-flipped and capped weights, missing values, and eight cities in November-December that training never saw. Each has a flag or a fix, and the outliers are excluded from training but reported separately.");

// ---------------------------------------------------------------- 6 split
pres.addSection({ title: "Approach" });
s = content("Approach", "Validate the way the model will be used", "Expanding-window folds: train on the past, test on the next month");
const folds = ["Jul", "Aug", "Sep", "Oct"];
const foldMae = D.folds.stage3_static;
for (let f = 0; f < 5; f++) {
  const y = 1.95 + f * 0.62;
  const testM = f < 4 ? 6 + f : 10;
  s.addText(f < 4 ? `Fold ${f + 1}` : "Final", { x: 0.6, y, w: 0.9, h: 0.45, fontSize: 13, bold: f === 4, color: C.text1, margin: 0, valign: "middle", isTextBox: true });
  for (let m = 0; m < 12; m++) {
    let color = null;
    if (m < testM) color = HEX.mint;
    else if (f < 4 && m === testM) color = HEX.teal;
    else if (f === 4 && m >= 10) color = HEX.coral;
    if (color) s.addShape(pres.shapes.RECTANGLE, { x: 1.55 + m * 0.42, y, w: 0.4, h: 0.45, fill: { color }, line: { color: HEX.white } });
  }
  if (f < 4) s.addText(`$${foldMae[f].toFixed(2)}`, { x: 6.65, y, w: 0.9, h: 0.45, fontSize: 13, color: C.text2, bold: true, margin: 0, valign: "middle", isTextBox: true });
}
months.forEach((m, i) => s.addText(m[0], { x: 1.55 + i * 0.42, y: 5.05, w: 0.4, h: 0.3, fontSize: 11, color: HEX.slate, align: "center", margin: 0, isTextBox: true }));
s.addText("test-month error of the final blend →", { x: 3.6, y: 5.45, w: 4.0, h: 0.35, fontSize: 12, color: HEX.slate, italic: true, margin: 0, isTextBox: true });
const checks = [
  ["City holdout", "hide 8 cities completely; city IDs $48.94 → coordinates $37.97"],
  ["Adversarial validation", `AUC ${vv.adversarial_auc_all.toFixed(2)} train vs Nov–Dec, but ${vv.adversarial_auc_static.toFixed(2)} without the market columns`],
  ["Random k-fold, as a warning", `reports $${vv.random_kfold_clean_mae.toFixed(2)}: looks better, but it sees the future`],
];
checks.forEach(([h, t], i) => {
  const y = 1.9 + i * 1.45;
  card(s, 7.9, y, 4.8, 1.25, "check" + i);
  s.addText(h, { x: 8.1, y: y + 0.12, w: 4.4, h: 0.4, fontSize: 17, bold: true, color: C.text2, margin: 0, isTextBox: true });
  s.addText(t, { x: 8.1, y: y + 0.52, w: 4.45, h: 0.65, fontSize: 14, color: C.text1, margin: 0, valign: "top", isTextBox: true });
});
s.addNotes("This is how I split the data. Four expanding-window folds: train on everything before a month, test on that month, for July through October. Each month is a different regime, and August is the closest twin of November-December. On top of that: a city holdout for the unseen cities, adversarial validation showing the shift lives in the market columns, and a random k-fold as a warning, because it looks better precisely because it sees the future.");

// ---------------------------------------------------------------- 7 model
s = content("Approach", "Model: separate when from where", "A robust linear time model plus tree and neural lane models, on log rate");
const box = (x, y, w, h, title, body, fill, fg) => {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12, fill: { color: fill }, line: { color: fill } });
  s.addText(title, { x: x + 0.2, y: y + 0.15, w: w - 0.4, h: 0.4, fontSize: 17, bold: true, color: fg, margin: 0, isTextBox: true });
  if (body) s.addText(body, { x: x + 0.2, y: y + 0.6, w: w - 0.4, h: h - 0.7, fontSize: 14, color: fg, margin: 0, valign: "top", isTextBox: true });
};
const arrow = (x1, y1, x2, y2) => s.addShape(pres.shapes.LINE, { x: x1, y: y1, w: x2 - x1, h: y2 - y1, line: { color: HEX.slate, width: 1.5, endArrowType: "triangle" } });
box(0.6, 3.0, 2.3, 1.4, "Clean + flag", "outliers, weights, missing values", HEX.tint, HEX.text);
box(3.5, 1.8, 4.3, 1.7, "Time model (Huber, linear)", "market_index · trend · quarter-end ramp × equipment · weekday", HEX.amber, HEX.text);
box(3.5, 3.9, 4.3, 2.4, "Lane model (on the residual)", "", HEX.teal2, HEX.white);
const w = D.validation.blend_weights;
const lane = [["LightGBM", w.lgbm], ["CatBoost", w.catboost], ["XGBoost", w.xgboost], ["TabM", w.tabm], ["TabICLv2 + adapter", w.tabicl_sft]];
s.addText(lane.map(([n, v], i) => ({ text: `${n}  ${(v * 100).toFixed(0)}%`, options: { breakLine: i < lane.length - 1 } })), { x: 3.7, y: 4.5, w: 3.9, h: 1.7, fontSize: 14, color: C.background1, margin: 0, valign: "top", isTextBox: true });
box(8.4, 3.0, 2.0, 1.4, "Blend", "weights from out-of-time folds", HEX.tint, HEX.text);
box(11.0, 3.0, 1.7, 1.4, "rate $", "exp(log rate)", HEX.teal, HEX.white);
arrow(2.9, 3.7, 3.5, 2.65); arrow(2.9, 3.7, 3.5, 5.1); arrow(7.8, 2.65, 8.4, 3.5); arrow(7.8, 5.1, 8.4, 3.9); arrow(10.4, 3.7, 11.0, 3.7);
s.addText("The time part is linear, so it extrapolates into Nov–Dec; trees only handle geography, which does not drift.", { x: 0.6, y: 6.45, w: 12.1, h: 0.45, fontSize: 15, italic: true, color: HEX.slate, margin: 0, isTextBox: true });
s.addNotes("The model separates when from where. A small robust linear model handles time: the daily market index, a trend, a quarter-end ramp per equipment type, and weekday. It's linear, so it extrapolates into November and December in a controlled way. Then five lane models fit what's left from geography: LightGBM, CatBoost, XGBoost, a TabM neural net, and a pretrained TabICL model with a fine-tuned adapter. They are blended with weights picked on the out-of-time folds.");

// ---------------------------------------------------------------- 8 ladder
pres.addSection({ title: "Results" });
s = content("Results", "Same split, every approach: the data work is the result", "Mean absolute error per load, 4 out-of-time folds (Jul–Oct), clean rows");
const groups = [["stock", "stock / zero-shot, raw", HEX.coral], ["scratch", "from scratch", HEX.teal2], ["post", "pretrained + post-training", HEX.blue], ["ens", "RL router", HEX.slate], ["final", "final", HEX.teal]];
const labels = D.ladder.map((r) => r.label);
s.addChart(pres.charts.BAR, groups.map(([g, name]) => ({ name, labels, values: D.ladder.map((r) => (r.group === g ? r.clean_mae : 0)) })), Object.assign(axisBase(), {
  x: 0.6, y: 1.7, w: 8.6, h: 5.25, barDir: "bar", barGrouping: "stacked", barGapWidthPct: 35, catAxisOrientation: "maxMin",
  chartColors: groups.map((g) => g[2]), showValue: true, dataLabelPosition: "inEnd", dataLabelColor: HEX.white, dataLabelFontSize: 11, dataLabelFontBold: true,
  dataLabelFormatCode: '"$"0.00;;;', valAxisMaxVal: 100, valAxisMinVal: 0, valAxisHidden: true, valGridLine: { style: "none" }, catAxisLabelFontSize: 11, showLegend: false, objectName: "ladder chart",
}));
const ziro = L.stage2_zeroshot_tabiclv2_disentangled, sft = L.stage2_sft_tabiclv2_adapter, pz = L.tabpfn_zero, pf = L.tabpfn_ft, rl = L.stage3_grpo_rl_router;
const take = [
  [`−${pct}%`, "stock → cleaned features + time/lane split"],
  [`−$${(ziro.clean_mae - sft.clean_mae).toFixed(2)}`, "fine-tuned adapter on pretrained TabICLv2"],
  [`+$${(pf.clean_mae - pz.clean_mae).toFixed(2)}`, "full fine-tune of TabPFN-v2: worse"],
  [`${money(rl.clean_mae)} vs ${money(final.clean_mae)}`, "RL router vs static blend: no gain, not shipped"],
];
take.forEach(([big, t], i) => {
  const y = 1.75 + i * 1.3;
  card(s, 9.5, y, 3.2, 1.15, "take" + i);
  s.addText(big, { x: 9.7, y: y + 0.08, w: 2.9, h: 0.5, fontSize: 22, bold: true, color: i === 2 ? C.accent3 : C.text2, margin: 0, isTextBox: true });
  s.addText(t, { x: 9.7, y: y + 0.58, w: 2.9, h: 0.5, fontSize: 12, color: C.text1, margin: 0, valign: "top", isTextBox: true });
});
s.addNotes(`Here is the full comparison, all on the same four folds. Stock LightGBM on the raw columns: ${money(stock.clean_mae)}. A pretrained foundation model zero-shot on raw data: ${money(L.stage0_zeroshot_tabiclv2_raw.clean_mae)}. Trained from scratch on cleaned features with the time model, every family lands around 34 dollars. Post-training: a small adapter fine-tuned on TabICL's residuals helped by ${(ziro.clean_mae - sft.clean_mae).toFixed(2)} dollars in every fold, while fully fine-tuning TabPFN made it slightly worse. An RL router for the blend weights matched but didn't beat a static blend, so the static blend ships at ${money(final.clean_mae)}.`);

// ---------------------------------------------------------------- 9 robustness
s = content("Results", "Stable every month, and on cities it has never seen", "Left: error per test month. Right: error with 8 cities hidden from training");
const F = D.folds;
s.addChart(pres.charts.LINE, [
  { name: "Stock LightGBM, all raw", labels: F.folds, values: F.stage0_naive_all_raw },
  { name: "Stock LightGBM, no quote_signal", labels: F.folds, values: F.stage0_naive_raw_mi },
  { name: "XGBoost (scratch)", labels: F.folds, values: F.stage1_xgboost },
  { name: "Final blend", labels: F.folds, values: F.stage3_static },
], Object.assign(axisBase(), {
  x: 0.6, y: 1.75, w: 6.0, h: 5.0, chartColors: [HEX.coral, HEX.amber, HEX.teal2, HEX.teal], lineSize: 2.5, lineDataSymbolSize: 7,
  valAxisMinVal: 0, valAxisMaxVal: 125, valAxisLabelFormatCode: '"$"0', showLegend: true, legendPos: "b", legendFontSize: 11, legendColor: HEX.slate, objectName: "folds chart",
}));
const cityGroups = D.cities.labels.map((_, i) => (i === 0 ? 0 : i === D.cities.labels.length - 1 ? 2 : 1));
s.addChart(pres.charts.BAR, [0, 1, 2].map((g) => ({ name: ["city IDs", "coordinates", "final"][g], labels: D.cities.labels, values: D.cities.mae.map((v, i) => (cityGroups[i] === g ? v : 0)) })), Object.assign(axisBase(), {
  x: 6.9, y: 1.75, w: 5.8, h: 5.0, barDir: "col", barGrouping: "stacked", barGapWidthPct: 40, chartColors: [HEX.coral, HEX.teal2, HEX.teal],
  showValue: true, dataLabelPosition: "inEnd", dataLabelColor: HEX.white, dataLabelFontSize: 11, dataLabelFontBold: true, dataLabelFormatCode: '"$"0.0;;;',
  valAxisMinVal: 0, valAxisMaxVal: 55, valAxisLabelFormatCode: '"$"0', catAxisLabelFontSize: 10, showLegend: false, objectName: "cities chart",
}));
s.addNotes("The final blend is stable in every test month, between about 31 and 37 dollars, while stock models swing by forty. On the right, eight cities are hidden from training entirely: a model using city IDs gets 49 dollars, coordinate features bring it to 38, a 22 percent cut, which matters because 12 percent of November-December loads are from new cities.");

// ---------------------------------------------------------------- 10 december
s = content("Results", "The December chart", "Lexington → Fort Wayne, 360 mi, Dry Van, 32,000 lb; only the date changes");
s.addImage({ path: path.join(ROOT, "scorer_results/candidate_december.png"), x: 0.6, y: 1.75, w: 7.6, h: 3.38, altText: "Official score.py December chart" });
s.addText("Official score.py output", { x: 0.6, y: 5.2, w: 7.6, h: 0.35, fontSize: 12, color: HEX.slate, italic: true, margin: 0, isTextBox: true });
bullets(s, [
  "market_index for each December day comes from validation.csv: an input there, not a label",
  "Weekly rhythm follows the daily index; the upward drift is the quarter-end ramp learned from Mar, Jun, Sep",
  "Limit: no December in training, so no Christmas dip is learned",
  "Direction matches reality: DAT dry-van spot was up about $0.20/mi in Dec 2025 vs Nov",
], { x: 8.6, y: 1.8, w: 4.1, h: 4.8, fontSize: 15 });
s.addNotes("The December chart. Only the date changes, so I take each day's market index from the validation file, where it's an input. The weekly rhythm comes from that index and the upward drift is the quarter-end ramp learned from March, June and September. The honest limit: with no December history, no Christmas dip can be learned. The direction matches the real market, where DAT reported dry van spot rates up about 20 cents a mile in December.");

// ---------------------------------------------------------------- 11 extras
s = content("Results", "What else I tested", "Kept only what earned its place on the out-of-time folds");
const extras = [
  ["Time-series foundation model", "Chronos-2 zero-shot on the daily rate level: 1.92% error vs 0.53% for the simple linear time model"],
  ["A second dataset", "Same pipeline on a public freight-forwarding dataset: stock $243 → blend $230 (−5%), a noisier, different problem"],
  ["Uncertainty", `Conformal intervals: ${(vv.conformal_cov80 * 100).toFixed(1)}% / ${(vv.conformal_cov90 * 100).toFixed(1)}% coverage for 80% / 90% targets, usable to flag quotes for review`],
];
extras.forEach(([h, t], i) => {
  const x = 0.6 + i * 4.1;
  card(s, x, 1.9, 3.9, 2.4, "extra" + i);
  s.addText(h, { x: x + 0.25, y: 2.1, w: 3.4, h: 0.5, fontSize: 18, bold: true, color: C.text2, margin: 0, isTextBox: true });
  s.addText(t, { x: x + 0.25, y: 2.7, w: 3.4, h: 2.0, fontSize: 15, color: C.text1, margin: 0, valign: "top", isTextBox: true });
});
s.addText("Code map: data.py (cleaning, audits) · features.py · temporal.py (time model) · cv.py (folds, holdouts) · models.py · train.py · predict.py", { x: 0.6, y: 4.75, w: 12.1, h: 0.8, fontSize: 15, color: HEX.slate, margin: 0, isTextBox: true });
s.addNotes("A few more checks. A pretrained time-series model, Chronos-2, was three times worse than the simple linear time model on the daily level. The same pipeline runs unchanged on a second, public freight dataset with a modest gain. And conformal intervals hit their coverage targets, which is useful for flagging quotes for review. In the code, data.py holds the cleaning and the quote_signal audit, temporal.py the time model, cv.py the folds, and train.py runs the full comparison.");

// ---------------------------------------------------------------- 12 summary
pres.addSection({ title: "Close" });
s = pres.addSlide({ masterName: "DARK", sectionTitle: "Close" });
s.addText("Summary", { placeholder: "title" });
s.addText("github.com/vhmaadhav/spotter-freight-rate", { placeholder: "body" });
s.addText(
  [
    { text: "Found and removed the planted traps: quote_signal leakage, market_index drift, bad rows", options: { bullet: { type: "number" }, breakLine: true, paraSpaceAfter: 10 } },
    { text: "Validated the way it will be used: past → next month, plus unseen cities", options: { bullet: { type: "number" }, breakLine: true, paraSpaceAfter: 10 } },
    { text: `A simple, robust blend: ${money(final.clean_mae)} per load (${final.clean_mape.toFixed(2)}%) out of time`, options: { bullet: { type: "number" } } },
  ],
  { x: 0.8, y: 4.5, w: 11.7, h: 2.2, fontSize: 20, color: C.background1, valign: "top", isTextBox: true }
);
s.addNotes("To sum up: I found and removed the planted traps, validated the model the way it will actually be used, and shipped a simple, robust blend at about 33 dollars a load out of time. Extras like fine-tuning and RL were tested honestly and kept only where they helped. Thanks for watching.");

// ---------------------------------------------------------------- write
(async () => {
  const out = path.join(__dirname, "spotter_freight_slides.pptx");
  await pres.writeFile({ fileName: out });
  const { applyTheme } = require("./apply_theme.js"); // writes THEME colours into the deck theme
  await applyTheme(out, THEME);
  console.log("wrote", out);
})();
