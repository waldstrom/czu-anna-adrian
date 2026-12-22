"use strict";
window.StudioStartup.started();
const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];
const esc = (v) =>
  String(v ?? "").replace(
    /[&<>"']/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c],
  );
const fmt = (v) => Number(v).toLocaleString("en-US", { maximumFractionDigits: 2 });
const pct = (v) => (v == null ? "—" : (100 * v).toFixed(2) + "%");
const time = (s) =>
  (s >= 3600 ? Math.floor(s / 3600) + "h " : "") +
  (s >= 60 ? Math.floor((s % 3600) / 60) + "m " : "") +
  Math.floor(s % 60) +
  "s";
const date = (v) => new Date(v).toLocaleString("en-GB", { dateStyle: "medium", timeStyle: "short" });
const localClock = (s) => Date.parse(s + "Z"); // Preserve wall-clock labels across DST.
const icons = {
  grid: "M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z",
  lock: "M5 10h14v11H5zM8 10V7a4 4 0 0 1 8 0v3M12 14v3",
  wave: "M2 12h4l3-8 4 16 4-12 2 4h3",
  layers: "m12 3 10 5-10 5L2 8zM2 12l10 5 10-5M2 16l10 5 10-5",
  chart: "M4 3v17h17M8 15v-5m5 5V5m5 10v-3",
  book: "M12 6Q7 3 2 5v14q5-2 10 1 5-3 10-1V5q-5-2-10 1v14",
  history: "M3 11a9 9 0 1 1 2 7M3 5v6h6m3-4v6l4 2",
  chip: "M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3",
  terminal: "M3 4h18v16H3zM7 9l3 3-3 3m6 0h4",
  x: "M6 6l12 12M6 18 18 6",
  plus: "M12 5v14M5 12h14",
  settings: "M3 7h4m4 0h10M3 17h10m4 0h4M7 4h4v6H7zm6 10h4v6h-4z",
  play: "M6 4l13 8-13 8Z",
  down: "M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5",
  up: "M12 16V3m-5 5 5-5 5 5M4 15v5h16v-5",
  folder: "M3 6h7l2 2h9v12H3zM3 6V4h7l2 2h9v2",
  file: "M5 3h9l5 5v13H5zM14 3v6h5M8 13h8m-8 4h5",
  arrow: "M4 12h16m-7-7 7 7-7 7",
  more: "M5 9l7 7 7-7",
  clock: "M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M12 6v6l4 2",
  split: "M3 5h6l6 14h6M3 19h6L15 5h6M18 2l3 3-3 3m0 8 3 3-3 3",
};
const icon = (id) =>
  id ? `<svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><path d="${icons[id]}"/></svg>` : "";
const button = (action, label, id, style = "") =>
  `<button type="button" class="${style}" data-action="${action}">${icon(id)}${label}</button>`;
const option = (value, text, current) =>
  `<option value="${esc(value)}" ${value === current ? "selected" : ""}>${esc(text)}</option>`;
const studyLink = (name, text = name) =>
  `<a class="download" download href="/api/field/study/${name}">${icon("down")}${esc(text)}</a>`;
const metrics = (pairs) =>
  `<div class="metrics">${pairs.map(([label, value, hint]) => `<div><small>${label}</small><b>${value}</b><small>${hint || ""}</small></div>`).join("")}</div>`;
const table = (head, rows) =>
  `<div class="scroll"><table><thead><tr>${head.map((h) => `<th>${h}</th>`).join("")}</tr></thead><tbody>${rows.map((row) => `<tr>${row.map((cell) => `<td>${cell}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
const palette = {
  Vigilance: "#cb8621",
  Walking: "#326ba3",
  Foraging: "#128060",
  Resting: "#8871b6",
  Sleeping: "#3b8996",
  "Fast locomotion": "#bb4630",
  Trotting: "#ad4b88",
  Running: "#bb4630",
  Uncertain: "#8f9da0",
};
const color = (label) =>
  Object.hasOwn(palette, label)
    ? palette[label]
    : `hsl(${Array.from(label).reduce((n, c) => ((n * 31) % 360) + c.charCodeAt(0), 1) % 360} 42% 46%)`;
const dot = (label) => `<span class="dot" style="background:${color(label)}"></span>${esc(label)}`;
const pages = {
  models: ["Choose a model", "Red deer behaviour from collar recordings"],
  method: ["Training details", "Inspect the data, predictors and fitted settings for each pre-trained model."],
  inference: ["Apply a pre-trained model", "Choose a study model and run inference on your recordings."],
  predict: ["Custom inference", "Use a local model. Choose new animals for an independent test."],
  training: ["Train your own model", "Start a new XGBoost fit or add trees to a local model."],
  evaluation: [
    "Evaluation",
    "Explore your own training runs and compare predictions with your observations.",
  ],
  paper: ["Paper Example", "Explore the full study, from individual recordings to validation across deer."],
  history: ["Run history", "Reopen local analyses, fitted models and scientific exports."],
  setup: ["Setup & hardware", "Install Deer Studio and check which devices can run XGBoost."],
};
// A new workspace never inherits the other one's recordings, labels or predictions.
function workspace(model) {
  return { model, ranges: [], labels: null, sourceTrace: null, lastImport: null, view: null,
    device: "auto", threshold: 0, interval: null, vedbaSource: "calculated", navigator: null };
}
const workspaces = { study: workspace("motion-6"), custom: workspace(null) };
const scopeFor = (page) =>
  ["training", "predict", "evaluation"].includes(page) ? "custom" : page === "inference" ? "study" : null;
function selectWorkspace(scope) {
  if (!scope || state.scope === scope) return;
  state.scope = scope;
  state.explorer = null;
}
function setStudyModel(id) {
  if (!currentStudy(id)?.packaged || id === state.studyModel) return;
  workspaces.study.model = id;
  workspaces.study.view = null;
  if (state.scope === "study") state.explorer = null;
}
function jobPage(job) {
  return job.mode === "inference" ? (currentStudy(job.model) ? "inference" : "predict") : "training";
}
function startPage() {
  const pick = currentStudy("motion-6");
  const count = fitted().length;
  return `<section class="panel model-choice study-choice">
    <div class="choice-content">
      <div class="row"><div class="smallcap">Study models</div><span class="tag">${icon("lock")} Read only</span></div>
      <h2>Apply a pre-trained model${fieldHelp("pretrained", "Apply a pre-trained model")}</h2>
      <p>Predict behaviour from your collar recordings or try the DT1 example. No training or labels required.</p>
      <div class="choice-name"><b>Motion</b> · XGBoost · 6 classes · Acc + Mag</div>
      <p class="note">Use Motion for acceleration and magnetometry, or Relative posture for acceleration alone. Six classes combine Running and Trotting as Fast locomotion.</p>
      <div class="actions">
        <a class="download start-primary" href="#inference">Apply model ${icon("arrow")}</a>
        <a class="download" href="#method" data-study-id="motion-6">Training details</a>
        <a class="download" href="#paper">Paper evaluation</a>
      </div>
    </div>
    <div class="choice-evidence">
      <div class="smallcap">Motion · Held-out deer</div>
      <div class="headline-score"><strong>${pct(pick.animal_macro_f1)}</strong> mean macro F1</div>
      <div class="animal-scores" role="img" aria-label="Macro F1 by held-out deer">${pick.animals.map(a =>
        `<div title="${esc(a.id)} · ${pct(a.macro_f1)}"><span>${(a.macro_f1 * 100).toFixed(1)}</span><i style="height:${a.macro_f1 * 88}px"></i><b>${esc(a.id)}</b></div>`
      ).join("")}</div>
      <small>Each deer counts equally. Scores in %.</small>
    </div>
  </section>
  <section class="panel model-choice">
    <div class="choice-content">
      <div class="smallcap">Custom model</div>
      <h2>Train your own model${fieldHelp("training", "Train your own model")}</h2>
      <p>Start with labelled recordings or a synthetic example. Set the sensors and training parameters, then check how well the model transfers to new animals.</p>
      <p class="note">An ordinary CPU can train a small model. Try seven synthetic animals first. A faster workstation helps with larger datasets and repeated fits.</p>
      <div class="actions"><a class="download start-primary" href="#training">Open training ${icon("arrow")}</a>
        <a class="download" href="#setup">Check this computer</a>
      </div>
    </div>
    <div class="choice-steps"><div class="smallcap">Your workspace</div>
      ${[["training", "layers", "Train with labels"], ["predict", "wave", "Apply your model"], ["evaluation", "chart", "Review results"]].map(([id, symbol, title]) =>
        `<a ${count || id === "training" ? 'href="#' + id + '"' : 'aria-disabled="true"'}>${icon(symbol)} ${title}</a>`).join("")}
      <small>${count ? fmt(count) + " saved local " + (count === 1 ? "fit" : "fits") : "Inference and evaluation unlock after training."}</small>
    </div>
  </section>
  <details class="panel data-recipe"><summary>Will my recording work? Check the columns and try a short interval</summary>
    <p>Export one row per sensor sample, in time order. A CSV for an acceleration-only model can start like this.</p>
    <pre>Timestamp,Animal_ID,Acc_x,Acc_y,Acc_z,Behaviour
2026-06-15T08:30:00.000,D01,0.02,0.14,0.98,Walking
2026-06-15T08:30:00.100,D01,0.06,0.15,1.01,Walking</pre>
    <p>Use the original axes in g. Include all three magnetic axes (<code>Mag_x, Mag_y, Mag_z</code>) for Motion. Omit Behaviour for unlabelled inference. These two rows show the layout only. For a first test use several continuous minutes.</p>
    <p>Choose <b>Apply model</b> → <b>Files or folder</b>. Check the mapping preview and sampling rate, then try <b>Choose dates first</b> on text recordings. Compare predictions against observations from your own animals before interpreting time budgets.</p>
    <p>For training, identify each animal consistently and supply at least two behaviours. Each training fold needs two or more behaviours. Keep the logger clock aligned with your observations.</p>
  </details>`;
}
function emptyTraining() {
  return `<section class="panel empty-training">
    <h2>Start with labelled data${fieldHelp("labelled", "Start with labelled data")}</h2>
    <p>Import your recordings with behaviour labels or attach a separate observation CSV after import. For animal holdouts, include at least two individuals.</p>
    <div class="actions">${button("upload", "Files or folder", "folder", "primary")}
      ${button("synthetic", "Try synthetic data", "wave")}
      ${button("study-files", "Use study recordings", "book")}</div>
  </section>`;
}
async function useSynthetic() {
  if (state.active || state.importing || state.scope !== "custom" || !sample()) return;
  state.importing = { synthetic: true };
  progress("Preparing seven synthetic animals…");
  render();
  try {
    const src = state.history.sources.find((s) => s.synthetic) || await api("field/synthetic", "POST");
    if (!state.history.sources.some((s) => s.id === src.id)) state.history.sources.unshift(src);
    state.labels = state.lastImport = null;
    state.train.mode = "training";
    state.train.loao = true;
    addRange(src);
    await refreshInput();
  } finally {
    state.importing = null;
    progress();
    render();
  }
}

const state = {
  history: { sources: [], jobs: [] },
  scope: "study",
  get studyModel() { return workspaces.study.model; },
  train: {
    mode: "training",
    rounds: 80,
    depth: 5,
    learning_rate: 0.1,
    loao: true,
    use_mag: false,
    device: "auto",
  },
  evalId: "motion-6",
  paperId: "motion-6",
  paperSession: 0,
  messages: [],
  job: null,
  active: null,
  channel: 3,
};
for (const key of Object.keys(workspaces.study)) {
  Object.defineProperty(state, key, {
    get: () => workspaces[state.scope][key],
    set: (value) => { workspaces[state.scope][key] = value; },
  });
}
const log = (msg) => {
  state.messages.push(new Date().toLocaleTimeString() + "  " + msg);
  $("#events").textContent = state.messages.slice(-100).join("\n") + "\n" + (state.job?.console || "");
  $("#events").scrollTop = $("#events").scrollHeight;
};
function error(e) {
  log(String(e.message || e));
  const box = $("dialog[open] .error") || $("#alert");
  box.textContent = String(e.message || e);
  box.hidden = false;
  box.scrollIntoView({ block: "nearest" });
}
function progress(msg) {
  $("#progress").hidden = !msg;
  $("#progress").textContent = msg || "";
  if (msg && state.lastProgress !== msg) log(msg);
  state.lastProgress = msg;
  document.body.classList.toggle("busy", Boolean(msg));
}
async function api(path, method = "GET", data, raw = false) {
  const response = await fetch("/api/" + path, {
    method,
    headers: { "X-Studio-Token": state.token || "", ...(raw ? {} : { "Content-Type": "application/json" }) },
    body: raw ? data : JSON.stringify(data),
  });
  if (!response.ok) {
    const value = (await response.json().catch(() => ({}))).detail;
    const detail = Array.isArray(value)
      ? value.map((v) => v.loc.slice(1).join(".") + " " + v.msg).join(". ")
      : value;
    throw new Error(
      detail || `Request failed (${response.status}). Open the console or restart the launcher.`,
    );
  }
  return response.json();
}
function dialog(title, body) {
  $("#dialog-body").innerHTML =
    `<div class="row"><h2>${esc(title)}${fieldHelp(title)}</h2>${button("dismiss", "", "x", "close")}</div>
    <p class="error" role="alert" hidden></p>${body}`;
  $("#modal").showModal();
  $(".close").setAttribute("aria-label", "Close");
}
const sample = () => !state.ranges.length;
function sources() {
  if (sample()) return state.scope === "study" ? [state.preview.audit] : [];
  const lookup = new Map(state.history.sources.map((s) => [s.id, s]));
  return state.ranges.map((r) => lookup.get(r.source));
}
const currentStudy = (id) => state.study.models.find((m) => m.id === id);
const labelFor = (m) =>
  `${m.id.startsWith("posture-no-mag") ? "Relative posture" : m.name} · ${m.classes.length} classes · ${m.mag ? "Acc + Mag" : "Acc only"}`;
const fitted = () => state.history.jobs.filter((j) => j.status === "completed" && j.mode !== "inference");
function modelOptions() {
  if (state.scope === "custom")
    return fitted()
      .map((j) => option(j.id, "Local · " + j.id.slice(0, 7) + " · " + j.source, state.model))
      .join("");
  return state.study.models
    .filter((m) => m.packaged)
    .sort((a, b) => a.classes.length - b.classes.length)
    .map((m) => option(m.id, labelFor(m), state.model))
    .join("");
}
const devices = (current) =>
  ["auto", "cpu", "cuda"]
    .map((v, i) => option(v, ["Automatic", "CPU", "CUDA with CPU fallback"][i], current))
    .join("");
function modelPanel() {
  const m = currentStudy(state.model);
  return `<div class="model"><label>Model<select id="model">${modelOptions()}</select></label>
   <div class="micro">${m ? `<a href="#paper" data-model="${m.id}">OA ${pct(m.accuracy)} · Macro F1 ${pct(m.macro_f1)}</a> on held-out deer` : "Saved local fit"}</div></div>`;
}
const rates = (s) =>
  `${fmt(s.rate_hz)} Hz${s.sampling === "mixed" ? " · mixed" : s.resampled ? " → 10 Hz" : " · native"}`;
function sourcePanel() {
  const list = sources(),
    first = list[0];
  if (list.length > 1) return selectedSummary(list);
  return `<div class="source"><div class="file-icon">${icon("file")}</div><div class="source-info">
  <div><strong title="${esc(first.name)}">${esc(first.name)}</strong>${sample() || first.example ? '<span class="tag">Example</span>' : list.length > 1 ? `<span class="tag">+${list.length - 1}</span>` : ""}</div>
  <small>${esc(first.animals.slice(0, 2).join(", "))} &nbsp;·&nbsp; ${fmt(first.source_rows)} rows &nbsp;·&nbsp; ${rates(first)}</small>
  <button class="text" data-action="ranges">Review data &amp; ranges ${icon("more")}</button></div></div>`;
}
function configPanel() {
  const batch = !sample() && batchGroups().length > 1;
  return `<section class="panel picker">
    ${sourcePanel()}${modelPanel()}<div class="actions">
      ${button("settings", "", "settings", "gear")}
      ${button("run", batch ? "Run together" : state.interval ? "Run interval" : "Run inference", "play", batch ? "run" : "primary run")}
      ${batch ? batchButton("review", "Review batch", true, "primary") : ""}
    </div></section>`;
}
function settingsPanel() {
  dialog(
    "Inference settings",
    `<label>Compute device<select id="device">${devices(state.device)}</select></label>
    <label>Minimum confidence (0–1)<input id="threshold" type="number" min="0" max="1" step=".01" value="${state.threshold}"></label>
    <p>Lower scores are marked Uncertain. The CSV keeps the original prediction and class probabilities. These scores may be uncalibrated.</p>
    <p>Use CPU for short recordings. Automatic mode checks CUDA before the run.</p>
    ${button("apply-settings", "Apply settings", null, "primary")}`,
  );
}
function addRange(src, animal = src.suggested_animal || "") {
  if (!sample() && (src.example || src.synthetic || sources().some((s) => s.example || s.synthetic))) {
    state.ranges = [];
    state.labels = state.lastImport = null;
  }
  state.ranges.push({ source: src.id, animal, first: 1, last: src.source_rows });
}
function inputTrace(id) {
  const src = state.history.sources.find(s => s.id === id);
  return src && !src.deferred ? api("field/sources/" + id + "/trace.json") : null;
}
async function refreshInput() {
  const selected = workspaces[state.scope];
  state.view = null;
  state.interval = state.navigator = null;
  if (!sources().every((s) => s.ddmt_available)) state.vedbaSource = "calculated";
  selected.sourceTrace = sample() ? null : await inputTrace(sources()[0].id);
  if (selected !== workspaces[state.scope]) return;
  const mag = sources().every((s) => s.has_mag);
  if (currentStudy(state.model)?.mag && !mag)
    state.model = "posture-no-mag" + (state.model.endsWith("-6") ? "-6" : "");
  if (!mag && state.scope === "custom") state.train.use_mag = false;
  state.explorer = null;
  render();
}
function rangeRows() {
  const srcs = sources();
  return `<p>Use one ID for each individual across files. Row numbers refer to the original file and include both endpoints. Keep the ID blank to use the recorded IDs.</p>
    <div class="row"><small>${fmt(state.ranges.length)} selected ranges</small>${button("clear-ranges", "Clear selection", "x", "text")}</div>
    <div class="assignments">${state.ranges
      .map((r, i) => {
        const src = srcs[i],
          link = "/api/field/sources/" + src.id + "/";
        return `<div class="assignment"><div class="row"><strong>${esc(partName(src))}</strong>
      <div class="actions">${src.part_count > 1 && src.needs_id ? button("copy-id-" + i, "Use ID for all parts") : ""}${button("split-" + i, "Split", "split")}${button("remove-" + i, "Remove")}</div></div>
      <small>${rates(src)} · ${fmt(src.source_rows)} raw · ${src.deferred ? "streamed during inference" : fmt(src.rows) + " prepared"} · ${fmt(src.labelled_rows)} labelled · ${src.has_mag ? "Acc + Mag" : "Acc only"}</small>
      <div class="fields">${["animal", "first", "last"].map((key, k) => `<label>${["Animal ID", "First", "Last"][k]}<input data-range="${i}" data-key="${key}" value="${esc(k ? r[key] + src.source_start : r[key])}" ${k ? 'type="number" min="' + (1 + src.source_start) + '" max="' + (src.source_rows + src.source_start) + '"' : 'placeholder="' + esc(src.needs_id ? "Set animal ID" : src.animals.slice(0, 3).join(", ")) + '"'}></label>`).join("")}</div>
      <details><summary>Import audit${src.deferred ? "" : " &amp; prepared samples"}</summary>
      <p>${esc(src.start)} – ${esc(src.end)} · ${src.sessions} sessions</p><p>${esc(src.warnings.join(" "))}</p>
      <a href="${link}source.json" download>Audit JSON</a>${src.deferred ? "" : ` · <a href="${link}samples.csv.gz" download>Prepared CSV with VeDBA</a>`}</details></div>`;
      })
      .join("")}</div>`;
}
async function rangesPanel() {
  if (sample()) {
    state.importing = { example: true };
    render();
    try {
      await materialize();
    } finally {
      state.importing = null;
      render();
    }
    if (state.page !== "inference") return;
  }
  const before = JSON.stringify(state.ranges);
  const reloadingRows = $("#modal").open;
  dialog("Recordings & animal IDs", rangeRows() + button("apply-ranges", "Done", null, "primary"));
  if (reloadingRows) return; // Keep the original comparison across splits and removals.
  $("#modal").onclose = () => {
    $("#modal").onclose = null;
    // Reviewing the imported rows must not clear a saved time selection.
    if (before !== JSON.stringify(state.ranges)) refreshInput().catch(error);
  };
}
async function materialize() {
  const src =
    state.history.sources.find(
      (s) =>
        s.example &&
        s.clock_sha256 &&
        s.sha256 === state.preview.audit.sha256 &&
        s.study_codes &&
        s.source_start === 0 &&
        !s.source_stop,
    ) || (await api("field/sources?sample=true", "POST"));
  if (!state.history.sources.some((s) => s.id === src.id)) state.history.sources.unshift(src);
  addRange(src);
  state.sourceTrace = state.preview.trace;
}

function budget(result) {
  let at = 0;
  const counts = Object.entries(result.counts).sort((a, b) => b[1] - a[1]);
  const slices = counts.map(([l, n]) => `${color(l)} ${at}% ${(at += (100 * n) / result.windows)}%`);
  return `<section class="panel"><h2>Time budget${fieldHelp("budget", "Time budget")}</h2><small>All predicted seconds in this recording</small>
    <div class="budget"><div class="donut" style="background:conic-gradient(${slices.join(",")})"><div><b>${fmt(result.windows)}</b><small>seconds</small></div></div>
    <div class="shares">${counts.map(([l, n]) => `<div title="${time(n)}"><span>${dot(l)}</span><b>${((100 * n) / result.windows).toFixed(1)}%</b></div>`).join("")}</div></div></section>`;
}
const reusingTraining = () => state.page === "predict" &&
  sources().some((s) => state.trainingSources?.has(s.sha256));
function runModel(job) {
  const study = currentStudy(job.model);
  return study ? labelFor(study) : "Local fit · " + job.model.slice(0, 7);
}
function inferenceHistory() {
  const runs = state.history.jobs.filter(
    (j) => j.mode === "inference" && j.status === "completed" && jobPage(j) === state.page,
  );
  const choices = runs.map((j) => {
    const source = j.source + (j.ranges > 1 ? " · " + fmt(j.ranges) + " ranges" : "");
    const threshold = j.threshold == null ? "" : " · confidence ≥ " + fmt(100 * j.threshold) + "%";
    const interval = j.interval ? ` · ${clockLabel(j.interval.start)} – ${clockLabel(j.interval.stop)}` : "";
    const signal = j.vedba_source === "ddmt" ? " · DDMT VeDBA" : "";
    const label = `${date(j.created)} · ${j.id.slice(0, 7)} · ${source}${interval} · ${runModel(j)}${signal}${threshold} · ${fmt(j.windows)} s`;
    return option(j.id, label, state.view?.id);
  });
  return `<div class="inference-history">
    <label for="inference-run">${icon("history")}Inference history (${fmt(runs.length)})</label>
    <select id="inference-run" ${!runs.length || state.active || state.importing ? "disabled" : ""}>
      <option value="" disabled ${!state.view ? "selected" : ""}>${runs.length ? "Reopen a saved run…" : "No completed runs yet"}</option>
      ${choices.join("")}
    </select>
    <a href="#history">All runs</a>
  </div>`;
}
function inference() {
  if (state.importing) return state.importing.starting || state.importing.restoring ? "" :
    `<p class="note">${state.importing.streaming
      ? "Building the recording calendar. Studio will read sensor values in blocks when you run inference."
      : "Your recording calendar will appear here once the files are ready."}</p>`;
  if (currentBatch() && sample()) return inferenceHistory() + queuePanel();
  if (state.scope === "custom" && sample())
    return `${inferenceHistory()}${queuePanel()}<section class="panel">${modelPanel()}<p>Import a recording to start. You can include observations for a label comparison.</p>
      ${button("upload", "Files or folder", "folder", "primary")}</section>`;
  const live = state.active?.mode === "inference" ? state.active : null;
  const job = live || state.view;
  const plan = !job && !sample();
  const batch = plan && batchGroups().length > 1;
  const demo = !job && state.scope === "study" && sample() && state.model === "motion-6" &&
    !state.threshold && !state.labels && !state.interval && state.vedbaSource === "calculated";
  const result = job?.result;
  const indexed = live || result?.activity;
  const data = demo ? state.preview.result : job?.segment || result;
  const trace = job?.segment?.trace || job?.trace || state.sourceTrace || state.preview.trace;
  return `${inferenceHistory()}${plan && currentBatch() ? queuePanel() : ""}<div class="row intro"><h2>${plan ? "1 · Choose recording dates" : "Recording &amp; model"}${fieldHelp("recording", "recording selection")}</h2><div class="actions">
    ${result ? button("export", "Export results", "down") : ""}${button("upload", "Files or folder", "folder")}</div></div>
    ${importNote()}
    ${plan ? `${timeExplorer(null)}<div class="row intro"><h2 id="run-heading" tabindex="-1">2 · Choose a model &amp; run${fieldHelp("infer", "model settings")}</h2></div>
      ${batch ? '<p class="note">Review batch creates one run per matching file. Run together combines the selected files in one result.</p>' : ""}
      ${state.ranges.length > 2048 ? '<p class="note">Use Review batch for more than 2,048 ranges. Each recording will run separately.</p>' : ""}` : ""}
    ${configPanel()}${signalChoice()}${referenceInput()}${mappingAudit()}${plan && currentBatch() ? "" : queuePanel()}
    ${state.scope === "custom" ? `<div class="row note">${button("test-selected", "Replace with independent recordings", "folder", "text")}${button("clear-ranges", "Clear selection", "x", "text")}</div>` :
      `<p class="micro"><a href="#method">Training details</a> · <a href="#paper" data-model="${state.model}">Held-out evaluation</a> · Pre-trained weights are fixed.</p>`}
    ${reusingTraining() ? '<p class="import-note attention">This selection includes data from the last training run. Use independent animals to measure transfer. Importing new recordings here replaces the training selection and its labels.</p>' : ""}
    ${syntheticNote(sources().some((s) => s.synthetic) || fitted().some((j) => j.id === state.model && j.synthetic))}
    ${
      result
        ? `<div class="row note"><span>Completed · ${fmt(result.windows)} seconds · ${fmt(result.bout_count)} bouts · ${fmt(result.elapsed_s)} s on ${esc(result.device.toUpperCase())} · ${esc(job.id.slice(0, 7))}</span>
      ${!currentStudy(job.model) && result.comparison?.matched ? button("eval-" + job.id, "Open in Evaluation", "chart", "text") : ""}</div>
      ${inferenceDownloads(job)}`
        : live || plan
          ? ""
          : demo
            ? `<div class="note">Example · DT1 contributed to this fit. <a href="#paper">See held-out predictions in Paper Example →</a></div>`
            : `<div class="note">Source preview · Run inference for predictions and a comparison with any supplied labels.</div>`
    }
    ${!indexed && result?.sessions?.length ? `<label class="session">Recording shown below<select id="session">${result.sessions.map((s, i) => option(i, s.animal + " · " + s.session + " · " + time(s.windows), job.position)).join("")}</select></label>` : ""}
    ${result ? skippedSections(result) : ""}
    ${(result?.warnings || []).map((w) => `<p class="note">${esc(w)}</p>`).join("")}
    ${plan ? "" : timeExplorer(job)}
    ${indexed ? explorer(job) : !job && (state.vedbaSource === "ddmt" || plan) ? "" : explorer(job, trace, data)}
    ${result ? fileLinks(job, true) : ""}`;
}
function syntheticNote(used = sources().some((s) => s.synthetic)) {
  return used
    ? '<p class="import-note attention"><b>Synthetic data</b> · For learning the workflow only. Scores have no scientific interpretation.</p>'
    : "";
}
function training() {
  const t = state.train;
  return `${sample() ? emptyTraining() : `<div class="row intro"><h2>Labelled recordings${fieldHelp("labelled", "Labelled recordings")}</h2>
      <div class="actions">${button("upload", "Files or folder", "folder")}</div></div>
    ${importNote()}${syntheticNote()}${referenceInput()}${mappingAudit()}<section class="panel">${rangeRows()}</section>`}
  <section class="panel"><div class="row"><h2>Fit XGBoost${fieldHelp("fit", "Fit XGBoost")}</h2><select id="mode" aria-label="Training mode">${option("training", "Train a new model", t.mode)}<option value="finetune" ${t.mode === "finetune" ? "selected" : ""} ${fitted().length ? "" : "disabled"}>Continue a local model</option></select></div>
  ${
    t.mode === "finetune"
      ? modelPanel() +
        `<p>Fine-tuning adds trees to a new copy of your local fit. Include every original class and matching sensors. The parent may have seen these animals, so use independent recordings for evaluation.</p>`
      : `<p>Training from scratch learns all trees from your labels. Once you have a local fit, you can continue it on more data. Study models stay read only.</p>
      <label class="check"><input type="checkbox" data-train="use_mag" ${t.use_mag ? "checked" : ""}> Include magnetic axes in addition to acceleration</label>
    <label class="check"><input type="checkbox" data-train="loao" ${t.loao ? "checked" : ""}> Hold out each animal once, then fit all labelled windows</label>
    <p>Keep the same animal ID across deployments. Each training fold needs at least two classes. Only complete, consistently labelled seconds provide training targets.</p>`
  }
  <div class="fields">
    ${[
      ["rounds", "Boosting rounds", 1, 500, 1],
      ["depth", "Tree depth", 1, 10, 1],
      ["learning_rate", "Learning rate", 0.001, 1, 0.001],
    ]
      .map(
        ([k, title, min, max, step]) =>
          `<label>${title}<input data-train="${k}" type="number" value="${t[k]}" min="${min}" max="${max}" step="${step}"></label>`,
      )
      .join("")}
    <label>Device<select data-train="device">${devices(t.device)}</select></label>
  </div>
  <div class="row"><small>${sample() ? "Choose data above to enable training." : "Each run saves a new local model."}</small>
    ${button("run", t.mode === "training" ? "Start training" : "Continue training", "play", "primary run")}</div></section>
  ${state.trainingJob ? trainingResult(state.trainingJob) : ""}`;
}
function skippedSections(result) {
  if (!result.skipped?.length) return "";
  return `<details class="import-note attention"><summary>${fmt(result.skipped.length)} sections excluded · review before interpreting results</summary>
    ${table(
      ["Recording", "Session", "Rows", "Reason"],
      result.skipped.map((r) => [esc(r.source), esc(r.session), fmt(r.rows), esc(r.reason)]),
    )}</details>`;
}
function trainingResult(job) {
  const r = job.result;
  return `<section class="panel"><div class="row"><h2>Saved local model · ${job.id.slice(0, 7)}${fieldHelp("fitResult", "Saved local model")}</h2>
    <div class="actions">${button("local-eval", "Evaluation", "chart")}${button("use-model", "Use in Inference", "arrow", "primary")}</div></div>
    ${syntheticNote(!!job.synthetic)}
    <p>${esc(job.source)} · ${fmt(job.ranges)} ranges · ${fmt(r.windows)} windows · ${esc(r.device)} · ${fmt(r.elapsed_s)} s · ${r.metrics ? "LOAO macro F1 " + pct(r.metrics.macro_f1) : "Fit only, no independent score"}</p>
    ${skippedSections(r)}<p>${esc(r.warnings.join(" "))}</p>${fileLinks(job)}</section>`;
}
function chartSvg(classes) {
  const axes = [0, 0.25, 0.5, 0.75, 1];
  return `<svg viewBox="0 0 460 280" class="pr" role="img" aria-label="Precision by recall for each behaviour">
  ${axes.map((t) => `<path stroke="#dae4df" d="M50 ${232 - t * 212}h390M${50 + 390 * t} 20v212"/><text x="40" y="${237 - t * 212}" text-anchor="end">${t}</text><text x="${50 + 390 * t}" y="252" text-anchor="middle">${t}</text>`).join("")}
  ${classes.map((c) => `<polyline fill="none" stroke="${color(c.label)}" stroke-width="2.1" points="${c.pr.map(([r, p]) => `${50 + 390 * r},${232 - p * 212}`).join(" ")}"><title>${esc(c.label)} · AP ${pct(c.ap)}</title></polyline>`).join("")}
  <text x="240" y="276" text-anchor="middle">Recall</text><text x="50" y="13">Precision</text></svg>`;
}
function charts(m, local) {
  const top = m.importance.slice(0, 9);
  const max = Math.max(...top.map((f) => Math.abs(f.value)), 1e-10);
  return `<div class="two"><section class="panel"><h2>Precision–recall${fieldHelp("curves", "Precision–recall")}</h2>${chartSvg(m.classes)}
    <div class="legend">${m.classes.map((c) => `<span>${dot(c.label)}</span>`).join("")}</div></section>
    <section class="panel"><h2>Variable importance${fieldHelp("importance", "Variable importance")}</h2><p>${local ? "Mean split gain of the final fit" : "Mean drop in held-out macro F1 after permutation, in percentage points"}</p>
    ${top.map((f) => `<div class="bar"><div class="row"><span>${esc(f.feature)}</span><strong>${(f.value * (local ? 1 : 100)).toFixed(2)}</strong></div><i style="width:${(100 * Math.abs(f.value)) / max}%"></i></div>`).join("")}</section></div>
    <section class="panel"><h2>Class performance${fieldHelp("scores", "Class performance")}</h2>${table(
      ["Behaviour", "Seconds", "Precision", "Recall", "F1", "Average precision"],
      m.classes.map((c) => [
        dot(c.label),
        fmt(c.support),
        pct(c.precision),
        pct(c.recall),
        pct(c.f1),
        pct(c.ap),
      ]),
    )}</section>`;
}
const evaluationMetrics = (m, n, instances) =>
  metrics([
    [
      "Overall accuracy",
      pct(m.accuracy),
      m.intervals ? interval(m.intervals.accuracy) : "All held-out seconds",
    ],
    ["Macro F1", pct(m.macro_f1), m.intervals ? interval(m.intervals.macro_f1) : "Classes weighted equally"],
    ["Test windows", fmt(n), "One second each"],
    ["Animals", instances, "Each held out once"],
  ]);
const interval = (v) => `95% CI · ${pct(v.lower)} – ${pct(v.upper)}`;
function studyEvaluation() {
  const e = state.study,
    m = currentStudy(state.evalId);
  const picker = `<div class="row intro">
    ${button("study-overview", "← All study recordings", null, "text")}
    ${button("paper-reset", "Back to final pick", "history")}
    <select id="evaluate" aria-label="Paper model"><optgroup label="Paper · 20 comparisons">${e.models.map((x) => option(x.id, labelFor(x) + " · " + (x.algorithm === "xgboost" ? "XGB" : "RF"), m.id)).join("")}</optgroup></select></div>
    <h2>Held-out evaluation${fieldHelp("validation", "Held-out evaluation")}</h2><p class="note">${esc(labelFor(m))}</p>`;
  return `${picker}${evaluationMetrics(m, e.windows, e.animals)}
   <p class="note">Pooled out-of-fold results · 95% intervals resample seven animals. ${m.classes.length === 6 ? "Running and Trotting form Fast locomotion." : "Running and Trotting are distinct."} Independent performance on new populations is unknown.</p>
   ${charts(m, false)}
   ${sensorChart(m)}
   <section class="panel"><div class="row"><h2>Between animals${fieldHelp("animals", "Between animals")}</h2><small>Equal-animal macro F1 · ${pct(m.animal_macro_f1)}</small></div>
    ${table(
      ["Animal", "Seconds", "Accuracy", "Macro F1"],
      m.animals.map((a) => [esc(a.id), fmt(a.windows), pct(a.accuracy), pct(a.macro_f1)]),
    )}</section>
   <section class="panel"><h2>Confusion matrix${fieldHelp("matrix", "Confusion matrix")}</h2><p>Rows show observations, columns show predictions.</p>
   ${table(
     ["Observed", ...m.classes.map((c) => esc(c.label))],
     m.confusion.map((row, i) => [
       esc(m.classes[i].label),
       ...row.map(
         (n) =>
           `<span class="cell" style="background:rgba(35,126,115,${0.05 + (0.45 * n) / m.classes[i].support})">${fmt(n)}</span>`,
       ),
     ]),
   )}</section>
   <section class="panel"><h2>Compare all ${m.classes.length}-class models${fieldHelp("compare", "model comparison")}</h2>
   <p>Seven outer animal folds with three grouped inner folds and 12 tuning trials. None of the ten planned comparisons passed the Holm-adjusted 5% threshold.</p>
   ${table(
     ["Model", "Algorithm", "Magnetometer", "OA", "Macro F1"],
     e.models
       .filter((x) => x.classes.length === m.classes.length)
       .sort((a, b) => b.macro_f1 - a.macro_f1)
       .map((x) => [
         button("eval-" + x.id, esc(x.name), null, "text"),
         x.algorithm === "xgboost" ? "XGBoost" : "Random Forest",
         x.mag ? "Yes" : "No",
         pct(x.accuracy),
         pct(x.macro_f1),
       ]),
   )}</section>
   <section class="panel"><h2>Study exports${fieldHelp("studyExports", "Study exports")}</h2><div class="downloads">${["overall.csv", "animals.csv", "classes.csv", "pr.csv", "importance.csv", "comparisons.csv", "sampling.csv", "timings.csv", "evaluation.json", "provenance.json"].map((x) => studyLink(x)).join("")}</div></section>`;
}

function setup() {
  const h = state.hardware;
  return `<section class="panel"><h2>Local resources${fieldHelp("resources", "Local resources")}</h2>
    ${
      h
        ? metrics([
            ["CPU threads", h.cpu_threads],
            ["Available RAM", fmt(h.ram_available_gb) + " GB", "of " + fmt(h.ram_total_gb) + " GB"],
            ["NVIDIA GPUs", h.gpus.length],
            [
              "CUDA",
              h.cuda_ready == null
                ? "Untested"
                : h.cuda_ready
                  ? "Verified"
                  : h.profile === "cpu" && (!h.gpus.length || h.setup?.includes("--cpu"))
                    ? "CPU selected"
                    : "CPU fallback",
            ],
          ]) +
          `${h.setup ? `<div class="import-note"><strong>Startup check</strong> · ${esc(h.setup)}</div>` : ""}
          <p>${esc(h.detail)}</p>
      ${h.gpus.map((g, i) => `<div>GPU ${i} · ${esc(g)}</div>`).join("")}
      <small>Automatic mode uses verified CUDA for XGBoost. Data preparation, features and exports use the CPU.</small>`
        : "Detecting hardware…"
    }</section>
    ${benchmarkPanel()}
    <section class="panel help"><h2>Install &amp; start${fieldHelp("install", "Install & start")}</h2>
      <p>Download the repository ZIP and extract it into a writable folder. Connect to the internet for setup and updates. Keep the console open while you work.</p>
      <h3>Windows</h3><p>Double-click <code>launch_deer_studio.bat</code>. The launcher looks for a compatible 64-bit Python and can install Python 3.12 for your account. If installation is blocked, see <code>docs/install.md</code>. With NVIDIA hardware the launcher then installs and tests CUDA support. For CPU only, use <code>.\\launch_deer_studio.bat --cpu</code>.</p>
      <h3>Linux</h3><p>Install 64-bit Python 3.12 with pip and venv. In Terminal, open the folder and run <code>bash launch_deer_studio.sh</code>. Linux x86-64 also checks for NVIDIA automatically. Use <code>--cuda</code> to try CUDA if detection fails. Use <code>--cpu</code> for CPU only.</p>
      <h3>macOS · limited support, untested</h3><p>Use 64-bit Python 3.12 with pip and venv and run <code>bash launch_deer_studio.sh --cpu</code>. Install OpenMP with <code>brew install libomp</code> if needed.</p>
      <p>If a detected card fails, check <code>nvidia-smi</code>, driver compatibility and free video memory. Check <code>.deer_studio/setup.log</code>, restart Studio and run the benchmark again. CPU remains available. <a href="/diagnostics">Open diagnostics</a></p>
    </section>
    <section class="panel help"><h2>Sampling &amp; file limits${fieldHelp("sampling", "Sampling & file limits")}</h2>
      <p>The importer estimates mean frequency within each continuous section. It preserves measured intervals at 9–11 Hz and converts other rates to 10 Hz. Upsampling cannot restore lost motion. Always check sensor orientation, calibration and units.</p>
      <p>Select files or a folder, including subfolders. Studio prepares large recordings in blocks automatically. Keep at least 1 GiB of free space in addition to your data and exports.</p>
      <p>Choose up to 1,024 files per import. Studio checks available space and prepares up to 2,048 parts per file. A batch accepts 65,536 ranges. Each individual job accepts 2,048 ranges and 20,000 continuous segments. Training is limited to 50 million prepared samples and one million labelled windows, subject to available memory.</p>
      <p>Use Review data &amp; ranges to keep only the deployments you want. Use the same biological ID for all parts from one animal. Check the import report for any files the app skipped.</p>
    </section>`;
}
function historyPage() {
  return `${queuePanel()}<section class="panel"><h2>Analyses${fieldHelp("history", "Analyses")}</h2>
    ${
      state.history.jobs.length
        ? table(
            ["Started", "Type", "Source", "Model", "Status", ""],
            state.history.jobs.map((j) => [
              `${date(j.created)}<br><small>${esc(j.id.slice(0, 7))}</small>`,
              esc(j.mode),
              esc(j.source),
              j.model ? esc(runModel(j)) : "New fit",
              esc(j.status) + (j.mode === "inference" && j.windows ? " · " + fmt(j.windows) + " s" : ""),
              button("open-" + j.id, "Open", "arrow"),
            ]),
          )
        : "<p>Completed and interrupted analyses will appear here.</p>"
    }</section>
    ${importCollections()}<section class="panel"><h2>Local recordings${fieldHelp("saved", "Local recordings")}</h2><p>Recordings, prepared tables and outputs persist on this computer in <code>.deer_studio/field</code> by default. Existing installations can keep their previous workspace.</p>
    ${
      state.history.sources.length
        ? table(
            ["Recording", "Imported", "Sampling", "Rows", ""],
            state.history.sources.map((s) => [
              esc(partName(s)) + (s.deferred ? " · Indexed for inference" : ""),
              date(s.created),
              rates(s),
              fmt(s.source_rows),
              `<div class="actions">${button("add-" + s.id, "Add", "plus")}${button("delete-" + s.id, "Delete")}</div>`,
            ]),
          )
        : "<p>Import a recording or run the example to start.</p>"
    }</section>`;
}
const active = (job) => job && ["queued", "running"].includes(job.status);
function showJob(job) {
  state.job = job;
  $("#events").textContent = state.messages.slice(-100).join("\n") + "\n" + (job.console || "");
  $("#events").scrollTop = $("#events").scrollHeight;
  $("#console-actions").innerHTML = `<span>${esc(job.mode)} · ${esc(job.status)}</span>
    <a class="download" href="/api/field/jobs/${job.id}/files/console.log" download>Log file</a>
    ${active(job) ? button("stop", "Stop run") : job.result ? button("export", "Export", "down") : ""}`;
}
async function prepareTime() {
  if (state.importing || state.active || !sample()) return;
  state.importing = { starting: true };
  progress("Indexing the example recording…");
  render();
  try {
    await materialize();
  } finally {
    state.importing = null;
    progress();
    render();
  }
}
async function run() {
  if (queueBusy()) throw Error("Finish or cancel the current batch in Run history first.");
  if (state.active || state.importing) throw Error("Wait for the current import or analysis to finish.");
  if ($("#time-panel") && (state.navigator?.invalid || state.navigator?.loading))
    throw Error("Wait for the calendar and select an interval containing data.");
  state.importing = { starting: true };
  render();
  try {
    progress("Checking inputs and resources…");
    const train = state.page === "training";
    if (state.scope === "custom" && sample()) throw Error("Choose recordings first.");
    if (sample()) await materialize();
    const opts = train
      ? { ...state.train }
      : { mode: "inference", device: state.device, threshold: state.threshold,
          interval: state.interval, vedba_source: state.vedbaSource };
    if (opts.mode === "finetune") opts.loao = false;
    state.active = await api("field/jobs", "POST", {
      ...opts,
      model: opts.mode === "training" ? null : state.model,
      labels: state.labels?.id,
      ranges: state.ranges,
    });
    if (!train) state.view = state.navigator = null;
  } catch (e) {
    progress();
    throw e;
  } finally {
    state.importing = null;
    render();
  }
  await poll();
}
// The log can contain diagnostic warnings between predictions. Show progress
// from the worker's source and activity indexes, leaving the log in Console.
function inferenceProgress(job) {
  const block = job.block ? `Block ${fmt(job.block)} of ${fmt(job.ranges)}` : "Starting inference";
  const live = job.activity?.windows;
  return block + (live ? ` · ${time(live)} predicted · ${fmt(job.activity.revision)} batches`
    : " · Waiting for the first predictions");
}
function showInferenceProgress(job) {
  const root = $("#progress");
  if (!root.querySelector(".inference-stage")) {
    progress("Starting inference…");
    root.innerHTML = `<div class="row"><strong></strong>${button("stop","Stop run","x","text")}</div>
      <progress aria-label="Source blocks read"></progress><small class="inference-stage"></small>`;
  }
  root.querySelector("strong").textContent = job.recording || job.source;
  root.querySelector(".inference-stage").textContent = inferenceProgress(job);
  const bar = root.querySelector("progress");
  bar.max = job.ranges || 1;
  if (job.block > 1) bar.value = job.block - 1;
}
async function poll() {
  const id = state.active.id;
  const job = await api("field/jobs/" + id);
  if (id !== state.active?.id) return;
  showJob(job);
  if (active(job)) {
    state.active = job;
    const explorer = state.explorer;
    if (
      job.activity &&
      explorer?.open &&
      explorer.job?.id === job.id &&
      !explorer.dragging &&
      explorer.lastRevision !== job.activity.revision
    ) {
      explorer.job = job;
      explorer.lastRevision = job.activity.revision;
      explorer.load(true).catch((e) => {
        if (state.active?.id === job.id) error(e);
      });
    }
    const tail = (job.console || "")
      .trim()
      .split("\n")
      .pop()
      .replace(/^\S+T\S+\s+/, "");
    if (job.mode === "inference" && job.ranges > 1) showInferenceProgress(job);
    else progress(`${job.mode} · ${tail || "Starting local worker…"}`);
    setTimeout(
      () =>
        poll().catch((e) => {
          state.active = null;
          progress();
          error(e);
        }),
      job.mode === "inference" ? 500 : 1000,
    );
    return;
  }
  state.history = await api("field/history");
  if (job.result) {
    await restoreJob(job);
    log(`${job.mode} complete. Exports are available in Run history.`);
  }
  state.active = null;
  render();
  progress();
  if (job.error) error(job.error);
  if (job.result && job.mode !== "inference" && state.page === "training")
    $(".panel:last-child")?.scrollIntoView({ behavior: "smooth" });
}
function chooseEval(id) {
  if (currentStudy(id)) {
    state.evalId = id;
    state.paperDetail = true;
    location.hash = "paper";
  } else {
    state.evalRun = id;
    state.loadingEval = null;
    location.hash = "evaluation";
  }
  render();
  window.scrollTo(0, 0);
}
async function openRun(id) {
  if (state.active || state.importing) return;
  state.importing = { restoring: true };
  render();
  try {
    const job = await api("field/jobs/" + id);
    showJob(job);
    if (active(job) || !job.result) {
      $("#logs").showModal();
      if (job.error) log(job.error);
    } else if (await restoreJob(job)) {
      location.hash = jobPage(job);
    }
  } finally {
    state.importing = null;
    render();
  }
}
async function restoreJob(job) {
  const id = job.id;
  const spec = await api("field/jobs/" + id + "/files/request.json");
  const available = new Set(state.history.sources.map(s => s.id));
  const present = spec.ranges.every(r => available.has(r.source));
  if (!present) {
    dialog(
      "Archived results",
      `<p>${esc(job.source)} · ${date(job.created)} · ${esc(job.id.slice(0, 7))}</p>
      <p>The original import has been removed. The exports remain available.</p>${fileLinks(job)}`,
    );
    return;
  }
  // Fetch before replacing the selection so a missing file cannot mix two runs.
  const preview = job.mode === "inference" && !job.result.activity;
  const ranges = spec.selection?.every(r => available.has(r.source)) ? spec.selection : spec.ranges;
  const [sourceTrace, trace, segment] = await Promise.all([
    inputTrace(ranges[0].source),
    preview ? api("field/jobs/" + id + "/files/trace.json") : null,
    preview && job.result.sessions?.length ? api("field/jobs/" + id + "/sessions/0") : null,
  ]);
  selectWorkspace(scopeFor(jobPage(job)));
  state.lastImport = null;
  state.ranges = ranges.map(({ source, first, last, animal }) => ({ source, first, last, animal }));
  state.navigator = null;
  state.interval = spec.options.interval || null;
  state.vedbaSource = spec.options.vedba_source || "calculated";
  state.labels = spec.labels || null;
  state.sourceTrace = sourceTrace;
  state.view = null;
  if (job.mode === "inference") {
    state.model = job.model;
    state.threshold = spec.options.threshold;
    state.device = spec.options.device;
    state.view = { ...job, trace, segment, position: 0 };
    if (!currentStudy(job.model) && job.result.comparison?.matched) state.evalRun = job.id;
  } else {
    state.trainingJob = job;
    state.trainingSources = new Set(sources().map((s) => s.sha256));
    state.model = job.id;
    state.evalRun = job.id;
    state.localEval = job;
    state.loadingEval = null;
    Object.assign(state.train, spec.options);
  }
  return true;
}
function syncRunButtons() {
  const busy = !!(queueBusy() || state.active || state.importing || benchmarkBusy());
  const invalid = !!($("#time-panel") && (state.navigator?.invalid || state.navigator?.loading));
  for (const b of $$('#step-content [data-action="run"], #time-panel [data-navigate="run"]')) {
    const tooMany = state.ranges.length > 2048;
    b.disabled = busy || invalid || tooMany || (state.page === "training" && sample());
    b.title = tooMany ? "Select up to 2,048 ranges for a single run, or choose Review batch for inference." :
      benchmarkBusy() ? "Wait for the benchmark or stop it in Setup & hardware." :
      queueBusy() ? "Finish or cancel the current batch in Run history first." : "";
  }
  for (const b of $$('#step-content [data-action^="delete-"]')) b.disabled = busy;
}
function render() {
  const hash = location.hash.slice(1),
    requested = Object.hasOwn(pages, hash) ? hash : "models",
    hasFit = fitted().length > 0,
    page = !hasFit && ["predict", "evaluation"].includes(requested) ? "training" : requested;
  const scope = scopeFor(page);
  const blocked = scope && scope !== state.scope && (state.active || state.importing);
  if (!blocked) selectWorkspace(scope);
  if (state.scope === "custom" && !state.model && hasFit) state.model = fitted()[0].id;
  $$("[data-needs-fit]").forEach((link) => {
    if (hasFit) {
      link.removeAttribute("aria-disabled");
      link.removeAttribute("title");
      link.removeAttribute("tabindex");
    } else {
      link.setAttribute("aria-disabled", "true");
      link.title = "Train a local model to unlock this step.";
      link.tabIndex = -1;
    }
  });
  state.page = page;
  if (page !== "paper") state.paperDetail = false;
  const [title, subtitle] = pages[page];
  document.title = "Deer Studio · " + title;
  $("#heading").textContent = title;
  $("#subhead").textContent = subtitle;
  $$("aside a[href^='#']:not(.brand)").forEach((a) =>
    a.getAttribute("href") === "#" + page
      ? a.setAttribute("aria-current", "page")
      : a.removeAttribute("aria-current"),
  );
  $("#step-content").innerHTML = blocked
    ? '<p>Wait for the current import or analysis to finish before switching workspaces.</p>'
    : { models: startPage, method: studyTraining, inference, predict: inference, training, evaluation, paper, setup, history: historyPage }[page]();
  syncRunButtons();
  syncQueueSelection();
  syncBenchmark();
  if ($("#study-model") && (state.active || state.importing)) $("#study-model").disabled = true;
  if ($(".gear")) {
    $(".gear").setAttribute("aria-label", "Inference settings");
    $(".gear").title = "Inference settings";
  }
  if (state.active || state.importing)
    $$(
      '#step-content [data-action="synthetic"],#step-content #mode,#step-content [data-action="test-selected"],#step-content [data-action="use-model"],#step-content .reference-input button,#step-content .gear,#step-content [data-action="test-local"],#step-content [data-action="run"],#step-content [data-action="upload"],#step-content [data-action="ranges"],#step-content .assignment button,#step-content input:not(#pan),#step-content #model,#step-content [data-train],#step-content [data-action^="add-"],#step-content [data-action^="collection-"],#step-content [data-action^="open-"],#step-content [data-action^="delete-"],#step-content [data-action="clear-ranges"],#step-content [data-action="study-files"],#step-content [data-action="sample"]',
    ).forEach((el) => (el.disabled = true));
  if ($("#time-panel")) state.navigator.mount();
  if ($("#explorer")) state.explorer.load(!state.explorer.preview).catch(error);
}
async function click(action) {
  $("#alert").hidden = true;
  if (action === "dismiss") {
    $("dialog[open]")?.close();
    return;
  }
  if (handlePaperAction(action) || handleSensorDownload(action)) return;
  if (action === "synthetic") return useSynthetic();
  if (action === "test-selected") return uploadPanel(state.model);
  if (action === "attach-labels") return labelsPanel();
  if (action === "remove-labels") {
    state.labels = null;
    state.view = null;
    render();
    return;
  }
  if (action === "test-local") {
    return uploadPanel(state.localEval.mode === "inference" ? state.localEval.model : state.localEval.id);
  }
  if (action === "upload") return uploadPanel(reusingTraining() ? state.model : null);
  if (action === "prepare-time") return prepareTime();
  if (action === "study-files") return studySources();
  if (action === "report") return importReport();
  if (action === "download-report") return downloadReport();
  if (action === "cancel-import") {
    if (state.importing) {
      state.importing.stop = true;
      const stop = $("#progress button");
      if (stop) {
        stop.disabled = true;
        stop.textContent = "Stopping after this file…";
      }
    }
    return;
  }
  if (action === "clear-ranges") {
    state.ranges = [];
    state.lastImport = null;
    state.labels = null;
    $("#modal").close();
    return refreshInput();
  }
  if (action === "import") return importFiles();
  if (action === "index-file") return chooseFileTime();
  if (action === "settings") return settingsPanel();
  if (action === "apply-settings") {
    if (!$("#threshold").value || !$("#threshold").reportValidity()) return;
    state.threshold = Number($("#threshold").value);
    state.device = $("#device").value;
    state.view = null;
    $("#modal").close();
  }
  if (action === "sample") {
    selectWorkspace("study");
    state.lastImport = null;
    state.labels = null;
    $("#modal").close();
    state.ranges = [];
    state.model = "motion-6";
    state.threshold = 0;
    location.hash = "inference";
    return refreshInput();
  }
  if (action === "ranges") return rangesPanel();
  if (action === "apply-ranges") {
    $("#modal").close();
    return;
  }
  if (action.startsWith("copy-id-")) {
    const i = Number(action.slice(8)),
      srcs = sources(),
      id = state.ranges[i].animal;
    state.ranges.forEach((r, j) => {
      if (srcs[i].group_id === srcs[j].group_id) r.animal = id;
    });
    if ($("#modal").open) return rangesPanel();
    return render();
  }
  if (action.startsWith("split-") || action.startsWith("remove-")) {
    const i = Number(action.split("-")[1]),
      r = state.ranges[i];
    if (action.startsWith("split")) {
      if (r.last - r.first < 2) throw Error("Select more rows before splitting.");
      const mid = Math.floor((r.first + r.last) / 2);
      state.ranges.splice(i + 1, 0, { ...r, first: mid + 1 });
      r.last = mid;
    } else state.ranges.splice(i, 1);
    if (!$("#modal").open) state.view = null;
    if (!state.ranges.length) {
      state.labels = null;
      $("#modal").close();
      return refreshInput();
    }
    if ($("#modal").open) return rangesPanel();
    if (action.startsWith("split")) return render();
    return refreshInput();
  }
  if (action === "run") return run();
  if (action === "stop" && state.active) return api("field/jobs/" + state.active.id + "/stop", "POST");
  if (action === "export" || action === "export-local") {
    const job = action === "export-local" ? state.localEval : $("#logs").open ? state.job : state.view;
    $("#logs").close();
    dialog("Export results", `<p>${esc(job.source)} · ${esc(job.id.slice(0, 7))}</p>${fileLinks(job)}`);
    return;
  }
  if (action.startsWith("eval-")) return chooseEval(action.slice(5));
  if (action === "local-eval") return chooseEval(state.trainingJob.id);
  if (action === "use-model") {
    state.model = state.trainingJob.id;
    state.view = null;
    location.hash = "predict";
  }
  if (action.startsWith("open-")) return openRun(action.slice(5));
  const reopenPage = () => state.scope === "study" ? "inference"
    : sources().some(s => s.deferred) ? "predict" : "training";
  if (action.startsWith("collection-")) {
    const all = state.history.sources.filter((s) => s.collection === action.slice(11)).reverse();
    if (!all.length) throw Error("Import no longer available.");
    if (all.some((s) => s.synthetic)) selectWorkspace("custom");
    if (!fitted().length && all.some(s => s.deferred)) selectWorkspace("study");
    state.ranges = [];
    state.lastImport = null;
    state.labels = null;
    for (const s of all) addRange(s);
    location.hash = reopenPage();
    return refreshInput();
  }
  if (action.startsWith("add-")) {
    const src = state.history.sources.find((s) => s.id === action.slice(4));
    if (src.example || (src.deferred && !fitted().length)) selectWorkspace("study");
    if (src.synthetic) selectWorkspace("custom");
    if (src.example || src.synthetic) {
      state.ranges = [];
      state.labels = state.lastImport = null;
    }
    if (!state.ranges.some((r) => r.source === src.id)) addRange(src);
    location.hash = reopenPage();
    return refreshInput();
  }
  if (action.startsWith("delete-")) {
    if (!confirm("Delete this local recording and its prepared samples? Analysis outputs will remain."))
      return;
    const key = action.slice(7);
    await api("field/sources/" + key, "DELETE");
    state.history = await api("field/history");
    for (const selection of Object.values(workspaces)) {
      if (!selection.ranges.some((r) => r.source === key)) continue;
      selection.ranges = selection.ranges.filter((r) => r.source !== key);
      selection.view = selection.navigator = selection.interval = null;
      if (!selection.ranges.length) selection.labels = null;
      selection.sourceTrace = selection.ranges.length
        ? await inputTrace(selection.ranges[0].source) : null;
    }
    return refreshInput();
  }
  if (action === "probe" && !benchmarkBusy()) return benchmarkRequestStatus("start");
  render();
}
function updateMachine() {
  const h = state.hardware;
  $("#machine").textContent =
    (h.cuda_ready ? "CUDA ready" : h.gpus.length && h.cuda_ready == null ? "GPU detected" : "CPU") +
    " · " +
    Math.round(h.ram_available_gb) +
    " GB free";
}
async function selectSession(position) {
  const view = state.view;
  view.position = position;
  const segment = await api("field/jobs/" + view.id + "/sessions/" + position);
  if (view.position === position) {
    view.segment = segment;
    render();
  }
}
async function change(e) {
  const el = e.target;
  if (handlePaperChange(el)) return;
  if (el.id === "inference-run" && el.value) return openRun(el.value);
  if (el.id === "vedba-source") {
    state.vedbaSource = el.value;
    state.view = state.navigator = state.explorer = null;
    if (sample() && el.value === "ddmt") return prepareTime();
    render();
    return;
  }
  if (el.id === "study-model") {
    setStudyModel(el.value);
    render();
    return;
  }
  if (el.id === "session") return selectSession(Number(el.value));
  if (el.dataset.range != null) {
    state.ranges[Number(el.dataset.range)][el.dataset.key] =
      el.dataset.key === "animal"
        ? el.value
        : Number(el.value) - sources()[Number(el.dataset.range)].source_start;
    if (!$("#modal").open) state.view = null;
    return;
  }
  if (el.id === "evaluate") return chooseEval(el.value);
  if (el.id === "mode") state.train.mode = el.value;
  else if (el.dataset.train) {
    state.train[el.dataset.train] =
      el.type === "checkbox" ? el.checked : el.type === "number" ? Number(el.value) : el.value;
    return;
  } else if (el.id === "model") {
    state.model = el.value;
    state.view = null;
  } else return;
  render();
}
async function init() {
  $$("[data-icon]").forEach((el) => el.insertAdjacentHTML("afterbegin", icon(el.dataset.icon)));
  const [boot, preview, study, history] = await Promise.all(
    ["bootstrap", "field/study/preview.json", "field/study/evaluation.json", "field/history"].map((x) =>
      api(x),
    ),
  );
  const expected = new URLSearchParams(location.search).get("studio_instance");
  if (
    document.documentElement.dataset.instance !== boot.service.instance_id ||
    (expected && expected !== boot.service.instance_id)
  )
    throw Error("Server instance changed. Use the URL shown in the current launcher.");
  Object.assign(state, { token: boot.session_token, preview, study, history });
  document.addEventListener("click", (e) => {
    if (e.target.closest('a[aria-disabled="true"]')) {
      e.preventDefault();
      return;
    }
    const link = e.target.closest("[data-study-id]");
    if (link && !state.active && !state.importing) setStudyModel(link.dataset.studyId);
    const el = e.target.closest("[data-action],[data-model]");
    if (el?.dataset.model) {
      state.evalId = el.dataset.model;
      state.paperDetail = true;
    }
    if (e.target.closest('nav a[href="#paper"]')) {
      state.paperDetail = false;
      if (state.page === "paper") render();
    }
    if (el?.dataset.action) click(el.dataset.action).catch(error);
  });
  document.addEventListener("input", (e) => {
    if (e.target.dataset.range != null || e.target.dataset.train) change(e).catch(error);
  });
  document.addEventListener("change", (e) => change(e).catch(error));
  $("#console").onclick = () => $("#logs").showModal();
  window.addEventListener("hashchange", () => {
    $("#alert").hidden = true;
    render();
    window.scrollTo(0, 0);
  });
  log("Deer Studio " + boot.service.version + " · local session ready");
  render();
  window.StudioStartup.ready();
  initBenchmark();
  api("field/hardware")
    .then((h) => {
      if (state.benchmark?.hardware && state.benchmark.status === "completed") return;
      state.hardware = h;
      updateMachine();
      if (state.page === "setup") render();
      if (h.setup) log(h.setup);
      log(h.detail);
    })
    .catch(error);
  initQueue();
  state.active = history.jobs.find(j => active(j) && !j.batch_id);
  if (state.active) {
    const config = await api("field/jobs/" + state.active.id + "/files/request.json");
    const page = jobPage(state.active);
    selectWorkspace(scopeFor(page));
    location.hash = page;
    state.ranges = (config.selection || config.ranges).map(({ source, first, last, animal }) => ({ source, first, last, animal }));
    state.interval = config.options.interval || null;
    state.vedbaSource = config.options.vedba_source || "calculated";
    state.labels = config.labels || null;
    if (state.active.mode === "inference") {
      state.model = config.model;
      state.threshold = config.options.threshold;
      state.device = config.options.device;
    } else {
      if (config.model && !currentStudy(config.model)) state.model = config.model;
      Object.assign(state.train, config.options);
    }
    render();
    await poll();
  }
}
init().catch((e) => window.StudioStartup.fail("Could not open Deer Studio.", e.message));
