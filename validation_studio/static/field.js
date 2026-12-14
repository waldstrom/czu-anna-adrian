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
  wave: "M2 12h4l3-8 4 16 4-12 2 4h3",
  layers: "m12 3 10 5-10 5L2 8zM2 12l10 5 10-5M2 16l10 5 10-5",
  chart: "M4 3v17h17M8 15v-5m5 5V5m5 10v-3",
  book: "M12 6Q7 3 2 5v14q5-2 10 1 5-3 10-1V5q-5-2-10 1v14",
  history: "M3 11a9 9 0 1 1 2 7M3 5v6h6m3-4v6l4 2",
  chip: "M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3",
  external: "M11 5H4v15h15v-7M13 3h8v8m0-8L10 14",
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
  inference: ["Inference", "Predict behaviour from collar recordings."],
  training: ["Training", "Fit a new classifier or continue training a saved model."],
  evaluation: ["Evaluation", "Compare behaviour models on animals excluded from training."],
  paper: ["Paper Example", "Explore the full study, from individual recordings to validation across deer."],
  history: ["Run history", "Reopen local analyses, fitted models and scientific exports."],
  setup: ["Setup & hardware", "Install Deer Studio and check which devices can run XGBoost."],
};
const state = {
  history: { sources: [], jobs: [] },
  ranges: [],
  model: "motion-6",
  device: "auto",
  threshold: 0,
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
  sourceTrace: null,
  job: null,
  active: null,
  view: null,
  channel: 3,
  zoom: 1,
  offset: 0,
};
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
    `<div class="row"><h2>${esc(title)}</h2>${button("dismiss", "", "x", "close")}</div>
    <p class="error" role="alert" hidden></p>${body}`;
  $("#modal").showModal();
  $(".close").setAttribute("aria-label", "Close");
}
const sample = () => !state.ranges.length;
function sources() {
  if (sample()) return [state.preview.audit];
  const lookup = new Map(state.history.sources.map((s) => [s.id, s]));
  return state.ranges.map((r) => lookup.get(r.source));
}
const currentStudy = (id) => state.study.models.find((m) => m.id === id);
const labelFor = (m) =>
  `${m.id.startsWith("posture-no-mag") ? "Relative posture" : m.name} · ${m.classes.length} classes · ${m.mag ? "Acc + Mag" : "Acc only"}`;
const fitted = () => state.history.jobs.filter((j) => j.status === "completed" && j.mode !== "inference");
function modelOptions() {
  return (
    state.study.models
      .filter((m) => m.packaged)
      .sort((a, b) => a.classes.length - b.classes.length)
      .map((m) => option(m.id, labelFor(m), state.model))
      .join("") +
    fitted()
      .map((j) => option(j.id, "Local · " + j.id.slice(0, 7) + " · " + j.source, state.model))
      .join("")
  );
}
const devices = (current) =>
  ["auto", "cpu", "cuda"]
    .map((v, i) => option(v, ["Automatic", "CPU", "CUDA with CPU fallback"][i], current))
    .join("");
function modelPanel() {
  const m = currentStudy(state.model);
  return `<div class="model"><label>Model<select id="model">${modelOptions()}</select></label>
   <div class="micro">${m ? `<a href="#evaluation" data-model="${m.id}">OA ${pct(m.accuracy)} · Macro F1 ${pct(m.macro_f1)}</a> on held-out deer` : "Saved local fit"}</div></div>`;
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
  return `<section class="panel picker">
    ${sourcePanel()}${modelPanel()}<div class="actions">
      ${button("settings", "", "settings", "gear")}
      ${button("run", "Run inference", "play", "primary run")}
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
  if (
    !src.example &&
    state.ranges.length &&
    state.history.sources.find((s) => s.id === state.ranges[0].source)?.example
  )
    state.ranges = [];
  state.ranges.push({ source: src.id, animal, first: 1, last: src.source_rows });
}
async function refreshInput() {
  state.view = null;
  state.sourceTrace = sample() ? null : await api("field/sources/" + sources()[0].id + "/trace.json");
  const mag = sources().every((s) => s.has_mag);
  if (currentStudy(state.model)?.mag && !mag)
    state.model = "posture-no-mag" + (state.model.endsWith("-6") ? "-6" : "");
  if (!mag) state.train.use_mag = false;
  state.zoom = 1;
  state.offset = 0;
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
      <small>${rates(src)} · ${fmt(src.source_rows)} raw → ${fmt(src.rows)} prepared · ${fmt(src.labelled_rows)} labelled · ${src.has_mag ? "Acc + Mag" : "Acc only"}</small>
      <div class="fields">${["animal", "first", "last"].map((key, k) => `<label>${["Animal ID", "First", "Last"][k]}<input data-range="${i}" data-key="${key}" value="${esc(k ? r[key] + src.source_start : r[key])}" ${k ? 'type="number" min="' + (1 + src.source_start) + '" max="' + (src.source_rows + src.source_start) + '"' : 'placeholder="' + esc(src.needs_id ? "Set animal ID" : src.animals.slice(0, 3).join(", ")) + '"'}></label>`).join("")}</div>
      <details><summary>Import audit &amp; prepared samples</summary>
      <p>${esc(src.start)} – ${esc(src.end)} · ${src.sessions} sessions</p><p>${esc(src.warnings.join(" "))}</p>
      <a href="${link}source.json" download>Audit JSON</a> · <a href="${link}samples.csv.gz" download>Prepared CSV with VeDBA</a></details></div>`;
      })
      .join("")}</div>`;
}
async function rangesPanel() {
  if (sample()) await materialize();
  dialog("Recordings & animal IDs", rangeRows() + button("apply-ranges", "Done", null, "primary"));
  $("#modal").onclose = () => {
    $("#modal").onclose = null;
    refreshInput().catch(error);
  };
}
async function materialize() {
  const src =
    state.history.sources.find(
      (s) =>
        s.example &&
        s.sha256 === state.preview.audit.sha256 &&
        s.study_codes &&
        s.source_start === 0 &&
        !s.source_stop,
    ) || (await api("field/sources?sample=true", "POST"));
  if (!state.history.sources.some((s) => s.id === src.id)) state.history.sources.unshift(src);
  addRange(src);
  state.sourceTrace = state.preview.trace;
}

function timeline(trace, result) {
  const t0 = localClock(trace.start);
  const here = (result?.bouts || []).filter((b) => b.animal_id === trace.id && b.session === trace.session);
  const duration = trace.seconds / state.zoom,
    start = state.offset * (trace.seconds - duration);
  const end = start + duration;
  const data = trace.samples
    .map((row, i) => [trace.offsets[i], row[state.channel]])
    .filter(([t]) => t >= start && t <= end);
  if (!data.length)
    data.push([
      start,
      trace.samples[
        Math.max(
          0,
          trace.offsets.findLastIndex((t) => t <= start),
        )
      ][state.channel],
    ]);
  const vals = data.map((x) => x[1]),
    min = Math.min(...vals, 0),
    max = Math.max(...vals, 0.01);
  const x = (t) => (1000 * (t - start)) / duration,
    y = (v) => 137 - (129 * (v - min)) / (max - min);
  const points = data.map(([t, v]) => x(t).toFixed(1) + "," + y(v).toFixed(2)).join(" ");
  const ticks = Array.from({ length: 7 }, (_, i) =>
    new Date(t0 + (start + (duration * i) / 6) * 1000).toISOString().slice(11, 19),
  );
  const bars = here
    .map((b) => {
      const l = Math.max(0, x((localClock(b.start) - t0) / 1000));
      const r = Math.min(1000, x((localClock(b.end) - t0) / 1000));
      if (r <= l) return "";
      return `<rect x="${l}" y="0" height="23" width="${r - l + 0.12}" fill="${color(b.label)}"/>`;
    })
    .join("");
  const labels = result ? Object.keys(result.counts) : [];
  return `<section class="panel timeline">
  <div class="row"><div><h2>Activity timeline</h2><small>${esc(trace.id)} · ${esc(trace.start.slice(0, 10))} · ${time(trace.seconds)}${trace.partial ? " · first session" : ""}</small></div>
    <div class="actions"><select id="channel" aria-label="Sensor channel">${["Acceleration X", "Acceleration Y", "Acceleration Z", "VeDBA"].map((s, i) => option(i, s, state.channel)).join("")}</select>
      <div class="zoom">${[1, 4, 16].map((z) => button("zoom-" + z, z === 1 ? "Full" : z + "×", null, z === state.zoom ? "chosen" : "")).join("")}</div></div></div>
  <div class="plot" id="trace">
    <div class="scale">${[max, (max + min) / 2, min].map((v) => `<span>${v.toFixed(2)}</span>`).join("")}</div>
    <svg class="signal" viewBox="0 0 1000 145" preserveAspectRatio="none" role="img" aria-label="Sampled sensor values over time">
      <defs><linearGradient id="area" x2="0" y2="1"><stop stop-color="#138875" stop-opacity=".52"/><stop offset="1" stop-color="#66b49e" stop-opacity=".09"/></linearGradient></defs>
      <path d="M0 8H1000 M0 72H1000 M0 137H1000" stroke="#cedbd5" stroke-dasharray="4 4" fill="none"/>
      <polygon points="0,137 ${points} 1000,137" fill="url(#area)"/>
      <polyline points="${points}" stroke="#167c70" stroke-width="1.4" vector-effect="non-scaling-stroke" stroke-linejoin="round" fill="none"/>
    </svg>
    ${result ? `<svg class="bands" viewBox="0 0 1000 23" preserveAspectRatio="none" role="img" aria-label="Predicted behaviour bouts">${bars}</svg>` : ""}
    <div class="ticks">${ticks.map((t) => `<span>${t}</span>`).join("")}</div>
    <output id="tip" hidden></output></div>
    ${state.zoom > 1 ? `<input id="pan" aria-label="Time offset" type="range" min="0" max="1" step=".001" value="${state.offset}">` : ""}
    <div class="legend">${labels.map((l) => `<span>${dot(l)}</span>`).join("")}<small>Sampled trace${result ? " · 1 s predictions" : ""}</small></div>
    ${result?.bout_count > here.length ? `<small>The preview shows up to 300 bouts for this session. Download the CSV for all bouts.</small>` : ""}
  </section>`;
}
function connectTimeline(trace, result) {
  if (!$("#trace")) return;
  $("#trace").onpointermove = (e) => {
    const bounds = e.currentTarget.getBoundingClientRect(),
      frac = Math.min(1, Math.max(0, (e.clientX - bounds.left) / bounds.width));
    const elapsed = trace.seconds * (state.offset * (1 - 1 / state.zoom) + frac / state.zoom);
    const t = localClock(trace.start) + elapsed * 1000;
    const b = result?.bouts.find(
      (b) =>
        b.session === trace.session &&
        b.animal_id === trace.id &&
        localClock(b.start) <= t &&
        localClock(b.end) > t,
    );
    const i = trace.offsets.findIndex((s) => s >= elapsed),
      value = trace.samples[i < 0 ? trace.samples.length - 1 : i][state.channel];
    $("#tip").hidden = false;
    $("#tip").style.left = Math.max(0, Math.min(bounds.width - 161, frac * bounds.width)) + "px";
    $("#tip").innerHTML =
      `${new Date(t).toISOString().slice(11, 19)} · ≈ ${value.toFixed(3)}${b ? `<br>${esc(b.label)} · ${pct(b.confidence)}` : ""}`;
  };
  $("#trace").onpointerleave = () => ($("#tip").hidden = true);
}
function budget(result) {
  let at = 0;
  const counts = Object.entries(result.counts).sort((a, b) => b[1] - a[1]);
  const slices = counts.map(([l, n]) => `${color(l)} ${at}% ${(at += (100 * n) / result.windows)}%`);
  return `<section class="panel"><h2>Time budget</h2>
    <div class="budget"><div class="donut" style="background:conic-gradient(${slices.join(",")})"><div><b>${fmt(result.windows)}</b><small>seconds</small></div></div>
    <div class="shares">${counts.map(([l, n]) => `<div title="${time(n)}"><span>${dot(l)}</span><b>${((100 * n) / result.windows).toFixed(1)}%</b></div>`).join("")}</div></div></section>`;
}
function boutRows(result, filter = "") {
  const bs = result.bouts.filter((b) => !filter || b.label === filter);
  return table(
    ["Start", "Behaviour", "Duration", "Confidence"],
    bs.map((b) => [
      `<span title="${esc(b.animal_id)} · ${esc(b.session)} · ${esc(b.start)}">${esc(b.start.slice(11, 19))}</span>`,
      dot(b.label),
      time(b.seconds),
      pct(b.confidence),
    ]),
  );
}
function breakdown(result) {
  return `<div class="two breakdown">${budget(result)}
    <section class="panel"><div class="row"><h2>Behaviour bouts <span class="tag">${fmt(result.bout_count)}</span></h2>
    <select id="filter" aria-label="Filter bouts"><option value="">All behaviours</option>${Object.keys(
      result.counts,
    )
      .map((v) => option(v, v))
      .join("")}</select></div>
    <div id="bouts">${boutRows(result)}</div></section></div>`;
}
function fileLinks(job) {
  const files = job.result?.files || [];
  return `<div class="downloads">${[...files, "console.log", "request.json"].map((f) => `<a class="download" href="/api/field/jobs/${job.id}/files/${encodeURIComponent(f)}" download>${icon("down")}${esc(f)}</a>`).join("")}</div>`;
}
function inference() {
  const demo = sample() && state.model === "motion-6" && state.threshold === 0;
  const result = state.view?.segment || state.view?.result || (demo ? state.preview.result : null);
  const trace = state.view?.segment?.trace || state.view?.trace || state.sourceTrace || state.preview.trace;
  state.chart = { trace, result };
  return `<div class="row intro"><h2>Recording &amp; model</h2><div class="actions">
    ${state.view ? button("export", "Export results", "down") : ""}${button("upload", "Files or folder", "folder")}</div></div>
    ${importNote()}${configPanel()}
    ${
      state.view
        ? `<div class="row note"><span>Completed · ${fmt(state.view.result.windows)} windows · ${state.view.result.elapsed_s}s on ${esc(state.view.result.device.toUpperCase())} · ${esc(state.view.id.slice(0, 7))}</span>
      ${button("export", "Download files", "down", "text")}</div>`
        : demo
          ? `<div class="note">Example predictions from the all-animal fit. <a href="#paper">Explore all study recordings →</a></div>`
          : `<div class="note">Source preview · Run inference to see predictions for the selected ranges.</div>`
    }
    ${state.view?.result.sessions?.length ? `<label class="session">Recording shown below<select id="session">${state.view.result.sessions.map((s, i) => option(i, s.animal + " · " + s.session + " · " + time(s.windows), state.view.position)).join("")}</select></label>` : ""}
    ${state.view ? skippedSections(state.view.result) : ""}
    ${(state.view?.result.warnings || []).map((w) => `<p class="note">${esc(w)}</p>`).join("")}
    ${timeline(trace, result)}
    ${result ? breakdown(result) : ""}`;
}
function training() {
  const t = state.train;
  return `<div class="row intro"><h2>Labelled recordings</h2><div class="actions">${button("upload", "Files or folder", "folder")}</div></div>
  ${importNote()}<section class="panel">${sample() ? sourcePanel() + `<p>The example contains one animal. Import more labelled individuals for leave-one-animal-out cross-validation (LOAO), or fit without validation.</p>` : rangeRows()}</section>
  <section class="panel"><div class="row"><h2>Fit XGBoost</h2><select id="mode" aria-label="Training mode">${option("training", "Train from scratch", t.mode)}${option("finetune", "Fine-tune a model", t.mode)}</select></div>
  ${
    t.mode === "finetune"
      ? modelPanel() +
        `<p>Append trees to a copy. Provide all original classes and matching sensors. Fine-tuning has no independent validation because the parent may have seen these animals.</p>`
      : `<label class="check"><input type="checkbox" data-train="use_mag" ${t.use_mag ? "checked" : ""}> Include magnetic axes in addition to acceleration</label>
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
  <div class="row"><a href="/overnight.html">Nested tuning in Validation Studio ↗</a>${button("run", t.mode === "training" ? "Start training" : "Fine-tune model", "play", "primary run")}</div></section>
  ${state.job?.result && state.job.mode !== "inference" ? trainingResult(state.job) : ""}`;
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
  return `<section class="panel"><div class="row"><h2>Local model · ${job.id.slice(0, 7)}</h2>
    <div class="actions">${r.metrics ? button("local-eval", "Evaluation", "chart") : ""}${button("use-model", "Use in Inference", "arrow", "primary")}</div></div>
    <p>${fmt(r.windows)} windows · ${esc(r.device)} · ${fmt(r.elapsed_s)} s · ${r.metrics ? "LOAO macro F1 " + pct(r.metrics.macro_f1) : "Fit only, no independent score"}</p>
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
  return `<div class="two"><section class="panel"><h2>Precision–recall</h2>${chartSvg(m.classes)}
    <div class="legend">${m.classes.map((c) => `<span>${dot(c.label)}</span>`).join("")}</div></section>
    <section class="panel"><h2>Variable importance</h2><p>${local ? "Mean split gain of the final fit" : "Mean drop in held-out macro F1 after permutation, in percentage points"}</p>
    ${top.map((f) => `<div class="bar"><div class="row"><span>${esc(f.feature)}</span><strong>${(f.value * (local ? 1 : 100)).toFixed(2)}</strong></div><i style="width:${(100 * Math.abs(f.value)) / max}%"></i></div>`).join("")}</section></div>
    <section class="panel"><h2>Class performance</h2>${table(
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
function evaluation() {
  const e = state.study,
    m = currentStudy(state.evalId),
    local = state.localEval;
  const runs = state.history.jobs.filter(
    (j) => j.status === "completed" && j.mode === "training" && j.validated,
  );
  const picker = `<div class="row intro"><h2>${local ? "My animal holdouts" : "Full cross-validation"}</h2>
    <select id="evaluate" aria-label="Select evaluation"><optgroup label="Paper · 20 comparisons">${e.models.map((x) => option(x.id, labelFor(x) + " · " + (x.algorithm === "xgboost" ? "XGB" : "RF"), local?.id || m.id)).join("")}</optgroup>
    ${runs.length ? `<optgroup label="Local training">${runs.map((j) => option(j.id, j.id.slice(0, 7) + " · " + j.source, local?.id)).join("")}</optgroup>` : ""}</select></div>`;
  if (local) {
    const r = local.result,
      a = r.metrics;
    return (
      picker +
      evaluationMetrics(a, r.windows, a.folds.length) +
      charts(r.charts, true) +
      `<section class="panel"><h2>Local folds</h2>${table(
        ["Animal", "Windows", "Accuracy", "Macro F1"],
        a.folds.map((f) => [esc(f.animal_id), fmt(f.windows), pct(f.oa), pct(f.macro_f1)]),
      )}${fileLinks(local)}</section>`
    );
  }
  return `${picker}${evaluationMetrics(m, e.windows, e.animals)}
   <p class="note">Pooled out-of-fold results · 95% intervals resample seven animals. ${m.classes.length === 6 ? "Running and Trotting form Fast locomotion." : "Running and Trotting are distinct."} Independent performance on new populations is unknown.</p>
   ${charts(m, false)}
   <section class="panel"><div class="row"><h2>Between animals</h2><small>Equal-animal macro F1 · ${pct(m.animal_macro_f1)}</small></div>
    ${table(
      ["Animal", "Seconds", "Accuracy", "Macro F1"],
      m.animals.map((a) => [esc(a.id), fmt(a.windows), pct(a.accuracy), pct(a.macro_f1)]),
    )}</section>
   <section class="panel"><h2>Confusion matrix</h2><p>Rows show observations, columns show predictions.</p>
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
   <section class="panel"><h2>Compare all ${m.classes.length}-class models</h2>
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
   <section class="panel"><h2>Study exports</h2><div class="downloads">${["overall.csv", "animals.csv", "classes.csv", "pr.csv", "importance.csv", "comparisons.csv", "sampling.csv", "timings.csv", "evaluation.json", "provenance.json"].map((x) => studyLink(x)).join("")}</div></section>`;
}

function setup() {
  const h = state.hardware;
  return `<section class="panel"><div class="row"><h2>Local resources</h2>${button("probe", "Run benchmark", "chip", "primary run")}</div>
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
      <p>The benchmark times a small XGBoost fit and prediction. In Automatic mode, XGBoost uses verified CUDA. Preparing signals, extracting features and writing exports still use the CPU.</p>
      ${h.benchmark_ms.cpu ? `<b>CPU ${fmt(h.benchmark_ms.cpu)} ms · CUDA ${h.benchmark_ms.cuda ? fmt(h.benchmark_ms.cuda) + " ms" : "unavailable"}</b>` : ""}`
        : "Detecting hardware…"
    }</section>
    <section class="panel help"><h2>Install &amp; start</h2>
      <p>Install 64-bit Python 3.12, download the repository ZIP and extract it into a writable folder. Keep the console open while you work. Only the first setup or a dependency update needs internet access.</p>
      <h3>Windows</h3><p>Double-click <code>launch_validation_studio.bat</code>. On Windows x64 with NVIDIA the launcher tries a separate CUDA installation and tests the GPU first. For CPU only, use <code>.\\launch_validation_studio.bat --cpu</code>.</p>
      <h3>Linux &amp; macOS</h3><p>In Terminal, open the folder and run <code>bash launch_validation_studio.sh</code>. Linux x86-64 also checks for NVIDIA automatically. Use <code>--cuda</code> to try CUDA if detection fails. On macOS use CPU and install OpenMP with <code>brew install libomp</code> if needed.</p>
      <p>If a detected card fails, check <code>nvidia-smi</code>, driver compatibility and free video memory. Check <code>.validation_studio/setup.log</code>, restart Studio and run the benchmark again. CPU remains available. <a href="/diagnostics">Open diagnostics</a></p>
    </section>
    <section class="panel help"><h2>Sampling &amp; file limits</h2>
      <p>The importer estimates mean frequency within each continuous section. It preserves measured intervals at 9–11 Hz and converts other rates to 10 Hz. Upsampling cannot restore lost motion. Always check sensor orientation, calibration and units.</p>
      <p>Select files or a folder, including subfolders. Studio prepares large recordings in blocks automatically. Keep at least 1 GiB of free space in addition to your data and exports.</p>
      <p>Choose up to 1,024 files, 2 GiB each and 8 GiB total per import. A job accepts up to 2,048 ranges, 50 million prepared samples and 20,000 continuous segments. Training accepts up to one million labelled windows, subject to available memory.</p>
      <p>Use Review data &amp; ranges to keep only the deployments you want. Use the same biological ID for all parts from one animal. Check the import report for any files the app skipped.</p>
    </section>`;
}
function historyPage() {
  return `<section class="panel"><h2>Analyses</h2>
    ${
      state.history.jobs.length
        ? table(
            ["Started", "Type", "Source", "Status", ""],
            state.history.jobs.map((j) => [
              date(j.created),
              esc(j.mode),
              esc(j.source),
              esc(j.status),
              button("open-" + j.id, "Open", "arrow"),
            ]),
          )
        : "<p>Completed and interrupted analyses will appear here.</p>"
    }</section>
    ${importCollections()}<section class="panel"><h2>Local recordings</h2><p>Recordings, prepared tables and outputs persist on this computer in <code>.validation_studio/field</code> by default.</p>
    ${
      state.history.sources.length
        ? table(
            ["Recording", "Imported", "Sampling", "Rows", ""],
            state.history.sources.map((s) => [
              esc(partName(s)),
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
async function run() {
  if (state.active) throw Error("An analysis is already running. Open the console for progress.");
  try {
    progress("Checking inputs and resources…");
    const train = state.page === "training";
    if (sample()) await materialize();
    const opts = train
      ? { ...state.train }
      : { mode: "inference", device: state.device, threshold: state.threshold };
    if (opts.mode === "finetune") opts.loao = false;
    state.active = await api("field/jobs", "POST", { ...opts, model: state.model, ranges: state.ranges });
    if (!train) state.view = null;
    render();
    await poll();
  } catch (e) {
    progress();
    throw e;
  }
}
async function poll() {
  const id = state.active.id;
  const job = await api("field/jobs/" + id);
  if (id !== state.active?.id) return;
  showJob(job);
  if (active(job)) {
    const tail = (job.console || "")
      .trim()
      .split("\n")
      .pop()
      .replace(/^\S+T\S+\s+/, "");
    progress(`${job.mode} · ${tail || "Starting local worker…"}`);
    setTimeout(
      () =>
        poll().catch((e) => {
          state.active = null;
          progress();
          error(e);
        }),
      1000,
    );
    return;
  }
  state.active = null;
  progress();
  state.history = await api("field/history");
  if (job.result) {
    await restoreJob(job);
    log(`${job.mode} complete. Exports are available in Run history.`);
  }
  render();
  if (job.error) error(job.error);
  if (job.result && state.page === "training") $(".panel:last-child").scrollIntoView({ behavior: "smooth" });
}
async function chooseEval(id) {
  if (currentStudy(id)) {
    state.localEval = null;
    state.evalId = id;
  } else {
    state.localEval = await api("field/jobs/" + id);
    if (!state.localEval.result?.metrics) throw Error("No independent evaluation exists for this fit.");
  }
  location.hash = "evaluation";
  render();
  window.scrollTo(0, 0);
}
async function openRun(id) {
  const job = await api("field/jobs/" + id);
  if (state.active && state.active.id !== id)
    throw Error("Wait for the active analysis before opening another.");
  showJob(job);
  if (active(job) || !job.result) {
    $("#logs").showModal();
    if (job.error) log(job.error);
    return;
  }
  if (await restoreJob(job)) {
    location.hash = job.mode === "inference" ? "inference" : "training";
    render();
  }
}
async function restoreJob(job) {
  const id = job.id;
  const spec = await api("field/jobs/" + id + "/files/request.json");
  const present = spec.ranges.every((r) => state.history.sources.some((s) => s.id === r.source));
  if (!present) {
    dialog(
      "Archived results",
      `<p>The original import has been removed. The exports remain available.</p>${fileLinks(job)}`,
    );
    return;
  }
  state.ranges = spec.ranges.map(({ source, first, last, animal }) => ({ source, first, last, animal }));
  await refreshInput();
  if (job.mode === "inference") {
    state.model = job.model;
    state.threshold = spec.options.threshold;
    state.device = spec.options.device;
    state.view = { ...job, trace: await api("field/jobs/" + id + "/files/trace.json") };
    if (job.result.sessions?.length) await selectSession(0);
  } else {
    state.model = job.id;
    Object.assign(state.train, spec.options);
  }
  return true;
}
function render() {
  const hash = location.hash.slice(1),
    page = Object.hasOwn(pages, hash) ? hash : "inference";
  state.page = page;
  state.chart = null;
  const [title, subtitle] = pages[page];
  document.title = "Deer Studio · " + title;
  $("#heading").textContent = title;
  $("#subhead").textContent = subtitle;
  $$("aside a[href^='#']:not(.brand)").forEach((a) =>
    a.getAttribute("href") === "#" + page
      ? a.setAttribute("aria-current", "page")
      : a.removeAttribute("aria-current"),
  );
  $("#step-content").innerHTML = { inference, training, evaluation, paper, setup, history: historyPage }[
    page
  ]();
  if ($(".gear")) {
    $(".gear").setAttribute("aria-label", "Inference settings");
    $(".gear").title = "Inference settings";
  }
  if (state.active || state.importing)
    $$(
      '#step-content [data-action="run"],#step-content [data-action="upload"],#step-content [data-action="ranges"],#step-content .assignment button,#step-content input:not(#pan),#step-content #model,#step-content [data-train],#step-content [data-action^="add-"],#step-content [data-action^="collection-"],#step-content [data-action^="open-"],#step-content [data-action^="delete-"],#step-content [data-action="clear-ranges"],#step-content [data-action="study-files"],#step-content [data-action="sample"]',
    ).forEach((el) => (el.disabled = true));
  if (state.chart) connectTimeline(state.chart.trace, state.chart.result);
}
async function click(action) {
  $("#alert").hidden = true;
  if (action === "dismiss") {
    $("dialog[open]")?.close();
    return;
  }
  if (action === "upload") return uploadPanel();
  if (action === "study-files") return studySources();
  if (action === "series-export") return exportSeries();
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
    $("#modal").close();
    return refreshInput();
  }
  if (action === "import") return importFiles();
  if (action === "settings") return settingsPanel();
  if (action === "apply-settings") {
    if (!$("#threshold").value || !$("#threshold").reportValidity()) return;
    state.threshold = Number($("#threshold").value);
    state.device = $("#device").value;
    state.view = null;
    $("#modal").close();
  }
  if (action === "sample") {
    state.lastImport = null;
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
    state.view = null;
    if (!state.ranges.length) {
      $("#modal").close();
      return refreshInput();
    }
    if ($("#modal").open) return rangesPanel();
    if (action.startsWith("split")) return render();
    return refreshInput();
  }
  if (action === "run") return run();
  if (action === "stop" && state.active) return api("field/jobs/" + state.active.id + "/stop", "POST");
  if (action === "export") {
    const job = $("#logs").open ? state.job : state.view;
    $("#logs").close();
    dialog("Export results", `<p>${esc(job.source)} · ${esc(job.id.slice(0, 7))}</p>${fileLinks(job)}`);
    return;
  }
  if (action.startsWith("zoom-")) {
    state.zoom = Number(action.split("-")[1]);
    state.offset = 0;
  }
  if (action.startsWith("paper-model-")) {
    state.paperId = action.slice(12);
    render();
    $("#study-focus").scrollIntoView({ block: "start" });
    return;
  }
  if (action.startsWith("paper-view-")) {
    state.paperSession = Number(action.slice(11));
    render();
    $("#record-focus").scrollIntoView({ block: "start" });
    return;
  }
  if (action === "retry-study") {
    state.paperError = null;
    render();
    return;
  }
  if (action.startsWith("eval-")) return chooseEval(action.slice(5));
  if (action === "local-eval") return chooseEval(state.job.id);
  if (action === "use-model") {
    state.model = state.job.id;
    state.view = null;
    location.hash = "inference";
  }
  if (action.startsWith("open-")) return openRun(action.slice(5));
  if (action.startsWith("collection-")) {
    const all = state.history.sources.filter((s) => s.collection === action.slice(11)).reverse();
    if (!all.length) throw Error("Import no longer available.");
    state.ranges = [];
    state.lastImport = null;
    for (const s of all) addRange(s);
    location.hash = "inference";
    return refreshInput();
  }
  if (action.startsWith("add-")) {
    const src = state.history.sources.find((s) => s.id === action.slice(4));
    if (src.example) state.ranges = [];
    if (!state.ranges.some((r) => r.source === src.id)) addRange(src);
    location.hash = "inference";
    return refreshInput();
  }
  if (action.startsWith("delete-")) {
    if (!confirm("Delete this local recording and its prepared samples? Analysis outputs will remain."))
      return;
    const key = action.slice(7);
    await api("field/sources/" + key, "DELETE");
    state.history = await api("field/history");
    state.ranges = state.ranges.filter((r) => r.source !== key);
    return refreshInput();
  }
  if (action === "probe") {
    progress("Testing CPU and CUDA fits in isolated processes…");
    try {
      state.hardware = await api("field/hardware?probe=true");
      log(state.hardware.detail);
    } finally {
      progress();
    }
    updateMachine();
  }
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
    state.offset = 0;
    state.zoom = 1;
    render();
  }
}
async function change(e) {
  const el = e.target;
  if (el.id === "paper-task" || el.id === "paper-metric") {
    if (el.id === "paper-task") {
      const m = currentStudy(state.paperId);
      const peer = state.study.models.find(
        (x) =>
          x.name === m.name &&
          x.algorithm === m.algorithm &&
          x.mag === m.mag &&
          x.classes.length === Number(el.value),
      );
      state.paperId = peer.id;
    } else state.paperMetric = el.value;
    render();
    $("#" + el.id).focus({ preventScroll: true });
    return;
  }
  if (el.id === "paper-model" || el.id === "paper-session") {
    if (el.id === "paper-model") state.paperId = el.value;
    else state.paperSession = Number(el.value);
    render();
    $("#" + el.id).focus({ preventScroll: true });
    return;
  }
  if (el.id === "session") return selectSession(Number(el.value));
  if (el.id === "filter") {
    $("#bouts").innerHTML = boutRows(state.chart.result, el.value);
    return;
  }
  if (el.dataset.range != null) {
    state.ranges[Number(el.dataset.range)][el.dataset.key] =
      el.dataset.key === "animal"
        ? el.value
        : Number(el.value) - sources()[Number(el.dataset.range)].source_start;
    state.view = null;
    return;
  }
  if (el.id === "evaluate") return chooseEval(el.value);
  if (el.id === "mode") state.train.mode = el.value;
  else if (el.dataset.train) {
    state.train[el.dataset.train] =
      el.type === "checkbox" ? el.checked : el.type === "number" ? Number(el.value) : el.value;
    return;
  } else if (el.id === "channel") state.channel = Number(el.value);
  else if (el.id === "pan") state.offset = Number(el.value);
  else if (el.id === "model") {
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
    const el = e.target.closest("[data-action],[data-model]");
    if (el?.dataset.model) {
      state.evalId = el.dataset.model;
      state.localEval = null;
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
  api("field/hardware")
    .then((h) => {
      state.hardware = h;
      updateMachine();
      if (state.page === "setup") render();
      if (h.setup) log(h.setup);
      log(h.detail);
    })
    .catch(error);
  state.active = history.jobs.find(active);
  if (state.active) {
    render();
    await poll();
  }
}
init().catch((e) => window.StudioStartup.fail("Could not open Deer Studio.", e.message));
