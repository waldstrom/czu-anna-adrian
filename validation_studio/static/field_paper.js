"use strict";

// The model selection page does not need the 300 held-out timelines.
async function loadPaperSeries() {
  state.loadingPaper = true;
  try {
    const series = await api("field/study/paper_series.json");
    if (series.run_id !== state.study.run_id || series.sessions.length !== state.study.sessions)
      throw Error("The recording series does not match this study. Check the model files.");
    state.series = series;
  } catch (e) {
    state.paperError = e.message;
    log(e.message);
  } finally {
    state.loadingPaper = false;
    if (state.page === "paper") render();
  }
}

const shortName = (m) =>
  m.id.startsWith("posture-no-mag")
    ? "Posture · Acc only"
    : m.id.startsWith("motion-no-mag")
      ? "Motion · Acc only"
      : m.algorithm === "random_forest"
        ? "Motion · Random Forest"
        : m.name;
function scoreCell(v) {
  const shade = Math.max(0, Math.min(1, (v - 0.35) / 0.57));
  const lightness = Math.round(97 - 72 * shade);
  const background = `hsl(${Math.round(140 + 30 * shade)} 40% ${lightness}%)`;
  return `<span class="scorecell" style="background:${background};color:${lightness < 38 ? "#fff" : "#000"}" title="${pct(v)}">${(100 * v).toFixed(1)}</span>`;
}
// Keep the manuscript selection independent of exploratory sorting and filtering.
const paperPickID = "motion-6";
const paperMean = (model, metric) =>
  metric === "macro_f1"
    ? model.animal_macro_f1
    : model.animals.reduce((sum, a) => sum + a.accuracy, 0) / model.animals.length;
const paperMatches = (m) =>
  !state.paperAlgorithm || state.paperAlgorithm === "all" || m.algorithm === state.paperAlgorithm;
function paperRows(task) {
  const key = state.paperSort || "mean",
    metric = state.paperMetric || "macro_f1";
  const sortValue = (model) => {
    if (key === "mean") return paperMean(model, metric);
    if (key === "pooled") return model[metric];
    if (key === "name") return shortName(model);
    if (key === "algorithm") return model.algorithm;
    return model.animals.find((a) => a.id === key)[metric];
  };
  return state.study.models
    .filter((x) => x.classes.length === task && paperMatches(x))
    .sort((a, b) => {
      const x = sortValue(a), y = sortValue(b);
      const diff = typeof x === "string" ? x.localeCompare(y) : x - y;
      return (state.paperDescending === false ? diff : -diff) || paperMean(b, metric) - paperMean(a, metric);
    });
}

function handlePaperChange(el) {
  const selectors = { "importance-group": "importanceGroup", "importance-style": "importanceStyle", "importance-class": "importanceClass" };
  if (Object.hasOwn(selectors, el.id)) {
    state[selectors[el.id]] = el.id === "importance-class" ? Number(el.value) : el.value;
    render();
    $("#" + el.id)?.focus({ preventScroll: true });
    return true;
  }
  if (!el.id.startsWith("paper-")) return false;
  const m = currentStudy(state.paperId);
  switch (el.id) {
    case "paper-task":
      state.paperId = paperRows(Number(el.value)).find(
        (x) => x.name === m.name && x.algorithm === m.algorithm && x.mag === m.mag,
      ).id;
      break;
    case "paper-metric":
      state.paperMetric = el.value;
      break;
    case "paper-algorithm":
      state.paperAlgorithm = el.value;
      if (!paperMatches(m)) state.paperId = paperRows(m.classes.length)[0].id;
      break;
    case "paper-model":
      state.paperId = el.value;
      break;
    case "paper-session":
      state.paperSession = Number(el.value);
      break;
    default:
      return false;
  }
  render();
  $("#" + el.id).focus({ preventScroll: true });
  return true;
}

function handlePaperAction(action) {
  if (action.startsWith("paper-sort-")) {
    const key = action.slice("paper-sort-".length);
    const scroll = $(".trial-grid .scroll").scrollLeft;
    state.paperDescending = key === (state.paperSort || "mean")
      ? state.paperDescending === false
      : key !== "name" && key !== "algorithm";
    state.paperSort = key;
    render();
    $(".trial-grid .scroll").scrollLeft = scroll;
    $(`[data-action="${action}"]`).focus({ preventScroll: true });
  } else if (action === "sensor-focus") {
    $(".sensor-shap")?.scrollIntoView({ block: "start" });
    $(".sensor-shap .sensor-plot")?.focus({ preventScroll: true });
  } else if (action === "paper-reset") {
    Object.assign(state, {
      paperId: paperPickID,
      importanceGroup: "family",
      importanceStyle: "bars",
      importanceClass: 0,
      paperMetric: "macro_f1",
      paperAlgorithm: "all",
      paperSort: "mean",
      paperDescending: true,
      paperSession: 0,
      paperDetail: false,
    });
    render();
    $('[data-action="paper-reset"]').focus({ preventScroll: true });
    $(".trial-grid").scrollIntoView({ block: "start" });
  } else if (action.startsWith("paper-model-") || action.startsWith("paper-view-")) {
    const model = action.startsWith("paper-model-");
    if (model) state.paperId = action.slice("paper-model-".length);
    else state.paperSession = Number(action.slice("paper-view-".length));
    render();
    $(model ? "#study-focus" : "#record-focus")?.scrollIntoView({ block: "start" });
  } else if (action === "study-overview") {
    state.paperDetail = false;
    render();
  } else if (action === "retry-study") {
    state.paperError = null;
    render();
  } else if (action === "series-export") {
    exportSeries();
  } else return false;
  return true;
}

function studyGrid(m) {
  const metric = state.paperMetric || "macro_f1",
    algorithm = state.paperAlgorithm || "all",
    pick = currentStudy(paperPickID),
    peers = paperRows(m.classes.length),
    score = (x) => paperMean(x, metric),
    top = peers.reduce((a, b) => (score(a) >= score(b) ? a : b));
  const controls = `<div class="actions paper-filters">
    <select id="paper-task" aria-label="Class definition">${[6, 7].map((n) => option(n, n + " classes", m.classes.length)).join("")}</select>
    <select id="paper-metric" aria-label="Comparison metric">${option("macro_f1", "Macro F1", metric)}${option("accuracy", "Accuracy", metric)}</select>
    <select id="paper-algorithm" aria-label="Algorithm">${option("all", "All algorithms", algorithm)}${option("xgboost", "XGBoost", algorithm)}${option("random_forest", "Random Forest", algorithm)}</select>
    </div>`;
  const header = (key, label) => {
    const active = key === (state.paperSort || "mean");
    const descending = state.paperDescending !== false;
    const order = active ? ` aria-sort="${descending ? "descending" : "ascending"}"` : "";
    return `<th scope="col"${order}><button class="text" data-action="paper-sort-${esc(key)}" aria-label="Sort by ${esc(label)}">${esc(label)}<span aria-hidden="true">${active ? (descending ? "↓" : "↑") : "↕"}</span></button></th>`;
  };
  const rows = peers.map((x) => `<tr>
    <td><button data-action="paper-model-${x.id}" class="text" aria-pressed="${x === m}">${esc(shortName(x))}</button>${x === pick ? ' <span class="tag">Final pick</span>' : ""}</td>
    <td>${x.algorithm === "xgboost" ? '<abbr title="XGBoost">XGB</abbr>' : '<abbr title="Random Forest">RF</abbr>'}</td>
    ${m.animals.map((a) => `<td>${scoreCell(x.animals.find((f) => f.id === a.id)[metric])}</td>`).join("")}
    <td><b>${pct(score(x))}</b></td><td>${pct(x[metric])}</td>
  </tr>`).join("");
  return `<section class="panel trial-grid paper-comparison">
    <div class="row"><div><span class="smallcap">Animal holdouts</span><h2>How well did the models transfer?</h2></div>${controls}</div>
    <div class="row paper-pick">
      <div><b>Final pick · ${esc(labelFor(pick))} · XGBoost</b>
      <div>Mean macro F1 ${pct(pick.animal_macro_f1)} · Pooled macro F1 ${pct(pick.macro_f1)} · <a href="#method" data-study-id="${pick.id}">Training settings →</a></div></div>
      ${button("paper-reset", "Back to final pick", "history")}
    </div>
    <p>Each cell shows one held-out deer’s score (%). The mean gives each deer equal weight. Pooled scores combine all test seconds. Select a column heading to sort.</p>
    <div class="scroll"><table aria-label="Animal holdouts by ${metric === "macro_f1" ? "macro F1" : "accuracy"}">
      <thead><tr>${header("name", "Model")}${header("algorithm", "Algorithm")}${m.animals.map((a) => header(a.id, a.id)).join("")}${header("mean", "Mean")}${header("pooled", "Pooled")}</tr></thead>
      <tbody>${rows}</tbody>
    </table></div>
    <p class="note">${peers.length === 1 ? "The study tested one Random Forest comparator per class definition." : `Highest mean ${metric === "macro_f1" ? "macro F1" : "accuracy"} among the models shown · ${esc(shortName(top))} (${pct(score(top))}).`} ${m.classes.length === 6 ? "Fast locomotion combines Running and Trotting." : "Running and Trotting are scored separately."} Select a model name to inspect its recordings.</p>
    <div class="downloads">${m.packaged && validSensorFit(m, sensorData?.models?.[m.id]) ? button("sensor-focus", "Feature importance", "wave") : ""}${studyLink("animals.csv", "Animal scores")}${studyLink("overall.csv", "All 20 models")}${studyLink("comparisons.csv", "Paired comparisons")}</div>
  </section>`;
}
function paperTimeline(s, m) {
  const d = s.models[m.id],
    labels = state.series.classes[m.id];
  const duration = Math.max(s.seconds, ...d.timeline.map(([at, len]) => at + len));
  const pos = (t) => ((1000 * t) / duration).toFixed(3);
  // Build one path per class. Recording gaps stay blank, even on long traces.
  const strip = (field, title) => {
    const shapes = labels.map(() => "");
    for (const step of d.timeline) {
      shapes[step[field]] += `M${pos(step[0])} 0h${pos(step[1])}v25H${pos(step[0])}z`;
    }
    return `<span>${title}</span><svg viewBox="0 0 1000 25" preserveAspectRatio="none" role="img" aria-label="${title} bouts across the recording">${shapes.map((path, i) => `<path fill="${color(labels[i])}" d="${path}"><title>${esc(labels[i])}</title></path>`).join("")}</svg>`;
  };
  return `<div class="trial-time">${strip(2, "Observed")}${strip(3, "Predicted")}<span></span><div class="ticks">${Array.from({ length: 7 }, (_, i) => `<span>${new Date(localClock(s.start) + (duration * i * 1000) / 6).toISOString().slice(11, 19)}</span>`).join("")}</div></div>
   <p class="note">Grey intervals have no scored reference. Each gap or change in behaviour starts a new bout. These counts describe the scored intervals only.</p>
   ${table(
     ["Behaviour", "Observed time", "Predicted time", "Observed bouts", "Predicted bouts"],
     labels.map((k) => [
       dot(k),
       time(d.observed[k]),
       time(d.predicted[k]),
       fmt(d.observed_bouts[k]),
       fmt(d.predicted_bouts[k]),
     ]),
   )}`;
}
function paperExplorer(m) {
  const sessions = state.series.sessions;
  const s = sessions[state.paperSession],
    d = s.models[m.id];
  const modelOptions = state.study.models
    .filter(paperMatches)
    .map((x) => option(x.id, shortName(x) + " · " + x.classes.length + " classes", m.id))
    .join("");
  const recorded = sessions
    .map((r, i) => option(i, r.animal + " · " + r.id + " · " + r.start.slice(0, 10), state.paperSession))
    .join("");
  const legend = state.series.classes[m.id];
  return `<section class="panel" id="study-focus">
    <div class="row"><div><span class="smallcap">All ${sessions.length} recordings</span><h2>Where did the predictions change?</h2></div>
    <select id="paper-model" aria-label="Study model">${modelOptions}</select></div>
    <p>Each bar shows the observed time budget within one file. Only complete, consistently labelled seconds are scored. Files belonging to the same deer share a fold.</p>
    <div class="legend">${legend.map((label) => `<span>${dot(label)}</span>`).join("")}</div>
    <div class="record-list">${table(
      ["Recording", "Deer", "Rate", "Sensor rows", "Test seconds", "Observed share", "OA", "Macro F1"],
      sessions.map((r, i) => {
        const a = r.models[m.id];
        const bar = legend
          .map(
            (k) =>
              `<i title="${esc(k)} · ${fmt(a.observed[k])} s" style="background:${color(k)};flex:${a.observed[k]}"></i>`,
          )
          .join("");
        return [
          `<button class="text" data-action="paper-view-${i}" aria-pressed="${i === state.paperSession}">${esc(r.id)}</button>`,
          esc(r.animal),
          `${fmt(r.rate_hz)} Hz`,
          fmt(r.rows),
          fmt(r.windows),
          `<div class="stack">${bar}</div>`,
          pct(a.accuracy),
          pct(a.macro_f1),
        ];
      }),
    )}</div>
      <p class="note">File and animal macro F1 use classes present in that reference. Rare classes and short excerpts can change a score substantially.</p>
      <div class="downloads">${studyLink("paper_series.csv", "300 recording summaries")}${studyLink("paper_series.json", "All timelines · JSON")}${button("eval-" + m.id, "Evaluate this model", "chart")}</div>
  </section>
  <section class="panel paper" id="record-focus">
    <div class="row"><div><span class="smallcap">Fold ${s.fold} · ${esc(s.animal)} held out</span><h2>Observed and predicted bouts</h2></div>
      <select id="paper-session" aria-label="Study recording">${recorded}</select></div>
    <p>${esc(shortName(m))} · ${legend.length} classes · ${time(s.seconds)} recorded on ${esc(s.start.slice(0, 10))} at ${fmt(s.rate_hz)} Hz</p>
    ${metrics([
      ["Test seconds", fmt(s.windows), "of " + fmt(s.rows) + " sensor rows"],
      ["Accuracy", pct(d.accuracy), "Selected recording"],
      ["Macro F1", pct(d.macro_f1), "Selected recording"],
      ["Pooled macro F1", pct(m.macro_f1), "All seven deer"],
    ])}
    ${paperTimeline(s, m)}
    <div class="downloads">${studyLink(s.id + ".txt", "Original TXT")}${button("series-export", "Export this timeline", "down")}${button("eval-" + m.id, "PR curves & importance", "chart")}</div>
  </section>`;
}
function exportSeries() {
  const s = state.series.sessions[state.paperSession],
    m = currentStudy(state.paperId),
    labels = state.series.classes[m.id];
  const table = ["recording,animal,fold,model,elapsed_seconds,duration_seconds,observed,predicted"];
  for (const [start, len, obs, pred] of s.models[m.id].timeline) {
    table.push([s.id, s.animal, s.fold, m.id, start, len, labels[obs], labels[pred]].join(","));
  }
  downloadLocal(`${s.id}_${m.id}_timeline.csv`, table.join("\r\n") + "\r\n", "text/csv");
}
function paper() {
  if (state.paperDetail) return studyEvaluation();
  const study = state.study,
    m = currentStudy(state.paperId),
    p = state.preview;
  if (!state.series && !state.loadingPaper && !state.paperError) loadPaperSeries();
  return `<div class="row intro"><h2>Red deer behaviour · Full cross-validation</h2><div class="actions"><span class="tag">Completed · ${time(Math.round(study.elapsed_seconds))}</span>${button("study-files", "Study files", "folder", "primary")}</div></div>
   ${metrics([
     ["Recordings", fmt(study.sessions), fmt(study.rows) + " sensor samples"],
     ["Individual deer", study.animals, "Each held out once"],
     ["Models & tasks", study.models.length, fmt(study.folds) + " outer folds"],
     ["Scored seconds", fmt(study.windows), time(study.windows) + " per model"],
   ])}
   ${studyGrid(m)}
   ${sensorChart(m)}
   <section class="panel paper-method">
     <div><span class="smallcap">Study design</span><h2>What was tested?</h2>
     <p>Ten approaches each predicted six and seven behaviours. XGBoost models used local features, longer context, motion, posture or gait. The study also tested shorter context, removing magnetometry and a Random Forest comparator.</p>
     <p>All recordings from one deer stayed together. The remaining deer provided ${study.inner_splits} grouped inner folds for ${study.trials} tuning trials per outer fit. Unlabelled samples supplied context only.</p></div>
     <div><span class="smallcap">Interpretation</span><h2>What can we conclude?</h2>
     <p>In six-class Motion, Foraging reached 91.4% F1 and Vigilance 51.0%. With separate gaits, only 251 seconds represented Running and its F1 fell to 24.5%.</p>
     <p>None of the ten planned comparisons reached the Holm-adjusted 5% threshold. Seven animals give limited evidence for ranking models or transferring results to other sites.</p></div>
   </section>
   ${state.series ? paperExplorer(m) : `<section class="panel">${state.paperError ? esc(state.paperError) + button("retry-study", "Retry") : "Loading held-out recording timelines…"}</section>`}
   <section class="panel">
     <div class="row"><h2>Sampling sensitivity</h2>${studyLink("sampling.csv", "Sampling results")}</div>
     <p>The 15 recordings averaged 10.388 Hz. Retaining their measured times reproduced every held-out prediction for the four packaged variants. Forcing a 10 Hz grid changed 2.3–2.5% of decisions.</p>
     <small>FULL run · ${esc(study.run_id)} · four Tesla V100 GPUs</small>
     <div class="downloads">${studyLink("timings.csv", "Run times")}${studyLink("provenance.json", "Provenance")}${studyLink("classes.csv", "Class scores")}</div>
   </section>
   <section class="panel paper">
    <div class="row"><div><span class="smallcap">Worked example · DT1</span><h2>${esc(p.audit.name)}</h2></div>
      <div class="actions">${studyLink(p.audit.name, "Download TXT")}${button("sample", "Try in Inference", "arrow", "primary")}</div></div>
    <p>On this recording, six-class Motion reached 42.93% accuracy and 62.84% macro F1 over 2,376 held-out seconds. It confused Vigilance with Resting for 1,008 seconds. The deployment fit in Inference includes DT1 in training and can give different predictions.</p>
    <img class="paper-chart" src="/api/field/study/paper_example.png" alt="Recorded acceleration, annotations and held-out six-class Motion predictions for the DT1 example">
    ${studyLink("paper_example.csv", "Example predictions & probabilities")}
   </section>`;
}

async function studySources() {
  if (state.importing || state.active) throw Error("Finish the active job before opening a new selection.");
  const inventory = await api("field/study/recordings.json");
  if (inventory.run_id !== state.study.run_id || inventory.sessions !== state.study.sessions)
    throw Error("The included TXT inventory does not match the published study. Check the project files.");
  const groups = Object.entries(inventory.animals);
  dialog(
    "Original study recordings",
    `
    <p>Download any original TXT or select whole animals to prepare them locally. Studio checks the file hashes and applies the study event codes.</p>
    <div class="row archive-toggle"><label class="check"><input type="checkbox" checked id="all-study">All deer</label><small id="study-count" role="status"></small></div>
    <div class="archive-list">${groups
      .map(
        ([animal, group]) => `<div>
      <label class="check"><input type="checkbox" data-study-animal value="${esc(animal)}" checked>${esc(animal)}</label>
      <div>${group.recordings.map((r) => studyLink(r.id + ".txt", r.id + ".txt")).join("")}</div>
      <small>${fmt(group.rows)} rows</small>
    </div>`,
      )
      .join("")}</div>
    <div class="downloads">${studyLink("recordings.json", "File inventory")}${studyLink("archive.json", "SHA-256")}${studyLink("explanation_revision_data.xlsx", "Event codes")}</div>
    <p class="note">Preparation replaces the current selection. Saved runs stay available. Training uses local settings. To repeat the nested study, use <a href="/overnight.html">Validation Studio</a> and the protocol in <code>docs/full-cv.md</code>.</p>
    <div class="actions"><button id="study-inference">${icon("wave")}Open in Inference</button>
    <button class="primary" id="study-training">${icon("layers")}Prepare for Training</button></div>`,
  );
  const checks = $$("[data-study-animal]"),
    all = $("#all-study");
  const entries = () =>
    checks.filter((el) => el.checked).flatMap((el) => inventory.animals[el.value].recordings);
  function selection() {
    const selected = entries();
    const n = checks.filter((el) => el.checked).length;
    $("#study-count").textContent =
      `${n} deer · ${selected.length} ${selected.length === 1 ? "file" : "files"} · ${sizeText(selected.reduce((total, r) => total + r.bytes, 0))}`;
    all.indeterminate = n > 0 && n < groups.length;
    all.checked = n === groups.length;
    $("#study-training").disabled = $("#study-inference").disabled = !n;
  }
  all.onchange = () => {
    for (const el of checks) el.checked = all.checked;
    selection();
  };
  for (const el of checks) el.onchange = selection;
  selection();
  for (const target of ["inference", "training"]) {
    $("#study-" + target).onclick = () => {
      const queue = entries().map((r) => ({ name: r.id + ".txt", size: r.bytes, studyId: r.id }));
      if (queue.length)
        prepareQueue({ files: queue, allowed: queue }, new URLSearchParams(), target).catch(error);
    };
  }
}

// Each packaged fit has its own read-only training record, separate from local job settings.
const studyTrainingRecords = new Map();
async function loadStudyTraining(model) {
  const id = model.id;
  studyTrainingRecords.set(id, { loading: true });
  try {
    const fit = await api("field/models/" + id);
    if (
      fit.id !== id ||
      fit.input_sha256 !== state.study.input_sha256 ||
      fit.training_windows !== state.study.windows ||
      fit.config.features.include_magnetometer !== model.mag ||
      fit.classes.join("|") !== model.classes.map((c) => c.label).join("|") ||
      !fit.feature_names?.length ||
      !fit.selected_params
    )
      throw Error("The training record and study results differ. Restore the matching release.");
    studyTrainingRecords.set(id, { fit });
  } catch (e) {
    studyTrainingRecords.set(id, { error: e.message });
    log(e.message);
  } finally {
    if (state.page === "method" && state.studyModel === id) render();
  }
}

function studyTraining() {
  const study = state.study,
    models = study.models.filter((m) => m.packaged),
    m = models.find((m) => m.id === state.studyModel) || models[0];
  if (!studyTrainingRecords.has(m.id)) loadStudyTraining(m);
  const record = studyTrainingRecords.get(m.id);
  const picker = `<section class="panel trial-grid">
    <div class="row"><h2>Pre-trained XGBoost <span class="tag">Read only</span></h2>
      <select id="study-model" aria-label="Pre-trained model">${models.map((x) => option(x.id, labelFor(x), m.id)).join("")}</select></div>
    <div class="downloads"><a href="#inference" class="download">${icon("wave")}Apply this model</a>
      ${button("eval-" + m.id, "View evaluation", "chart")}
      <a href="#paper" class="download">${icon("book")}Compare all ${study.models.length} candidates</a></div>
  </section>`;
  if (record.loading) return picker + '<p role="status">Loading the training record…</p>';
  if (record.error) return picker + `<p class="error" role="alert">${esc(record.error)} Reload to retry.</p>`;
  const { fit } = record,
    f = fit.config.features,
    p = fit.selected_params;
  return `${picker}${metrics([
    ["Study animals", fmt(study.animals), fmt(study.sessions) + " recordings"],
    ["Sensor samples", fmt(study.rows), fmt(f.target_hz) + " Hz reference"],
    ["Labelled seconds", fmt(fit.training_windows), "Used in the final fit"],
    ["Predictors", fmt(fit.feature_names.length), m.mag ? "Acc + Mag" : "Acc only"],
  ])}
  <section class="panel paper-method">
    <div><span class="smallcap">Training data</span><h2>What did the model learn?</h2>
      <p>${m.mag ? "Motion uses three accelerometer and three magnetometer axes." : "Relative posture uses three accelerometer axes alone."} The model uses VeDBA derived from acceleration and up to 30 seconds of centred signal context.</p>
      <p>Each target covers one complete second with a single observed behaviour. Unlabelled samples provide context only. ${fit.config.label_pooling === "locomotion" ? "Fast locomotion combines Running and Trotting." : "Running and Trotting are separate classes."}</p>
      <div class="legend">${fit.classes.map((label) => `<span>${dot(label)}</span>`).join("")}</div>
    </div>
    <div><span class="smallcap">Nested cross-validation</span><h2>How was it tested?</h2>
      <p>Each deer and all its recordings were held out once. In each outer fold, ${study.trials} trials used ${study.inner_splits} inner folds grouped by training animal to optimise macro F1. The study used no stratified random split.</p>
      <p>The evaluation combines predictions for held-out deer. The model you apply was tuned again and fitted on all ${study.animals} deer.</p>
    </div>
  </section>
  <section class="panel"><h2>Final XGBoost settings</h2>
    <p>${fmt(p.n_estimators)} boosting rounds · maximum depth ${fmt(p.max_depth)} · learning rate ${Number(p.learning_rate).toPrecision(5)}</p>
    <details><summary>All fitted hyperparameters</summary>
      ${table(["Parameter", "Selected value"], Object.entries(p).map(([key, value]) => [esc(key), esc(value)]))}
    </details>
    <div class="downloads"><a class="download" href="/api/field/models/${esc(m.id)}" download="${esc(m.id)}.json">${icon("down")}Training settings &amp; predictors</a>
      ${studyLink("provenance.json", "Study provenance")}</div>
  </section>`;
}

// This separate asset describes the all-deer fits. The held-out importance
// table contains macro-F1 drops and cannot recover class-specific SHAP values.
let sensorData, sensorLoading = false, sensorError;
async function loadSensorData() {
  sensorLoading = true;
  try {
    const data = await api("field/study/sensor_shap.json");
    if (data.run_id !== state.study.run_id || data.input_sha256 !== state.study.input_sha256 ||
        data.families.join("|") !== "Accelerometer|Magnetometer|VeDBA" ||
        data.animals !== state.study.animals || !data.per_animal || data.windows !== data.animals * data.per_animal)
      throw Error("Feature attributions do not match the study. Restore the matching report.");
    sensorData = data;
  } catch (e) {
    sensorError = e.message;
    log(e.message);
  } finally {
    sensorLoading = false;
    if (state.page === "paper") render();
  }
}

// Colours use the group identity so hiding magnetic features never recolours other families.
const importanceGroups = { family: "Feature families", block: "Feature blocks", scale: "Time scales", sensor: "Sensors" };
const groupHeading = () => ({ family: "Feature family", block: "Feature block", scale: "Time scale", sensor: "Sensor" })[state.importanceGroup || "family"];
const importancePalette = {
  "Acceleration axes": "#2166ac", "Magnetic axes": "#da6b16", "Local VeDBA": "#247852",
  "Acceleration context": "#80bee5", "Magnetic context": "#ffb65c", "VeDBA context": "#8bd1a8",
  "Cross-scale contrasts": "#8867ae", "Magnitude variation": "#25465a",
  "Dynamic acceleration": "#cf5863", Jerk: "#efca54", "Orientation changes": "#118886",
  Periodicity: "#c0aad7", "Relative posture": "#a13c6b",
  "Local statistics": "#2166ac", "Temporal context": "#f1a24f", Motion: "#168275",
  Accelerometer: "#1f77b4", Magnetometer: "#ff7f0e", VeDBA: "#2ca02c",
  local_1s: "#2166ac", ctx_3s: "#f9bc69", ctx_10s: "#da6b16", ctx_30s: "#984112",
  ctx_3s_minus_10s: "#c0aad7", ctx_3s_minus_30s: "#7653a5",
  motion_1s: "#85d0bc", motion_3s: "#118886", motion_10s: "#205560",
  posture_3s: "#e88596", posture_10s: "#993358",
};
function groupLabel(name) {
  return name.replace(/^local_/, "Local ").replace(/^ctx_/, "Context ").replace(/^motion_/, "Motion ")
    .replace(/^posture_/, "Posture ").replace("_minus_", " minus ").replace(/(\d+)s/g, "$1 s");
}
function importanceView(fit, group = state.importanceGroup || "family") {
  if (group === "sensor") return { names: sensorData.families, feature_counts: fit.feature_counts, classes: fit.classes };
  return fit.views?.[group];
}
function validSensorFit(model, fit) {
  if (!model || !fit?.predictors?.length || !sensorData || (fit.feature_counts?.[1] > 0) !== model.mag)
    return false;
  const view = importanceView(fit), n = view?.names?.length;
  if (!n || view.feature_counts?.length !== n || view.classes?.length !== model.classes.length ||
      view.feature_counts.reduce((a,b) => a + b, 0) !== fit.predictors.length ||
      !view.feature_counts.every((count) => Number.isInteger(count) && count >= 0)) return false;
  return view.classes.every((row, i) =>
    row.label === model.classes[i].label && row.mean_abs?.length === n &&
    row.mean_abs.every((v, j) => Number.isFinite(v) && v >= 0 && (view.feature_counts[j] || v === 0)) &&
    Number.isFinite(row.total) && Math.abs(row.total - fit.classes[i].total) < 1e-6 &&
    Math.abs(row.mean_abs.reduce((a, b) => a + b, 0) - row.total) < 1e-6 &&
    (row.total === 0 ? row.percent === null :
      row.percent?.length === n && row.percent.every((v, j) =>
        Number.isFinite(v) && v >= 0 && Math.abs(v - 100 * row.mean_abs[j] / row.total) < 1e-4))
  );
}
function groupKeys(view) {
  return view.names.flatMap((name, i) => view.feature_counts[i] ?
    [{ i, label: groupLabel(name), ink: importancePalette[name] || "#567", count: view.feature_counts[i] }] : []);
}
function contrastInk(hex) {
  const rgb = hex.slice(1).match(/../g).map(x => parseInt(x, 16) / 255)
    .map(x => x <= 0.04045 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4);
  return .2126 * rgb[0] + .7152 * rgb[1] + .0722 * rgb[2] > .179 ? "#080f16" : "#fff";
}
function behaviourLabel(label, x, y, size = 14) {
  const words = label.split(" ").map((word, i) =>
    `<tspan x="${x}" y="${y + i * (size + 2)}">${esc(word)}</tspan>`).join("");
  return `<text font-size="${size}">${words}</text>`;
}
function importanceBars(view, keys) {
  const compact = keys.length <= 4;
  const right = compact ? 869 : 644, left = 75, top = compact ? 111 : 88, bottom = 449;
  const pitch = (right - left) / view.classes.length, width = pitch * .72;
  const heights = (p) => (bottom - top) * p / 100;
  const bars = view.classes.map((row, j) => {
    const x = left + (j + .5) * pitch;
    let y = bottom;
    const segments = row.percent ? keys.map(({ label, i, ink }) => {
      const share = row.percent[i], h = heights(share);
      y -= h;
      if (!share) return "";
      return `<g><title>${esc(row.label)} · ${esc(label)} · ${share.toFixed(2)}%</title>
        <rect x="${x - width / 2}" y="${y}" width="${width}" height="${h}" fill="${ink}"/>
        ${h >= 16 ? `<text x="${x}" y="${y + h / 2 + 4.5}" font-weight="bold" font-size="${compact ? 15 : 13}" fill="${contrastInk(ink)}">${share.toFixed(1)}%</text>` : ""}</g>`;
    }).join("") : `<text x="${x}" y="270">N/A</text>`;
    return segments + behaviourLabel(row.label, x, 472, compact ? 16 : 14);
  }).join("");
  // In a long key the first (bottom) stack is the bottom legend entry.
  const legend = keys.map(({ label, count, ink }, j) => {
    const x = compact ? 450 + (j - (keys.length - 1) / 2) * 201 - (label.length * 3.85 + 10) : 668;
    const y = compact ? 81 : 429 - j * Math.min(30, 312 / (keys.length - 1));
    return `<rect x="${x}" y="${y - 8}" width="14" height="14" fill="${ink}"/>
      <text text-anchor="start" x="${x + 21}" y="${y + 4}">${esc(label)}</text>
      ${compact ? "" : `<text x="883" y="${y + 4}" fill="#485d65" text-anchor="end">${count}</text>`}`;
  }).join("");
  return `<g font-size="${compact ? 15 : 14}">${legend}</g>
    ${compact ? "" : `<g font-size="13" font-weight="bold"><text x="668" y="90" text-anchor="start">${groupHeading()}</text><text x="883" y="90" text-anchor="end">Features</text></g>`}
    ${[0, 20, 40, 60, 80, 100].map(t =>
      `<path d="M${left} ${bottom - heights(t)}H${right}" stroke="#d4dddf"/>
       <text text-anchor="end" x="${left - 11}" y="${bottom + 5 - heights(t)}">${t}</text>`).join("")}
    <text transform="translate(21 275) rotate(-90)">Relative feature importance (%)</text>
    ${bars}<path d="M${left} ${top}V${bottom}H${right}" stroke="#233" fill="none"/>
    <text x="${(right + left) / 2}" y="518">Behaviour class</text>`;
}
function importanceMatrix(view, keys) {
  const left = 246, dx = 636 / view.classes.length, dy = Math.min(58, 363 / keys.length);
  const top = 123 + (363 - dy * keys.length) / 2;
  const labels = view.classes.map((row, j) =>
    behaviourLabel(row.label, left + (j + .5) * dx, top - (row.label.includes(" ") ? 28 : 12))).join("");
  const cells = keys.map(({ i, label, count }, index) => {
    const y = top + index * dy, cy = y + dy / 2 + 5;
    return `<text x="17" y="${cy}" text-anchor="start">${esc(label)}</text>
      <text x="232" y="${cy}" text-anchor="end" fill="#506871">${count}</text>` +
      view.classes.map((row, j) => {
        const v = row.percent?.[i], x = left + j * dx;
        const value = v == null ? "N/A" : v > 0 && v < .005 ? "&lt;0.01" : v.toFixed(2);
        // Fixed linear colour scale within the view. Use a smaller upper bound for detailed groupings.
        const limit = keys.length > 4 ? 50 : 100;
        const f = Math.min(1, (v || 0) / limit);
        const ink = "#" + [242,248,248].map((a,k) =>
          Math.round(a + f * ([10,80,93][k] - a)).toString(16).padStart(2, "0")).join("");
        return `<g><title>${esc(row.label)} · ${esc(label)} · ${value}%</title>
          <rect x="${x}" y="${y}" width="${dx-2}" height="${dy-2}" fill="${ink}"/>
          <text x="${x+dx/2-1}" y="${cy-1}" fill="${contrastInk(ink)}">${value}</text></g>`;
      }).join("");
  }).join("");
  return `<g font-size="15"><text x="17" y="${top-12}" font-weight="bold" text-anchor="start">${groupHeading()}</text>
    <text x="232" y="${top-12}" font-weight="bold" text-anchor="end">Features</text>${labels}${cells}</g>
    <text x="450" y="516" font-size="14" fill="#43555d">Relative importance (%) · Each column totals 100% before rounding</text>`;
}
function sensorSvg(model, fit) {
  const view = importanceView(fit), keys = groupKeys(view);
  const title = {
    family: "Feature importance by behaviour class",
    scale: "Feature importance by time scale",
    block: "Feature importance by extraction block",
    sensor: "Sensor-wise feature importance by behaviour class",
  }[state.importanceGroup || "family"];
  const subtitle = esc(labelFor(model)) + " · Fit on all " + sensorData.animals + " deer · TreeSHAP · " + fmt(sensorData.windows) + " sampled seconds";
  const matrix = state.importanceStyle === "matrix";
  return `<svg xmlns="http://www.w3.org/2000/svg" width="900" height="532" viewBox="0 0 900 532" role="img"
    aria-label="${title} for ${esc(labelFor(model))}" font-family="Arial, Helvetica, sans-serif" text-anchor="middle" fill="#182c34" font-size="16">
    <title>${title}</title>
    <desc>Relative feature importance for each XGBoost output in the all-deer fit. Each column sums to 100% using mean absolute TreeSHAP values, excluding the bias. VeDBA is derived from acceleration.</desc>
    <rect width="900" height="532" fill="#fff"/>
    <text x="450" y="31" font-size="23" font-weight="bold">${title}</text>
    <text x="450" y="56" fill="#455a63">${subtitle}</text>
    ${matrix ? importanceMatrix(view, keys) : importanceBars(view, keys)}
  </svg>`;
}

function compactSensorChart(view, keys) {
  const ix = Math.min(state.importanceClass || 0, view.classes.length - 1);
  const row = view.classes[ix];
  const values = keys.map(({ i, label, count, ink }) => {
    const value = row.percent?.[i];
    return `<li><span><i class="dot" style="background:${ink}"></i>${esc(label)} (${count})</span>
      <b>${value == null ? "N/A" : value.toFixed(2) + "%"}</b></li>`;
  }).join("");
  const bar = row.percent ? keys.map(({ ink, i }) =>
    `<i style="background:${ink};flex:${row.percent[i]}"></i>`).join("") : "";
  return `<div class="sensor-compact"><label>Behaviour class<select id="importance-class">
    ${view.classes.map((c, j) => option(j, c.label, ix)).join("")}</select></label>
    <div class="stack" aria-hidden="true">${bar}</div><ul>${values}</ul></div>`;
}

function sensorChart(model) {
  if (!model.packaged)
    return '<p class="note">Class-specific feature importance is available for the four saved XGBoost fits. Choose Motion with both sensors or Relative posture with acceleration only.</p>';
  if (!sensorData) {
    if (sensorError) return `<p role="alert" class="note">Feature importance unavailable. ${esc(sensorError)}</p>`;
    if (!sensorLoading) loadSensorData();
    return '<p role="status">Loading feature importance by behaviour…</p>';
  }
  const fit = sensorData.models?.[model.id];
  if (!validSensorFit(model, fit)) return '<p class="note">No matching feature report. Restore the current sensor_shap.json file.</p>';
  const group = state.importanceGroup || "family", view = importanceView(fit), keys = groupKeys(view);
  const note = {
    family: "The families separate one-second summaries, longer context and motion descriptors. Differences between time scales form their own family.",
    block: "Blocks show which stage of feature extraction produced each predictor. The context block includes differences between time scales.",
    scale: "Each predictor belongs to one window or one pair of windows. A contrast subtracts the longer window from the three-second window.",
    sensor: "The accelerometer group includes orientation and posture. VeDBA is derived from acceleration and shown separately.",
  }[group];
  const entries = keys.map(({ i, label, count, ink }) => [
    `<i class="dot" style="background:${ink}"></i> ${esc(label)}`, count,
    ...view.classes.map((row) => row.percent ? row.percent[i].toFixed(2) + "%" : "N/A"),
  ]);
  return `<section class="panel sensor-shap${state.importanceStyle === "matrix" ? " matrix" : ""}" data-fit="${esc(model.id)}">
    <div class="row"><div><span class="smallcap">Final fit · TreeSHAP</span>
      <h2>Feature importance by behaviour</h2></div>
      <div class="actions">
        <select id="importance-group" aria-label="Group predictors by">
          ${Object.entries(importanceGroups).map(([key, name]) => option(key, name, group)).join("")}
        </select>
        <select id="importance-style" aria-label="Chart format">
          ${option("bars", "Stacked bars", state.importanceStyle || "bars")}${option("matrix", "Heatmap", state.importanceStyle)}
        </select>
      </div>
    </div>
    <p><b>${fit.predictors.length} predictors · ${keys.length} groups.</b> ${note}</p>
    <div class="sensor-plot" role="region" aria-label="Feature contribution chart" tabindex="0">${sensorSvg(model, fit)}</div>
    ${compactSensorChart(view, keys)}
    <div class="downloads">${button("sensor-svg", "Figure SVG", "down")}${button("sensor-png", "Figure PNG", "down")}
      ${button("sensor-csv", "Group values CSV", "down")}${button("predictor-csv", "Predictors CSV", "down")}</div>
    <p class="note">Each class totals 100% before rounding. This explains ${esc(labelFor(model))} fitted on all ${sensorData.animals} deer. See the animal holdouts for performance on unseen deer.</p>
    <details><summary>Values and calculation</summary>
      ${table([groupHeading(), "Features", ...view.classes.map(c => esc(c.label))], entries)}
      <p>For each class score we used the same ${fmt(sensorData.windows)} labelled seconds, ${fmt(sensorData.per_animal)} per deer.
      We averaged absolute TreeSHAP values on the raw score scale, excluded the bias and summed by group. Each sum is divided by the total for that class. Each predictor appears once per view.</p>
      <p>Correlations and feature counts affect the shares. Use the paired comparisons to assess the effect of removing magnetometry. The predictor CSV includes the group assignments and individual contributions.</p>
      <div class="downloads">${studyLink("sensor_shap.json", "All fits and sampled seconds")}</div>
    </details>
  </section>`;
}

async function exportSensorPng(svg, name) {
  const img = new Image();
  img.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(svg);
  await img.decode();
  const canvas = document.createElement("canvas");
  canvas.width = 3600;
  canvas.height = 2128;
  canvas.getContext("2d").drawImage(img, 0, 0, canvas.width, canvas.height);
  const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
  if (!blob) throw Error("PNG export failed. Try the SVG figure.");
  downloadLocal(name + ".png", blob, "image/png");
}

function handleSensorDownload(action) {
  if (!["sensor-svg", "sensor-png", "sensor-csv", "predictor-csv"].includes(action)) return false;
  const id = $(".sensor-shap")?.dataset.fit;
  const model = currentStudy(id), fit = sensorData?.models?.[id];
  if (!validSensorFit(model, fit)) throw Error("Choose a packaged study model first.");
  const group = state.importanceGroup || "family";
  const view = importanceView(fit), name = id + "-" + group + "-shap";
  if (action === "sensor-csv" || action === "predictor-csv") {
    const individual = action === "predictor-csv";
    const columns = ["model", "fit", "behaviour",
      ...(individual ? ["predictor", "family", "block", "scale", "sensor", "mean_abs_shap"] :
        [group, "features", "mean_abs_shap_sum"]),
      "total_mean_abs_shap", "percent", "windows", "windows_per_deer", "seed", "model_sha256", "sample_sha256"];
    const rows = view.classes.flatMap((row, j) => {
      const entries = individual ? fit.predictors.map(p => [
        p.name, p.family, p.block, p.scale, p.sensor, p.mean_abs[j], fit.classes[j].total,
        fit.classes[j].total ? 100 * p.mean_abs[j] / fit.classes[j].total : "",
      ]) : view.names.map((groupName, i) => [
        groupName, view.feature_counts[i], row.mean_abs[i], row.total, row.percent?.[i] ?? "",
      ]);
      return entries.map(entry => [id, "all_deer", row.label, ...entry, sensorData.windows,
        sensorData.per_animal, sensorData.seed, fit.sha256, sensorData.sample_sha256]);
    });
    const csv = [columns, ...rows].map(row => row.join(",")).join("\r\n") + "\r\n";
    downloadLocal((individual ? id + "-predictors" : name) + ".csv", csv, "text/csv");
  } else {
    const svg = sensorSvg(model, fit);
    const file = name + (state.importanceStyle === "matrix" ? "-heatmap" : "");
    if (action === "sensor-svg") downloadLocal(file + ".svg", svg, "image/svg+xml");
    else exportSensorPng(svg, file).catch(error);
  }
  return true;
}
