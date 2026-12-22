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
// Keep the study model independent of exploratory sorting and filtering.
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
    <div class="row"><div><span class="smallcap">Animal holdouts</span><h2>How well did the models transfer?${fieldHelp("compare", "model comparison")}</h2></div>${controls}</div>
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
    <div class="downloads">${m.packaged && validSensorFit(m, sensorData?.models?.[m.id]) ? button("sensor-focus", "Sensor importance", "wave") : ""}${studyLink("animals.csv", "Animal scores")}${studyLink("overall.csv", "All 20 models")}${studyLink("comparisons.csv", "Paired comparisons")}</div>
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
    <div class="row"><div><span class="smallcap">All ${sessions.length} recordings</span><h2>Where did the predictions change?${fieldHelp("series", "Where did the predictions change?")}</h2></div>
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
    <div class="row"><div><span class="smallcap">Fold ${s.fold} · ${esc(s.animal)} held out</span><h2>Observed and predicted bouts${fieldHelp("series", "Observed and predicted bouts")}</h2></div>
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
  return `<div class="row intro"><h2>Red deer behaviour · Full cross-validation${fieldHelp("study", "Red deer behaviour")}</h2><div class="actions"><span class="tag">Completed · ${time(Math.round(study.elapsed_seconds))}</span>${button("study-files", "Study files", "folder", "primary")}</div></div>
   ${metrics([
     ["Recordings", fmt(study.sessions), fmt(study.rows) + " sensor samples"],
     ["Individual deer", study.animals, "Each held out once"],
     ["Models & tasks", study.models.length, fmt(study.folds) + " outer folds"],
     ["Scored seconds", fmt(study.windows), time(study.windows) + " per model"],
   ])}
   ${studyGrid(m)}
   ${sensorChart(m)}
   <section class="panel paper-method">
     <div><span class="smallcap">Study design</span><h2>What was tested?${fieldHelp("validation", "What was tested?")}</h2>
     <p>Ten approaches each predicted six and seven behaviours. XGBoost models used local features, longer context, motion, posture or gait. The study also tested shorter context, removing magnetometry and a Random Forest comparator.</p>
     <p>All recordings from one deer stayed together. The remaining deer provided ${study.inner_splits} grouped inner folds for ${study.trials} tuning trials per outer fit. Unlabelled samples supplied context only.</p></div>
     <div><span class="smallcap">Interpretation</span><h2>What can we conclude?${fieldHelp("animals", "What can we conclude?")}</h2>
     <p>In six-class Motion, Foraging reached 91.4% F1 and Vigilance 51.0%. With separate gaits, only 251 seconds represented Running and its F1 fell to 24.5%.</p>
     <p>None of the ten planned comparisons reached the Holm-adjusted 5% threshold. Seven animals give limited evidence for ranking models or transferring results to other sites.</p></div>
   </section>
   ${state.series ? paperExplorer(m) : `<section class="panel">${state.paperError ? esc(state.paperError) + button("retry-study", "Retry") : "Loading held-out recording timelines…"}</section>`}
   <section class="panel">
     <div class="row"><h2>Sampling sensitivity${fieldHelp("sampling", "Sampling sensitivity")}</h2>${studyLink("sampling.csv", "Sampling results")}</div>
     <p>The 15 recordings averaged 10.388 Hz. Retaining their measured times reproduced every held-out prediction for the four packaged variants. Forcing a 10 Hz grid changed 2.3–2.5% of decisions.</p>
     <small>FULL run · ${esc(study.run_id)} · four Tesla V100 GPUs</small>
     <div class="downloads">${studyLink("timings.csv", "Run times")}${studyLink("provenance.json", "Provenance")}${studyLink("classes.csv", "Class scores")}</div>
   </section>
   <section class="panel paper">
    <div class="row"><div><span class="smallcap">Worked example · DT1</span><h2>${esc(p.audit.name)}${fieldHelp("sample", "the example recording")}</h2></div>
      <div class="actions">${studyLink(p.audit.name, "Download TXT")}${button("sample", "Try in Inference", "arrow", "primary")}</div></div>
    <p>On this recording, six-class Motion reached 42.93% accuracy and 62.84% macro F1 over 2,376 held-out seconds. It confused Vigilance with Resting for 1,008 seconds. The deployment fit in Inference includes DT1 in training and can give different predictions.</p>
    <img class="paper-chart" src="/api/field/study/paper_example.png" alt="Recorded acceleration, annotations and held-out six-class Motion predictions for the DT1 example">
    ${studyLink("paper_example.csv", "Example predictions & probabilities")}
   </section>
   <section class="panel">
     <h2>Cite this work${fieldHelp("citation", "citation and use")}</h2>
     <p><b>Machine-Learning Classification of Red Deer Behaviour Using Multisensor Biologging: An XGBoost Approach</b></p>
     <p>Anna Pilská, Miloš Ježek, Astrid Olejarz, Václav Silovský, Mark Holton, Rory Wilson, Luděk Bartoš, Jitka Bartošová and Adrian F. Meyer. Manuscript in preparation (2026).</p>
     <p>Scientific use of the software, models and bundled datasets is free and unlimited. Commercial use, including commercial SaaS, is reserved to Adrian F. Meyer and Anna Pilská. Anyone else needs written permission from both.</p>
     <div class="downloads">${studyLink("CITATION.cff", "Citation & affiliations")}${studyLink("LICENSE", "License terms")}</div>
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
    <p class="note">These recordings and annotations are free for unlimited scientific use, including outside Deer Studio. Commercial use requires a separate license from Adrian F. Meyer and Anna Pilská.</p>
    <div class="downloads">${studyLink("LICENSE", "License terms")}${studyLink("recordings.json", "File inventory")}${studyLink("archive.json", "SHA-256")}${studyLink("explanation_revision_data.xlsx", "Event codes")}</div>
    <p class="note">Preparation replaces the current selection. Saved runs stay available. Training uses local settings. The original nested cross-validation results are available in Paper Example.</p>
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
    <div class="row"><h2>Pre-trained XGBoost <span class="tag">Read only</span>${fieldHelp("pretrained", "Pre-trained XGBoost")}</h2>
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
    <div><span class="smallcap">Training data</span><h2>What did the model learn?${fieldHelp("predictors", "What did the model learn?")}</h2>
      <p>${m.mag ? "Motion uses three accelerometer and three magnetometer axes." : "Relative posture uses three accelerometer axes alone."} The model uses VeDBA derived from acceleration and up to 30 seconds of centred signal context.</p>
      <p>Each target covers one complete second with a single observed behaviour. Unlabelled samples provide context only. ${fit.config.label_pooling === "locomotion" ? "Fast locomotion combines Running and Trotting." : "Running and Trotting are separate classes."}</p>
      <div class="legend">${fit.classes.map((label) => `<span>${dot(label)}</span>`).join("")}</div>
    </div>
    <div><span class="smallcap">Nested cross-validation</span><h2>How was it tested?${fieldHelp("validation", "How was it tested?")}</h2>
      <p>Each deer and all its recordings were held out once. In each outer fold, ${study.trials} trials used ${study.inner_splits} inner folds grouped by training animal to optimise macro F1. The study used no stratified random split.</p>
      <p>The evaluation combines predictions for held-out deer. The model you apply was tuned again and fitted on all ${study.animals} deer.</p>
    </div>
  </section>
  <section class="panel"><h2>Final XGBoost settings${fieldHelp("hyperparameters", "Final XGBoost settings")}</h2>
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
const sensorInk = ["#1f77b4", "#ff7f0e", "#2ca02c"];
let sensorData, sensorLoading = false, sensorError;
async function loadSensorData() {
  sensorLoading = true;
  try {
    const data = await api("field/study/sensor_shap.json");
    if (data.run_id !== state.study.run_id || data.input_sha256 !== state.study.input_sha256 ||
        data.families.join("|") !== "Accelerometer|Magnetometer|VeDBA" ||
        data.animals !== state.study.animals || !data.per_animal || data.windows !== data.animals * data.per_animal)
      throw Error("Sensor attributions do not match the study. Restore the matching report.");
    sensorData = data;
  } catch (e) {
    sensorError = e.message;
    log(e.message);
  } finally {
    sensorLoading = false;
    if (state.page === "paper") render();
  }
}

function validSensorFit(model, fit) {
  return fit?.classes?.length === model.classes.length &&
    fit.feature_counts?.length === sensorInk.length &&
    fit.feature_counts.every((count) => Number.isInteger(count) && count >= 0) &&
    (fit.feature_counts[1] > 0) === model.mag &&
    fit.classes.every((row, i) =>
      row.label === model.classes[i].label && row.mean_abs?.length === sensorInk.length &&
      row.mean_abs.every((n, j) => Number.isFinite(n) && n >= 0 && (fit.feature_counts[j] || n === 0)) &&
      Number.isFinite(row.total) &&
      Math.abs(row.mean_abs.reduce((a, b) => a + b, 0) - row.total) < 1e-6 &&
      (row.total === 0 ? row.percent === null :
        row.percent?.length === sensorInk.length &&
        row.percent.every((v, j) => Number.isFinite(v) && v >= 0 && Math.abs(v - 100 * row.mean_abs[j] / row.total) < 1e-4))
    );
}

function sensorSvg(model, fit) {
  const { families, windows, animals } = sensorData;
  const pitch = 784 / fit.classes.length;
  const width = pitch * 0.64;
  const legend = families.flatMap((family, i) => fit.feature_counts[i] ? [{ family, i }] : []);
  const subtitle = esc(labelFor(model)) + " · Fit on all " + animals + " deer · TreeSHAP · " + fmt(windows) + " sampled seconds";
  const bars = fit.classes.map((row, j) => {
    const x = 86 + (j + .5) * pitch;
    const label = row.label.split(" ").map((word, line) =>
      `<tspan x="${x}" y="${463 + 19 * line}">${esc(word)}</tspan>`).join("");
    let y = 438;
    const segments = row.percent ? row.percent.map((pct, i) => {
      if (!pct) return "";
      const height = 3.3 * pct;
      y -= height;
      return `<g><title>${esc(row.label)} · ${families[i]} · ${pct.toFixed(2)}%</title>
        <rect x="${x - width / 2}" y="${y}" width="${width}" height="${height}" fill="${sensorInk[i]}"/>
        ${height > 17 ? `<text x="${x}" y="${y + height / 2 + 5}" font-size="15" font-weight="bold" fill="${i ? "#101010" : "#fff"}">${pct.toFixed(1)}%</text>` : ""}</g>`;
    }).join("") : `<text x="${x}" y="273">N/A</text>`;
    return `${segments}<text font-size="16">${label}</text>`;
  }).join("");
  return `<svg xmlns="http://www.w3.org/2000/svg" width="900" height="532" viewBox="0 0 900 532" role="img"
    aria-label="Normalised sensor-wise feature importance by behaviour class for ${esc(labelFor(model))}"
    font-family="Arial, Helvetica, sans-serif" text-anchor="middle" fill="#182322" font-size="16">
    <title>Normalised sensor-wise feature importance per behaviour class</title>
    <desc>Each bar shows relative contributions to one XGBoost output of the all-deer fit. Values use mean absolute TreeSHAP contributions without the bias. VeDBA is derived from acceleration.</desc>
    <rect width="900" height="532" fill="#fff"/>
    <text x="450" y="31" font-size="22" font-weight="bold">Normalised sensor-wise feature importance per behaviour class</text>
    <text x="450" y="56" fill="#445955">${subtitle}</text>
    ${legend.map(({ family, i }, n) => {
      const x = 450 + (n - (legend.length - 1) / 2) * 180 - (family === "VeDBA" ? 40 : 65);
      return `<rect x="${x}" y="75" width="15" height="15" fill="${sensorInk[i]}"/>
        <text text-anchor="start" x="${x + 22}" y="88">${family}</text>`;
    }).join("")}
    ${[0, 20, 40, 60, 80, 100].map((tick) =>
      `<path d="M86 ${438 - tick * 3.3}h784" stroke="#d2dada"/>
       <text text-anchor="end" x="74" y="${443 - tick * 3.3}">${tick}</text>`).join("")}
    <text transform="translate(25 273) rotate(-90)" font-size="17">Relative feature importance (%)</text>
    ${bars}
    <path d="M86 108v330h784" stroke="#222" fill="none"/>
    <text x="478" y="516" font-size="17">Behaviour class</text>
  </svg>`;
}

// Narrow cards use the same shares in horizontal stacks so every class and
// value is visible without panning. Exports always use the full figure layout.
function compactSensorChart(fit) {
  const families = sensorData.families;
  const swatch = (i) => `<i class="dot" style="background:${sensorInk[i]}"></i>`;
  const legend = families.map((name, i) => fit.feature_counts[i] ? `<span>${swatch(i)}${name}</span>` : "").join("");
  const rows = fit.classes.map(({ label, percent }) => {
    if (!percent) return `<div>${esc(label)} · N/A</div>`;
    const shares = percent.map((v, i) => fit.feature_counts[i] ?
      `<span role="img" aria-label="${families[i]} ${v.toFixed(2)}%">${swatch(i)}${v.toFixed(1)}%</span>` : "").join("");
    const bar = percent.map((v, i) => `<i style="background:${sensorInk[i]};flex:${v}"></i>`).join("");
    return `<div class="row"><strong>${esc(label)}</strong>${shares}</div><div class="stack" aria-hidden="true">${bar}</div>`;
  }).join("");
  return `<div class="sensor-compact"><div class="legend">${legend}</div>${rows}</div>`;
}

function sensorChart(model) {
  if (!model.packaged)
    return '<p class="note">Sensor importance by class is available for the four pre-trained XGBoost models. Choose Motion with both sensors or Relative posture with acceleration only to see the chart.</p>';
  if (!sensorData) {
    if (sensorError) return `<p role="alert" class="note">Sensor figure unavailable. ${esc(sensorError)}</p>`;
    if (!sensorLoading) loadSensorData();
    return '<p role="status">Loading sensor importance by behaviour…</p>';
  }
  const fit = sensorData.models?.[model.id];
  if (!validSensorFit(model, fit)) return '<p class="note">No matching sensor report for this model.</p>';
  return `<section class="panel sensor-shap" data-fit="${esc(model.id)}">
    <div class="row"><div><span class="smallcap">Final fit · TreeSHAP</span>
      <h2>Sensor importance by behaviour${fieldHelp("sensors", "Sensor importance by behaviour")}</h2></div><span class="tag">${esc(labelFor(model))}</span></div>
    <p>Each bar shows how the feature families contribute to one class score in the model fitted on all ${sensorData.animals} deer. Every class uses the same ${fmt(sensorData.windows)} labelled seconds, ${fmt(sensorData.per_animal)} per deer. See the animal holdouts for performance on unseen deer.</p>
    <div class="sensor-plot" role="region" aria-label="Sensor contribution chart" tabindex="0">${sensorSvg(model, fit)}</div>
    ${compactSensorChart(fit)}
    <div class="downloads">${button("sensor-svg", "Figure SVG", "down")}${button("sensor-png", "Figure PNG", "down")}
      ${button("sensor-csv", "Values CSV", "down")}${studyLink("sensor_shap.json", "All fits & sample")}</div>
    <details><summary>Values and calculation</summary>
      ${table(["Behaviour", ...sensorData.families.map((name, i) => esc(name) + " (" + fit.feature_counts[i] + " features)")],
        fit.classes.map((row) => [esc(row.label), ...row.mean_abs.map((v, i) =>
          !fit.feature_counts[i] ? "Excluded" : (row.percent ? row.percent[i].toFixed(2) + "%" : "Undefined") + " · " + v.toPrecision(5))]))}
      <p>Each entry shows the share and the sum of mean absolute TreeSHAP values on the class margin scale. We exclude the bias, group posture with acceleration and show VeDBA separately because it is derived from acceleration. Shares divide each sum by the total for that output. A zero total has no defined shares.</p>
      <p>Feature counts and correlations influence these shares. Use the sensor comparisons to assess what happens when a model is retrained without magnetic axes.</p>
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
  if (!["sensor-svg", "sensor-png", "sensor-csv"].includes(action)) return false;
  const id = $(".sensor-shap")?.dataset.fit;
  const model = currentStudy(id), fit = sensorData?.models?.[id];
  if (!model || !validSensorFit(model, fit)) throw Error("Choose a packaged study model first.");
  const name = id + "-sensor-shap";
  if (action === "sensor-csv") {
    const columns = "model,fit,behaviour,sensor,features,mean_abs_shap_sum,total_mean_abs_shap,percent,windows,windows_per_deer,seed,model_sha256,sample_sha256";
    const rows = fit.classes.flatMap((row) => sensorData.families.map((family, i) =>
      [id, "all_deer", row.label, family, fit.feature_counts[i], row.mean_abs[i], row.total,
        row.percent?.[i] ?? "", sensorData.windows, sensorData.per_animal, sensorData.seed, fit.sha256,
        sensorData.sample_sha256].join(",")));
    downloadLocal(name + ".csv", [columns, ...rows].join("\r\n") + "\r\n", "text/csv");
  } else {
    const svg = sensorSvg(model, fit);
    if (action === "sensor-svg") downloadLocal(name + ".svg", svg, "image/svg+xml");
    else exportSensorPng(svg, name).catch(error);
  }
  return true;
}
