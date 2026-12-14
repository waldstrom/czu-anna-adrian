"use strict";

// The inference landing page does not need the 300 held-out timelines.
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
  const background = `hsl(${Math.round(140 + 30 * shade)} 40% ${Math.round(97 - 72 * shade)}%)`;
  return `<span class="scorecell" style="background:${background};color:${shade > 0.74 ? "#fff" : "#06241e"}" title="${pct(v)}">${(100 * v).toFixed(1)}</span>`;
}
function studyGrid(m) {
  const metric = state.paperMetric || "macro_f1";
  const peers = state.study.models.filter((x) => x.classes.length === m.classes.length);
  const score = (x) =>
    metric === "macro_f1"
      ? x.animal_macro_f1
      : x.animals.reduce((s, a) => s + a.accuracy, 0) / x.animals.length;
  const top = peers.sort((x, y) => score(y) - score(x))[0];
  const controls = `<div class="actions">
    <select id="paper-task" aria-label="Class definition">${[6, 7].map((n) => option(n, n + " classes", m.classes.length)).join("")}</select>
    <select id="paper-metric" aria-label="Comparison metric">${option("macro_f1", "Macro F1", metric)}${option("accuracy", "Accuracy", metric)}</select>
    </div>`;
  const rows = peers.map((x) => [
    `<button data-action="paper-model-${x.id}" class="text" aria-pressed="${x === m}">${esc(shortName(x))}</button>`,
    ...m.animals.map((a) => scoreCell(x.animals.find((f) => f.id === a.id)[metric])),
    `<b>${pct(score(x))}</b>`,
    pct(x[metric]),
  ]);
  return `<section class="panel trial-grid">
    <div class="row"><div><span class="smallcap">Animal holdouts</span><h2>How well did the models transfer?</h2></div>${controls}</div>
    <p>Each coloured cell gives the score (%) for one unseen deer. The mean weights deer equally. The pooled score combines all test seconds.</p>
    ${table(["Model", ...m.animals.map((a) => esc(a.id)), "Mean", "Pooled"], rows)}
    <p class="note">The highest observed mean was ${pct(score(top))} for ${esc(shortName(top))}. ${m.classes.length === 6 ? "Fast locomotion combines Running and Trotting." : "Running and Trotting are scored separately."} Select a model name to inspect its recordings.</p>
    <div class="downloads">${studyLink("animals.csv", "Animal scores")}${studyLink("overall.csv", "All 20 models")}${studyLink("comparisons.csv", "Paired comparisons")}</div>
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
  if(state.paperDetail)return studyEvaluation();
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
