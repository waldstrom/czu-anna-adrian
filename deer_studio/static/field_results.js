"use strict";

function referenceInput() {
  const data = state.labels;
  const n = sources().reduce((s, r) => s + (r.labelled_rows || 0), 0);
  return `<div class="row reference-input">
    <span>${icon("layers")}<span>${
      data
        ? `<b>${esc(data.name)}</b> · ${fmt(data.intervals)} intervals · replaces embedded labels`
        : n
          ? `<b>Embedded labels</b> · ${fmt(n)} labelled samples across source files`
          : "No embedded labels · supply observations to compare predictions"
    }</span></span>
    <div class="actions">${data ? button("remove-labels", "Use embedded labels", "x", "text") : ""}
    ${button("attach-labels", data ? "Change CSV" : "Add label CSV", "up", "text")}</div></div>`;
}
function labelsPanel() {
  const s = sources()[0],
    id = state.ranges[0]?.animal || s.animals[0];
  const first = new Date(localClock(s.start));
  const val = (t) => new Date(first.getTime() + t * 1000).toISOString().slice(0, 23);
  const behaviour = currentStudy(state.model)?.classes[0]?.label || "Walking";
  const template = `animal_id,start,end,label\r\n"${String(id).replaceAll('"', '""')}",${val(0)},${val(5)},${behaviour}\r\n`;
  dialog(
    "Add field observations",
    `<p>Use a CSV or TSV with one row per observation. Studio matches each interval by assigned animal ID and logger time, across all selected recordings.</p>
    <pre>${esc(template)}</pre>
    <p>Use the same clock as your sensor. Start is inclusive and end is exclusive. Leave time gaps between rows for unobserved behaviour. Avoid overlapping intervals for the same ID.</p>
    <p>This table replaces embedded labels for the next run. Only covered seconds can be scored or used as training targets.</p>
    <label class="drop">UTF-8 CSV or TSV · up to 8 MiB<input type="file" id="label-file" accept=".csv,.tsv"></label>
    <div class="row"><button id="label-template" class="text">${icon("down")}Example CSV</button><button id="attach" class="primary">Use observations</button></div>`,
  );
  $("#label-template").onclick = () => downloadLocal("labels.csv", template, "text/csv");
  $("#attach").onclick = async (e) => {
    const file = $("#label-file").files[0];
    if (!file || file.size > 8388608) {
      error(Error("Choose a label CSV up to 8 MiB."));
      return;
    }
    e.target.disabled = true;
    try {
      const info = await api("field/labels?name=" + encodeURIComponent(file.name), "POST", file, true);
      if (!$("#modal").open || !$("#label-file")) return;
      state.labels = info;
      state.view = null;
      $("#modal").close();
      render();
    } catch (exc) {
      error(exc);
    } finally {
      e.target.disabled = false;
    }
  };
}

const exportGroups = [
  [
    "Predictions & activity",
    {
      "predictions.csv": ["Predictions", "One row per second, confidence and every class probability."],
      "bouts.csv": ["Behaviour bouts", "Start, end, duration and mean confidence for every bout."],
      "time_budgets.csv": ["Time budgets", "Seconds, fractions and bouts per animal and behaviour."],
      "observed_predictions.csv": [
        "Observed vs predicted",
        "Every predicted second, its reference and label status, including gaps.",
      ],
      "reference_time_budgets.csv": [
        "Observed time budgets",
        "Training seconds and proportions per animal and class.",
      ],
    },
  ],
  [
    "Scores & observations",
    {
      "comparison.json": ["Label comparison", "Run-wide scores, exclusions and results by animal."],
      "confusion.csv": ["Confusion matrix", "Observed rows and predicted columns in model order."],
      "class_scores.csv": [
        "Scores by behaviour",
        "Support, precision, recall and F1 for comparable seconds.",
      ],
      "labels.csv": ["Attached observations", "Original label table used for this analysis."],
      "performance.json": ["Validation metrics", "Pooled held-out performance and individual folds."],
      "folds.csv": ["Animal holdouts", "One row per held-out animal and any missing classes."],
      "precision_recall.csv": [
        "Precision–recall curves",
        "All thresholds for each class, across all holdouts.",
      ],
    },
  ],
  [
    "Features & models",
    {
      "features.csv.gz": ["Feature matrix", "Compressed model inputs per window, before imputation."],
      "feature_definitions.csv": ["Feature dictionary", "Definitions for every model input."],
      "gain.csv": ["Variable importance", "Mean split gain from the final fitted model."],
      "model.ubj": ["Trained classifier", "Native XGBoost model. Keep the model metadata too."],
      "model.json": ["Model metadata", "Features, class order, imputation and fit configuration."],
    },
  ],
  [
    "Reproducibility & logs",
    {
      "analysis.json": ["Analysis summary", "Probability column map, settings, timing and diagnostics."],
      "provenance.json": ["Provenance", "Source checksums, ranges and actual sampling."],
      "skipped.csv": ["Skipped sections", "Inputs excluded from analysis and why."],
      "trace.json": ["Signal preview", "Sampled acceleration and VeDBA for the first session."],
      "request.json": ["Run settings", "Original model and range selection."],
      "console.log": ["Console log", "Worker progress, warnings and device fallback."],
    },
  ],
];
function ethogramLink(job, session = null) {
  if (!job?.ddmt_codes || !job.result.files.includes("bouts.csv")) return "";
  const multi = job.result.sessions?.length > 1;
  const label = session != null ? "DDMT · this recording" : multi ? "DDMT ethograms ZIP" : "DDMT ethogram CSV";
  const url = "/api/field/jobs/" + job.id + "/ethogram" + (session == null ? "" : "?session=" + session);
  return `<a class="download ddmt" href="${url}" download>${icon("down")}${label}</a>`;
}
function inferenceDownloads(job) {
  const links = [["predictions.csv", "Predictions"], ["bouts.csv", "Bouts"], ["time_budgets.csv", "Time budgets"]]
    .filter(([file]) => job.result.files.includes(file))
    .map(([file, title]) =>
      `<a class="download" href="/api/field/jobs/${job.id}/files/${file}" download>${icon("down")}${title} CSV</a>`,
    );
  return `<div class="downloads run-downloads" role="group" aria-label="Complete run downloads">
    <strong>Full run</strong>${ethogramLink(job)}${links.join("")}
  </div>${job.ddmt_error ? `<p class="note">${esc(job.ddmt_error)}</p>` : ""}`;
}
function fileLinks(job, compact = false) {
  const files = new Set([...job.result.files, "console.log", "request.json"]);
  const link = (
    file,
    [name, description],
  ) => `<a class="export-card" href="/api/field/jobs/${job.id}/files/${encodeURIComponent(file)}" download>
    <span><b>${esc(name)}</b><small>${esc(description)}</small><span class="filename">${esc(file)}</span></span>${icon("down")}</a>`;
  const cards = exportGroups.map(([title, group]) => {
    const items = Object.entries(group).filter(([file]) => files.has(file));
    for (const [file] of items) files.delete(file);
    return items.length
      ? `<h3>${title}</h3><div class="export-grid">${items.map(([f, d]) => link(f, d)).join("")}</div>`
      : "";
  });
  if (compact)
    return `<section class="panel exports"><div class="row"><div><h2>Download results${fieldHelp("exports", "Download results")}</h2><small>Complete run · all animals and sessions</small></div>${button("export", "All files", "down")}</div>${cards[0].replace(/<h3>.*?<\/h3>/, "")}</section>`;
  const ddmt = ethogramLink(job);
  const description = ddmt
    ? `<div class="downloads">${ddmt}<small>Predicted bouts · one CSV per session · import with DDMT Bookmarks</small></div>
       <details><summary>DDMT behaviour codes</summary>
       <div class="legend">${Object.entries(job.ddmt_codes).sort((a, b) => a[1] - b[1])
         .map(([label, code]) => `<span>${code} · ${esc(label)}</span>`).join("")}</div></details>`
    : job.ddmt_error ? `<p>${esc(job.ddmt_error)}</p>` : "";
  return `<div class="exports">${description}${cards.join("")}<div class="export-grid">${[...files].map((f) => link(f, [f, "Additional run output."])).join("")}</div></div>`;
}
function confusionView(m, mode) {
  return table(
    ["Observed ↓", ...m.classes.map((l) => esc(l))],
    m.confusion.map((row, i) => [
      dot(m.classes[i]),
      ...row.map((n, j) => {
        const den = m.per_class[i].support,
          f = den ? n / den : 0;
        return `<span class="cell" title="${fmt(n)} seconds" style="background:rgba(${i === j ? "27,136,110" : "205,91,54"},${0.04 + 0.42 * f})">${mode === "shares" ? (den ? pct(f) : "—") : fmt(n)}</span>`;
      }),
    ]),
  );
}

function referenceCheck(a) {
  const o = a.job.result?.training_overlap;
  if (!o?.shared_sources && !o?.shared_ids?.length)
    return "This measures agreement on your data. Check that the animals were independent of training before reporting performance.";
  const shared = [];
  if (o.shared_sources)
    shared.push(fmt(o.shared_sources) + " source file" + (o.shared_sources === 1 ? "" : "s"));
  if (o.shared_ids.length)
    shared.push(
      (o.shared_ids.length === 1 ? "animal ID " : "animal IDs ") +
        o.shared_ids.slice(0, 8).map(esc).join(", ") +
        (o.shared_ids.length > 8 ? " …" : ""),
    );
  return `<span class="reuse-warning"><b>Training overlap.</b> This run shares ${shared.join(" and ")} with the fitted model’s training data. Scores can be optimistic. Use separate animals to measure transfer.</span>`;
}

function comparisonView(a) {
  const m = a.scores;
  if (!a.isTraining && m.gap === m.windows && a.scope === "run" && !a.job.result.comparison.matched) {
    return `<section class="panel"><div class="row"><h2>Observed vs predicted${fieldHelp("reference", "Observed vs predicted")}</h2>${button("attach-labels", "Add label CSV", "up")}</div>
    <p>No observations cover a full second. Check IDs and the logger clock, or supply a label CSV and run inference again. All ${fmt(m.windows)} predicted seconds remain available.</p></section>`;
  }
  const supported = m.per_class.filter((r) => r.support).length;
  const breakdown = [
    [m.scored, "Scored", "#207b68"],
    ...(a.isTraining
      ? [[m.without_prediction, "No test target", "#c2cecb"]]
      : [
          [m.gap, "Label gaps", "#c2cecb"],
          [m.mixed, "Transitions", "#7e90ae"],
          [m.unknown, "Unknown labels", "#c7903a"],
        ]),
    [m.abstained, "Below threshold", "#9268a6"],
  ];
  const unknown = Object.entries(m.unknown_labels);
  const clock = a.scope === "view" ? ` · ${a.clock(a.start)} – ${a.clock(a.stop)}` : "";
  const description = a.isTraining
    ? "Each animal was held out once. Only eligible test seconds have predictions. Hatching marks excluded intervals. Coverage uses complete seconds in sessions with test predictions."
    : referenceCheck(a);
  const scope = [
    ["run", "All animals"],
    ["animal", "Animal · " + a.session.animal],
    ["session", "This recording"],
    ["view", "Visible time range"],
  ];
  return `<section class="panel comparison">
    <div class="row"><div><div class="smallcap">${a.isTraining ? "Animal holdouts" : "Reference check"}</div><h2>Observed vs predicted${fieldHelp("reference", "Observed vs predicted")}</h2></div>
    <div class="actions"><select id="compare-scope" aria-label="Score selection">${scope.map(([v, l]) => option(v, l, a.scope)).join("")}</select>
    <button id="score-download">${icon("down")}Scores JSON</button></div></div>
    <p>${description}</p>
    <div class="score-tools"><label for="score-threshold">Minimum confidence <b id="score-value">${Math.round(a.threshold * 100)}%</b></label>
    <input type="range" id="score-threshold" min="0" max="1" step=".01" value="${a.threshold}">
    <small>Score filter only · saved predictions stay fixed</small><button class="text" id="compare-reset">Reset</button></div>
    <div id="score-body">
    ${metrics([
      ["Overall accuracy", pct(m.accuracy), fmt(m.correct) + " correct seconds"],
      ["Macro F1", pct(m.macro_f1), supported + " observed classes"],
      ["Scored seconds", fmt(m.scored), "of " + fmt(m.windows) + (a.isTraining ? " held-out" : " predicted")],
      a.isTraining
        ? ["Time coverage", pct(m.time_coverage), "of " + fmt(m.complete_seconds) + " full seconds" + clock]
        : ["Coverage", pct(m.coverage), "After exclusions" + clock],
    ])}
    <div class="coverage">${breakdown.map(([n, , c]) => `<i style="flex:${n};background:${c}"></i>`).join("")}</div>
    <div class="legend">${breakdown.map(([n, l, c]) => `<span><i class="dot" style="background:${c}"></i>${l} · ${fmt(n)}</span>`).join("")}</div>
    ${unknown.length ? `<p class="note">Unrecognised labels include ${unknown.map(([k, n]) => esc(k) + " (" + fmt(n) + ")").join(", ")}. Check the model’s class names below.</p>` : ""}
    ${!m.scored ? `<p class="note">${!m.windows ? "No predicted seconds in this selection. Zoom out or select another session." : m.matched ? "Reduce the minimum confidence to include matching labels." : "No fully labelled seconds match this model. Check animal IDs, time and class names, then re-run with observations."} Classes · ${m.classes.map(esc).join(", ")}</p>` : ""}
    ${
      m.scored
        ? `<details id="class-details" ${(a.expanded ?? state.page === "evaluation") ? "open" : ""}><summary>Confusion matrix &amp; behaviour scores${m.animals.length > 1 ? " · results by animal" : ""}</summary><div class="compare-details">
      <div class="row"><h3>Confusion matrix</h3><select id="matrix-mode" aria-label="Matrix units">${option("counts", "Seconds", a.matrixMode)}${option("shares", "Row percentages", a.matrixMode)}</select></div>
      <small>Rows show observations. Columns show the highest-probability prediction.</small>
      <div id="matrix">${confusionView(m, a.matrixMode)}</div>
      <h3>Behaviour scores</h3>
      ${table(
        ["Behaviour", "Observed", "Predicted", "Precision", "Recall", "F1"],
        m.per_class.map((r) => [
          dot(r.label),
          fmt(r.support),
          fmt(r.predicted_support),
          pct(r.precision),
          pct(r.recall),
          pct(r.f1),
        ]),
      )}
      ${
        m.animals.length > 1
          ? `<h3>By animal</h3>${table(
              ["Animal", "Scored", "Coverage", "Accuracy", "Macro F1"],
              m.animals.map((r) => [
                esc(r.animal_id),
                fmt(r.scored),
                pct(a.isTraining ? r.time_coverage : r.coverage),
                pct(r.accuracy),
                pct(r.macro_f1),
              ]),
            )}`
          : ""
      }
    </div></details>`
        : ""
    }
    </div></section>`;
}

function evaluation() {
  const runs = state.history.jobs.filter(
    (j) => j.status === "completed" && (j.mode !== "inference" || (!currentStudy(j.model) && j.matched > 0)),
  );
  const activeTraining =
    state.active?.mode === "training"
      ? `<p class="note" role="status">Training in progress. The new fold results will appear when validation finishes.</p>`
      : "";
  const selected =
    runs.find((j) => j.id === state.evalRun) ||
    runs.find((j) => j.validated || j.mode === "inference") ||
    runs[0];
  if (!selected)
    return (
      activeTraining +
      `<section class="panel empty-eval">
    <div class="smallcap">Local evaluation</div><h2>How well does your model transfer?${fieldHelp("evaluate", "How well does your model transfer?")}</h2>
    <p>Start with labelled recordings from at least two animals. Keep an animal’s ID consistent across files and select <b>Hold out each animal once</b> in Training.</p>
    <div class="two">
      <div><h3>1 · Train and validate</h3><p>Studio fits one model per held-out animal. Explore predictions against your labels, including gaps and errors.</p><a href="#training">Open Training →</a></div>
      <div><h3>2 · Test new recordings</h3><p>Run your saved model on other labelled animals. The comparison will also appear here.</p><a href="#predict">Open Inference →</a></div>
    </div></section><a href="#paper">View study results in Paper Example →</a>`
    );
  const local = state.localEval?.id === selected.id ? state.localEval : null;
  const type = (j) => (j.validated ? "Animal holdouts" : j.mode === "inference" ? "Label check" : "Fit only");
  const picker = `<div class="row intro"><h2>My models &amp; labels${fieldHelp("evaluate", "My models & labels")}</h2>
    <select id="evaluate" aria-label="Local run">${runs.map((j) => option(j.id, type(j) + " · " + date(j.created) + " · " + j.source + " · " + j.id.slice(0, 7), selected.id)).join("")}</select></div>${activeTraining}`;
  if (!local) {
    if (state.loadingEval !== selected.id) {
      state.loadingEval = selected.id;
      api("field/jobs/" + selected.id)
        .then((job) => {
          if (state.loadingEval !== selected.id) return;
          state.loadingEval = null;
          state.evalRun = job.id;
          state.localEval = job;
          if (state.page === "evaluation") render();
        })
        .catch((e) => {
          state.loadingEval = null;
          error(e);
        });
    }
    return picker + "<p>Opening local results…</p>";
  }
  const r = local.result,
    model = local.mode === "inference" ? local.model : local.id;
  const intro = `${syntheticNote(!!local.synthetic)}<div class="row note"><span>${type(local)} · Model ${esc(model.slice(0, 7))} · ${fmt(r.windows)} windows · ${esc(r.classes.join(", "))}</span>
    <div class="actions">${button("test-local", "Test this model", "wave", "text")}${button("export-local", "Download results", "down")}</div></div>
    ${skippedSections(r)}${r.warnings.map((w) => `<p class="note">${esc(w)}</p>`).join("")}`;
  if (!r.activity && !r.metrics)
    return (
      picker +
      intro +
      `<section class="panel"><h2>Evaluate on independent recordings${fieldHelp("evaluate", "Evaluate on independent recordings")}</h2>
    <p>This fit has no held-out predictions. Select <b>Test this model</b>, load recordings from other animals and add observations. Run inference to see agreement here.</p>
    <a href="#training">Train a new model with animal holdouts →</a></section>`
    );
  return (
    picker +
    intro +
    (r.activity ? explorer(local) : evaluationMetrics(r.metrics, r.windows, r.metrics.folds.length)) +
    (r.metrics
      ? `<h2>Full validation run${fieldHelp("validation", "Full validation run")}</h2><p class="note">These precision–recall curves use all held-out predictions and all thresholds. Importance describes the final fit. Filters above affect the comparison only.</p>
      ${charts(r.charts, true)}
      <section class="panel"><h2>Local folds${fieldHelp("animals", "Local folds")}</h2>${table(
        ["Animal", "Windows", "Accuracy", "Macro F1"],
        r.metrics.folds.map((f) => [esc(f.animal_id), fmt(f.windows), pct(f.oa), pct(f.macro_f1)]),
      )}</section>`
      : "")
  );
}
