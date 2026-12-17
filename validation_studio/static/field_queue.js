"use strict";

// Batches run on the local server even while this page is closed. Only the
// current batch needs polling. The server owns the durable file/job list.
const queueUI = { pending: false, generation: 0, selected: null, warning: "", progress: "" };
const batchList = () => state.history.batches || [];
const currentBatch = () => batchList().find(b => ["running", "pausing", "paused", "cancelling"].includes(b.status));
const queueBusy = () => queueUI.pending || !!currentBatch();
const batchStatus = {
  running: "Running", pausing: "Pausing after this file", paused: "Paused",
  cancelling: "Cancelling after this file", cancelled: "Cancelled",
  completed: "Completed", failed: "Failed", queued: "Waiting",
};

function batchGroups() {
  const groups = new Map();
  sources().forEach((src, i) => {
    const key = src.group_id || src.id;
    if (!groups.has(key)) groups.set(key, { name: src.name, indices: [], rows: 0 });
    const g = groups.get(key), r = state.ranges[i];
    g.indices.push(i);
    g.rows += r.last - r.first + 1;
    g.inRange ||= !state.interval || src.clock_start == null ||
      (state.interval.start <= src.clock_end && state.interval.stop > src.clock_start);
  });
  return [...groups.values()];
}

function batchSettings(b) {
  const interval = b.interval ? clockLabel(b.interval.start) + " – " + clockLabel(b.interval.stop) : "All selected rows";
  return esc([runModel(b), b.device === "auto" ? "Automatic device" : b.device?.toUpperCase(),
    "Confidence ≥ " + fmt(b.threshold * 100) + "%", b.vedba_source === "ddmt" ? "DDMT VeDBA" : "Calculated VeDBA",
    interval, b.labels || "Embedded labels"].filter(Boolean).join(" · "));
}

function batchButton(action, label, disabled = false, style = "") {
  return `<button type="button" data-queue-action="${action}" class="${style}" ${disabled || queueUI.pending ? "disabled" : ""}>${label}</button>`;
}

function syncQueueSelection() {
  const review = $('[data-queue-action="review"]');
  if (!review) return;
  const invalid = $("#time-panel") && state.navigator?.invalid;
  review.disabled = !!(invalid || state.active || state.importing || queueBusy() || benchmarkBusy());
  review.title = invalid ? "Check the start and end of the interval." : "Review the selected recordings and inference settings";
}

function reviewBatch() {
  if (state.active || state.importing || queueBusy() || sample()) return;
  if ($("#time-panel") && state.navigator?.invalid) throw Error("Check the start and end of the interval.");
  const groups = batchGroups();
  const settings = { model: state.model, device: state.device, threshold: state.threshold,
    interval: state.interval, vedba_source: state.vedbaSource };
  const ranges = state.ranges.map(r => ({ ...r }));
  const labels = state.labels?.id;
  dialog("Batch inference", `<div class="queue-review">
    <p>One run per recording, in order. Each run includes all its selected ranges and parts. If a file fails, Studio continues with the next one.</p>
    <div class="queue-parameters">${batchSettings({ ...settings, labels: state.labels?.name })}</div>
    <label class="queue-all"><input type="checkbox" checked id="queue-all">Select all files</label>
    <div class="queue-files">${groups.map(g => `<label><input type="checkbox" checked>
      <span>${esc(g.name)}<small>${fmt(g.rows)} source rows${g.indices.length > 1 ? " · " + fmt(g.indices.length) + " ranges" : ""}</small>
      ${g.inRange ? "" : '<small class="queue-warning">Outside the selected interval. Adjust the dates or deselect this file.</small>'}</span></label>`).join("")}</div>
    <small>Keep the local Studio server running. You can pause after the current file and resume from Run history.</small>
    <div class="row"><strong id="queue-count"></strong>
      <button type="button" class="primary" id="queue-start">${icon("play")}Start batch</button></div></div>`);
  const box = $(".queue-review"), all = $("#queue-all"), start = $("#queue-start");
  const files = $$(".queue-files input");
  const update = () => {
    const n = files.filter(el => el.checked).length;
    all.checked = n === files.length;
    all.indeterminate = !!n && !all.checked;
    start.disabled = !n || queueBusy();
    $("#queue-count").textContent = fmt(n) + " of " + fmt(files.length) + " selected";
  };
  box.onchange = e => {
    if (e.target === all) files.forEach(el => el.checked = all.checked);
    update();
  };
  start.onclick = async () => {
    const chosen = new Set(groups.flatMap((g, i) => files[i].checked ? g.indices : []));
    if (!chosen.size || queueBusy()) return;
    // Preserve the row order used for continuous parts and manual splits.
    start.disabled = true;
    await changeBatch("", { ...settings, mode: "inference", labels,
      ranges: ranges.filter((_, i) => chosen.has(i)) }, box);
    if (box.isConnected) update();
  };
  update();
}

function batchControls(batch, active, busy) {
  if (!batch) return "";
  if (active && active !== batch) return batchButton("current", "Show active batch");
  if (batch.status === "failed") return batchButton("retry", "Retry failed files", busy);
  if (!active || batch.status === "cancelling") return "";
  const cancel = batchButton("cancel", "Cancel remaining");
  if (batch.status === "running") return batchButton("pause", "Pause after file") + cancel;
  if (batch.status === "paused") return batchButton("resume", icon("play") + "Resume", busy, "primary") + cancel;
  return cancel;
}

function queuePanel() {
  const history = state.page === "history", active = currentBatch();
  const b = history ? batchList().find(b => b.id === queueUI.selected) || active || batchList()[0]
    : active || batchList().find(b => b.id === state.view?.batch_id)
      || batchList().find(b => jobPage({ mode: "inference", model: b.model }) === state.page);
  const n = history || active || sample() ? 0 : batchGroups().length;
  if (!b && n < 2) return '<div id="queue-panel" hidden></div>';
  const busy = state.active || state.importing;
  const picker = history && batchList().length > 1 ? `<select id="queue-history" aria-label="Saved inference batches">
    ${batchList().map(v => option(v.id, `${date(v.created)} · ${v.id.slice(0,7)} · ${fmt(v.items.length)} files · ${batchStatus[v.status]}`, b.id)).join("")}</select>` : "";
  const control = batchControls(b, active, busy);
  return `<section id="queue-panel" class="panel" aria-label="Batch inference" data-batch="${esc(b?.id)}">
    <div class="queue-heading"><strong>${icon("layers")}Batch inference</strong>${picker}
      ${b ? `<span class="queue-state ${b.status}">${b.status === "failed" ? "Finished with errors" : batchStatus[b.status]}</span>`
        : "<small>Run each recording separately with the current settings.</small>"}
      <div class="actions">${control}${n > 1 ? batchButton("review", "Review batch · " + fmt(n) + " files",
        busy || state.navigator?.invalid) : ""}</div></div>
    ${queueUI.warning ? `<small class="queue-warning" role="alert">${esc(queueUI.warning)}</small>` : ""}
    ${b ? batchRows(b, history, busy) : ""}
  </section>`;
}

function batchRows(b, history, busy) {
  const n = b.items.length, counts = {}, running = b.items.find(i => i.status === "running");
  for (const i of b.items) counts[i.status] = (counts[i.status] || 0) + 1;
  const done = (counts.completed || 0) + (counts.failed || 0);
  const jobs = new Map(state.history.jobs.map(j => [j.id, j]));
  const text = ["completed", "failed", "queued", "cancelled"].filter(k => counts[k])
    .map(k => fmt(counts[k]) + " " + (k === "queued" ? "waiting" : k)).join(" · ");
  const details = history || b.status === "failed";
  return `<div class="queue-summary" role="status">
      <progress max="${n}" value="${done}" aria-label="Files processed"></progress>
      <strong>${fmt(done)} / ${fmt(n)}</strong><small>${text}</small>
    </div>
    ${counts.completed ? `<div class="queue-exports">
        <small>${fmt(counts.completed)} completed · see manifest for omissions</small>
        <a class="download" download href="/api/field/batches/${b.id}/export/ddmt">${icon("down")}DDMT ZIP</a>
        <a class="download" download href="/api/field/batches/${b.id}/export/csv">${icon("down")}CSVs ZIP</a>
      </div>` : ""}
    ${running ? `<div class="queue-active">${esc(running.name)}<small id="queue-progress">${esc(queueUI.progress)}</small></div>` : ""}
    ${b.status === "paused" ? "<small>Resume this batch to continue. Cancel remaining files to free the queue for a different analysis.</small>" : ""}
    <details ${details ? "open" : ""}><summary>Files &amp; results · ${date(b.created)} · ${esc(b.id.slice(0,7))}</summary>
      <small>${batchSettings(b)}</small>
      ${counts.failed ? `<label class="queue-errors"><input type="checkbox">Show only failed files (${fmt(counts.failed)})</label>` : ""}
      <ol class="queue-items">${b.items.map((i, index) => {
        const job = jobs.get(i.job);
        const result = i.status === "completed" && i.job ? batchButton("open-" + esc(i.job), "Open result", busy)
          : i.job ? `<a download href="/api/field/jobs/${encodeURIComponent(i.job)}/files/console.log">Log</a>` : "";
        const retry = i.status === "failed" && b.status === "failed"
          ? batchButton("retry-" + index, "Retry", busy || currentBatch()) : "";
        return `<li class="${i.status}"><div>${index + 1}. ${esc(i.name)}
          ${i.attempts > 1 ? `<small> · Attempt ${fmt(i.attempts)}</small>` : ""}
          ${i.error ? `<div class="queue-warning">${esc(i.error)}</div>` : ""}</div>
          <span>${batchStatus[i.status]}${job?.windows ? " · " + fmt(job.windows) + " s" : ""}</span>
          <div class="actions">${retry}${result}</div></li>`;
      }).join("")}</ol></details>`;
}

// Update the queue in place. The researcher may be zooming into a completed
// result or editing the next interval while the other files are running.
function drawQueue(refreshJobs = false) {
  const panel = $("#queue-panel");
  if (panel) {
    const previous = panel.dataset.batch;
    const details = panel.querySelector("details");
    const failed = !!panel.querySelector(".queue-state.failed");
    const focus = panel.contains(document.activeElement) ? document.activeElement : null;
    const scroll = panel.querySelector(".queue-items")?.scrollTop;
    const filtered = panel.querySelector(".queue-errors input")?.checked;
    if (refreshJobs && state.page === "history") render();
    else {
      panel.outerHTML = queuePanel();
      if (refreshJobs && $(".inference-history")) $(".inference-history").outerHTML = inferenceHistory();
    }
    if (details && previous === $("#queue-panel")?.dataset.batch) {
      const newDetails = $("#queue-panel details");
      newDetails.open = details.open || (!failed && !!$(".queue-state.failed"));
      if (filtered && $(".queue-errors input")) $(".queue-errors input").checked = true;
      $(".queue-items").scrollTop = scroll;
      const action = focus?.dataset.queueAction;
      const next = action ? $(`[data-queue-action="${CSS.escape(action)}"]`)
        : focus?.matches("summary") ? newDetails.querySelector("summary")
        : focus?.matches("input") ? $(".queue-errors input")
        : focus?.id === "queue-history" ? $("#queue-history") : null;
      next?.focus({ preventScroll: true });
    }
  }
  syncQueueSelection();
  syncRunButtons();
  syncBenchmark();
}

function receiveBatch(batch) {
  const list = state.history.batches ||= [];
  const index = list.findIndex(v => v.id === batch.id);
  const changed = queueUI.warning || index < 0 || list[index].updated !== batch.updated;
  queueUI.warning = "";
  if (index < 0) list.unshift(batch);
  else list[index] = batch;
  const jobs = new Map(state.history.jobs.map(j => [j.id, j]));
  let refresh = false;
  for (const { run } of batch.items) {
    if (run && jobs.get(run.id)?.status !== run.status) {
      jobs.set(run.id, run);
      refresh = true;
    }
  }
  if (!changed && !refresh) return;
  if (refresh) state.history.jobs = [...jobs.values()].sort((a, b) => b.created.localeCompare(a.created));
  queueUI.progress = "";
  drawQueue(refresh);
}

function scheduleQueue(delay) {
  clearTimeout(queueUI.timer);
  const b = currentBatch();
  if (!b || queueUI.pending) return;
  const generation = queueUI.generation;
  queueUI.timer = setTimeout(async () => {
    try {
      const batch = await api("field/batches/" + b.id);
      if (generation !== queueUI.generation) return;
      receiveBatch(batch);
      const running = batch.items.find(i => i.status === "running");
      // A file can be marked running briefly before its preflight creates a job.
      if (running?.run?.status === "running" && $("#queue-progress")) {
        const job = await api("field/jobs/" + running.job);
        if (generation !== queueUI.generation) return;
        queueUI.progress = job.activity?.windows ? fmt(job.activity.windows) + " s predicted"
          : (job.console || "").trim().split("\n").pop().replace(/^\S+T\S+\s+/, "").slice(0,180);
        if ($("#queue-progress")) $("#queue-progress").textContent = queueUI.progress;
      }
    } catch (e) {
      if (generation !== queueUI.generation) return;
      queueUI.warning = "Could not refresh the batch. Retrying… " + e.message;
      drawQueue();
    } finally {
      if (generation === queueUI.generation) scheduleQueue();
    }
  }, delay ?? (queueUI.warning || b.status === "paused" ? 5000 : 1500));
}

async function changeBatch(path, body, modal) {
  if (queueUI.pending) return;
  queueUI.pending = true;
  queueUI.generation++;
  clearTimeout(queueUI.timer);
  drawQueue();
  try {
    const b = await api("field/batches" + path, "POST", body);
    if (modal?.isConnected) $("#modal").close();
    queueUI.selected = b.id;
    receiveBatch(b);
  } catch (e) {
    // A lost response can follow a committed start. Reconcile before offering
    // another attempt. Never submit a second copy automatically.
    try {
      const { batches, jobs } = await api("field/history");
      Object.assign(state.history, { batches, jobs });
      drawQueue(true);
    } catch { /* Polling will retry the last known batch. */ }
    error(e);
  } finally {
    queueUI.pending = false;
    drawQueue();
    scheduleQueue();
  }
}

function initQueue() {
  document.addEventListener("click", e => {
    const action = e.target.closest("[data-queue-action]")?.dataset.queueAction;
    if (!action || queueUI.pending) return;
    if (action.startsWith("open-")) return openRun(action.slice(5)).catch(error);
    if (action === "current") {
      queueUI.selected = currentBatch()?.id;
      return drawQueue();
    }
    if (action === "review") {
      try { reviewBatch(); } catch (err) { error(err); }
      return;
    }
    const id = $("#queue-panel").dataset.batch;
    if (action === "cancel") {
      dialog("Cancel remaining files?", `<p>The current file can finish. Waiting files will be cancelled. Completed results stay in Run history.</p>
        <div class="actions">${button("dismiss", "Keep batch")}<button type="button" id="queue-cancel">Cancel remaining files</button></div>`);
      const cancel = $("#queue-cancel");
      cancel.onclick = () => changeBatch("/" + id + "/cancel", undefined, cancel);
    } else if (/^retry-\d+$/.test(action)) changeBatch("/" + id + "/retry?item=" + action.slice(6));
    else if (["pause", "resume", "retry"].includes(action)) changeBatch("/" + id + "/" + action);
  });
  document.addEventListener("change", e => {
    if (e.target.id === "queue-history") {
      queueUI.selected = e.target.value;
      drawQueue();
      $("#queue-history").focus();
    }
  });
  scheduleQueue(0);
}
