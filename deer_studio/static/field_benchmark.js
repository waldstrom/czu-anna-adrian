"use strict";

// This is the interactive test suite. Normal start-up only collects inventory.
let benchmarkTimer, benchmarkRequest = 0, benchmarkPending = false;
const benchmarkBusy = () => benchmarkPending || state.benchmark?.status === "running";
const elapsedBenchmark = ms => ms < 1000 ? fmt(ms) + " ms" : ms < 60000
  ? fmt(ms/1000) + " s" : time(Math.round(ms/1000));

function estimateBenchmark(hours) {
  const pipeline = state.benchmark?.tests.find(t => t.id === "pipeline" && t.device === "cpu");
  if (!pipeline?.realtime || !(hours > 0 && hours <= 1e6)) return "Enter 0–1,000,000 hours.";
  return "≈ " + elapsedBenchmark(hours * 3600000 / pipeline.realtime) + " on this CPU";
}

function benchmarkPanel() {
  const data = state.benchmark;
  const status = data?.status || "loading";
  const stages = data?.tests || [], w = data?.workload;
  const running = status === "running", idle = status === "idle";
  const done = stages.filter(t => !["pending","running"].includes(t.status)).length;
  const action = running
    ? '<button type="button" id="stop-benchmark">Stop benchmark</button>'
    : button("probe",idle || !data ? "Run benchmark" : "Run again","chip","primary");
  const rows = stages.map(t => {
    const measured = t.status === "completed";
    const value = measured ? elapsedBenchmark(t.ms) : {
      skipped:"Skipped",failed:"Failed",pending:"Waiting",running:"Running",cancelled:"Stopped",
    }[t.status] || t.status;
    return `<tr data-stage="${esc(t.id)}" data-device="${esc(t.device)}" class="bench-${esc(t.status)}">
      <th scope="row">${esc(t.name)} <span class="bench-device">${esc(t.device.toUpperCase())}</span>
        ${t.detail ? `<small>${esc(t.detail)}</small>` : ""}</th>
      <td>${t.count ? fmt(t.count) + " " + esc(t.unit) : "–"}</td>
      <td><b>${esc(value)}</b></td>
      <td>${measured && t.per_second ? fmt(t.per_second) + " " + esc(t.unit) + "/s" : "–"}</td>
      <td>${measured && t.realtime ? fmt(t.realtime) + "×" : "–"}</td>
    </tr>`;
  }).join("");
  const pipeline = stages.find(t => t.id === "pipeline" && t.status === "completed" && t.device === "cpu");
  const label = {loading:"Checking status…", running:"Running",cancelled:"Stopped",failed:"Failed",completed:"Completed"}[status];
  return `<section class="panel" id="benchmark-panel" data-status="${status}">
    <div class="row"><div><h2>Workflow benchmark${fieldHelp("benchmark", "Workflow benchmark")}</h2>
      <small>Test this machine with a DDMT recording and the packaged Motion model.</small></div>
      <div class="actions">${!running && stages.length && !idle ? '<button type="button" id="download-benchmark">'+icon("down")+'Results JSON</button>' : ""}${action}</div>
    </div>
    <div class="bench-plan">
      <div><b>Prepare</b><span>Read DDMT, reconstruct timing and extract motion features.</span></div>
      <div><b>Predict</b><span>Measure model scoring and the complete CPU inference workflow separately.</span></div>
      <div><b>Train</b><span>${fmt(w?.fit_windows || 82307)} windows · ${w?.classes || 6} classes · ${w?.rounds || 200} boosting rounds.</span></div>
    </div>
    ${idle ? '<small>The benchmark runs locally. It creates no saved models or inference runs. CUDA is tested when available.</small>' : ""}
    <div class="bench-notice" role="status"></div>
    ${label ? `<div class="bench-progress" role="status"><b>${esc(label)}</b>
      ${running ? `<progress max="${stages.length || 1}" value="${done}"></progress><span>${esc(data.stage)}</span>` : ""}
      ${data?.elapsed_s != null ? `<span>${fmt(data.elapsed_s)} s elapsed</span>` : ""}</div>` : ""}
    ${data?.error ? `<p class="error">${esc(data.error)}</p>` : ""}
    ${!idle && rows ? `<div class="bench-results" tabindex="0" role="region" aria-label="Benchmark stages">
      <table><thead><tr><th>Test</th><th>Workload</th><th>Time</th><th>Throughput</th><th>Real time</th></tr></thead>
      <tbody>${rows}</tbody></table></div>` : ""}
    ${!running && pipeline?.realtime ? `<div class="bench-estimator">
      <label>Recording hours<input type="number" id="benchmark-hours" step="any" min="0.001" max="1000000" value="1000"></label>
      <output id="benchmark-estimate" for="benchmark-hours">${estimateBenchmark(1000)}</output>
      <small>Linear estimate from the CPU pipeline, including features, scoring, indexing and export. Import is separate. File size, storage and gaps affect actual times.</small>
    </div>` : ""}
    ${!idle && w ? `<details class="bench-method"><summary>Workload and timing method</summary>
      <p>${esc(w.source)} · ${esc(w.model)} · ${w.features ? fmt(w.features)+" features · " : ""}${w.model_rounds || 400} model rounds · up to ${fmt(w.threads)} threads.</p>
      ${w.source_normalized ? "<p>Studio removed Windows line endings or a UTF-8 byte order mark from a temporary copy and verified its SHA-256 against the study archive. The original file is unchanged.</p>" : ""}
      <p>${esc(w.fit_data)} The fit measures speed only. Real time compares recording duration with wall time. The CPU pipeline includes feature extraction and scoring, so its time overlaps the individual tests.</p></details>` : ""}
  </section>`;
}

function syncBenchmark() {
  const run = $('#benchmark-panel [data-action="probe"]');
  const notice = $("#benchmark-panel .bench-notice");
  const blocked = !!(state.importing || state.active || queueBusy());
  if (run) run.disabled = blocked || benchmarkBusy() || !state.benchmark;
  if (notice) notice.textContent = state.benchmarkWarning || (blocked &&
    !benchmarkBusy() ? "Complete the current analysis, import or batch before benchmarking." : "");
  if ($("#stop-benchmark")) $("#stop-benchmark").disabled = benchmarkPending;
}

async function benchmarkRequestStatus(action = "") {
  const seq = ++benchmarkRequest;
  clearTimeout(benchmarkTimer);
  if (action) {
    benchmarkPending = true;
    $("#alert").hidden = true;
    syncBenchmark();
    syncRunButtons();
    syncQueueSelection();
  }
  try {
    const result = await api("field/benchmark" + (action === "stop" ? "/stop" : ""), action ? "POST" : "GET");
    if (seq !== benchmarkRequest) return;
    state.benchmark = result;
    state.benchmarkWarning = "";
    // An interrupted benchmark may have inventoried the GPU without testing it.
    if (result.hardware && result.status === "completed") {
      state.hardware = result.hardware;
      updateMachine();
    }
    if (state.page === "setup") {
      if (result.status !== "running") render();
      else if ($("#benchmark-panel")) {
        const panel = $("#benchmark-panel");
        const scroll = $(".bench-results")?.scrollLeft || 0;
        const focused = document.activeElement?.id;
        const open = $(".bench-method")?.open;
        panel.outerHTML = benchmarkPanel();
        if ($(".bench-results")) $(".bench-results").scrollLeft = scroll;
        if (open && $(".bench-method")) $(".bench-method").open = true;
        if (focused === "stop-benchmark") $("#stop-benchmark")?.focus({preventScroll:true});
      }
    }
  } catch (e) {
    if (seq !== benchmarkRequest) return;
    state.benchmarkWarning = e.message;
    if (action) error(e);
  } finally {
    if (seq === benchmarkRequest) {
      benchmarkPending = false;
      syncRunButtons();
      syncQueueSelection();
      syncBenchmark();
      if (benchmarkBusy() || state.benchmarkWarning)
        benchmarkTimer = setTimeout(() => benchmarkRequestStatus(),state.benchmarkWarning ? 4000 : 750);
    }
  }
}

function initBenchmark() {
  document.addEventListener("click", e => {
    if (e.target.closest("#stop-benchmark")) benchmarkRequestStatus("stop");
    if (e.target.closest("#download-benchmark"))
      downloadLocal("deer-studio-benchmark.json", JSON.stringify(state.benchmark,null,2), "application/json");
  });
  document.addEventListener("input", e => {
    if (e.target.id === "benchmark-hours") $("#benchmark-estimate").textContent = estimateBenchmark(e.target.valueAsNumber);
  });
  benchmarkRequestStatus();
}
