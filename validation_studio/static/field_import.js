"use strict";

const partName = (src) =>
  src.name + (src.part_count > 1 ? ` · part ${src.part_index}/${src.part_count}` : "");
const sizeText = (bytes) =>
  bytes >= 1024 ** 3 ? fmt(bytes / 1024 ** 3) + " GiB" : fmt(bytes / 1024 ** 2) + " MiB";
const filePath = (f) => f.webkitRelativePath || f.name;
function selectedSummary(list) {
  const files = new Set(list.map((s) => s.group_id || s.id));
  const rows = state.ranges.reduce((n, r) => n + r.last - r.first + 1, 0);
  return `<div class="source"><div class="file-icon">${icon("folder")}</div><div class="source-info">
    <div><strong>${fmt(files.size)} recording${files.size === 1 ? "" : "s"}</strong><span class="tag">${fmt(list.length)} ranges</span></div>
    <small>${fmt(rows)} source rows · ${list.every((s) => s.has_mag) ? "Acc + Mag" : "Acc only available for all"}</small>
    <button class="text" data-action="ranges">Review data &amp; ranges ${icon("more")}</button></div></div>`;
}
function importNote() {
  const report = state.lastImport;
  if (!report) return "";
  const ok = report.filter((r) => r.parts),
    skipped = report.length - ok.length;
  return `<div class="row import-note ${skipped ? "attention" : ""}">
   <span>Last import · ${fmt(ok.length)} files · ${fmt(ok.reduce((n, r) => n + r.parts, 0))} parts · ${fmt(ok.reduce((n, r) => n + r.rows, 0))} prepared rows${skipped ? " · " + fmt(skipped) + " skipped" : ""}</span>
   ${button("report", "Import report", "file", "text")}</div>`;
}
function importReport() {
  dialog(
    "Import report",
    `<p>Only successfully prepared recordings were added. Reopen saved files from Run history. Check animal IDs before training.</p>
    <div class="report-list">${state.lastImport
      .map(
        (r) => `<div><strong>${esc(r.path)}</strong>
      <p>${r.parts ? `${fmt(r.parts)} parts · ${fmt(r.rows)} rows · ` : "Skipped · "}${esc(r.detail)}</p></div>`,
      )
      .join("")}</div>
    <div class="actions">${button("download-report", "Download report", "down")}${button("dismiss", "Close")}</div>`,
  );
}
function downloadReport() {
  downloadLocal("import_report.json", JSON.stringify(state.lastImport, null, 2), "application/json");
}
function downloadLocal(filename, contents, type) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([contents], { type }));
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
function uploadPanel(testModel = null) {
  dialog(
    testModel ? "Test a local model" : "Import recordings",
    `<p>${testModel ? `Choose recordings from independent animals for model ${esc(testModel.slice(0, 7))}. These files replace the current selection. Add a new label CSV afterwards if needed.` : "Choose individual files or a folder with subfolders. Your recordings stay on this computer."}</p>
  <div class="drop" id="drop">
    <b>Drop files here or select a folder</b>
    <span>DDMT CSV, TXT, TSV, COL or supported Wildbyte binary</span>
    <div class="actions">
      <button id="pick-files" type="button">${icon("file")}Choose files</button>
      <button id="pick-folder" type="button">${icon("folder")}Choose folder</button>
    </div>
    <input id="upload" hidden multiple type="file" accept=".csv,.txt,.tsv,.col,.raw,.bin">
    <input id="folder" hidden type="file" webkitdirectory multiple>
    <span id="chosen" role="status"></span>
  </div>
  <p>Studio checks disk space and splits large files automatically. Select up to 1,024 files. Keep at least 1 GiB free beyond the space needed for local copies, tables and exports.</p>
  <label class="check" id="folder-choice" hidden><input type="checkbox" id="folder-ids">Use the immediate subfolder as the animal ID where the file has none</label>
  <label class="check"><input type="checkbox" id="paperCodes"> Interpret Marked event using the paper’s deer codes (0–8)</label>
  <details id="import-options"><summary>Source rate, row interval &amp; binary settings</summary>
    <div class="fields">
      <label>Source Hz<input id="rate" placeholder="Auto" type="number" min="1" max="1000" step="any"></label>
      <label>First data row<input type="number" id="from" min="1" value="1"></label>
      <label>Last data row<input id="to" type="number" placeholder="End" min="1"></label>
    </div>
    <p>Settings apply to each file. Enter the rate for data without timestamps. Measured rates of 9–11 Hz are retained. Studio derives VeDBA and features from raw axes.</p>
    <label class="check"><input type="checkbox" id="thumb"> I confirm Thumb hardware for SPA binary data</label>
    <p>Binary support is experimental. Use RS .raw, DDMT acceleration exports or Thumb SPA 32 GB.</p>
  </details>
  <div class="actions">${button("import", "Import files", "up", "primary run")}${state.scope === "study" ? button("sample", "Use paper example") : ""}</div>`,
  );
  $("#drop").testModel = testModel;
  const accept = (files) => {
    if (!files.length) return;
    const allowed = files.filter(
      (f) =>
        /\.(csv|txt|tsv|col|bin|raw)$/i.test(f.name) &&
        !filePath(f)
          .split("/")
          .some((p) => p.startsWith(".")),
    );
    const total = allowed.reduce((sum, f) => sum + f.size, 0);
    const message =
      allowed.length > 1024
        ? "Select at most 1,024 supported files per import."
        : "";
    $("#chosen").textContent =
      `${fmt(allowed.length)} files · ${sizeText(total)}${files.length === allowed.length ? "" : ` · ${fmt(files.length - allowed.length)} other files skipped`} ${message}`;
    $(".error").hidden = true;
    $("#folder-choice").hidden = !allowed.some((f) => filePath(f).split("/").length > 2);
    $("#folder-ids").checked = false;
    $("#import-options").open = allowed.some((f) => /\.(bin|col|raw)$/i.test(f.name));
    $("#drop").selection = { files, allowed, total, message };
  };
  for (const [selector, input] of [
    ["#pick-files", "#upload"],
    ["#pick-folder", "#folder"],
  ]) {
    $(selector).onclick = () => $(input).click();
    $(input).onchange = () => accept([...$(input).files]);
  }
  $("#drop").ondragover = (e) => e.preventDefault();
  $("#drop").ondrop = (e) => {
    e.preventDefault();
    if ([...e.dataTransfer.items].some((item) => item.webkitGetAsEntry?.()?.isDirectory)) {
      error(Error("Use Choose folder to include all files and nested folders."));
      return;
    }
    accept([...e.dataTransfer.files]);
  };
}
async function importFiles() {
  const selection = $("#drop").selection;
  if (!selection?.allowed.length) throw Error("Choose at least one supported recording.");
  if (selection.message) throw Error(selection.message);
  if (state.importing || state.active) throw Error("Wait for the active job to finish.");
  for (const el of $$("#import-options input"))
    if (!el.validity.valid) {
      $("#import-options").open = true;
      el.reportValidity();
      return;
    }
  const start = Number($("#from").value || 1) - 1;
  if ($("#to").value && Number($("#to").value) <= start)
    throw Error("Last data row must be at or after the first.");
  const params = new URLSearchParams({ paper: $("#paperCodes").checked, thumb: $("#thumb").checked, start });
  if ($("#rate").value) params.set("rate", $("#rate").value);
  if ($("#to").value) params.set("stop", $("#to").value);
  params.set("folder_ids", $("#folder-ids").checked);
  return prepareQueue(selection, params, null, $("#drop").testModel);
}

async function prepareQueue(selection, params, studyTarget = null, testModel = null) {
  if (state.importing || state.active) throw Error("Wait for the active job to finish.");
  if (studyTarget) selectWorkspace(scopeFor(studyTarget));
  const previous = state.ranges;
  const replaceDemo = !sample() && sources().some((s) => s.synthetic);
  if (studyTarget || testModel || replaceDemo) state.ranges = [];
  params.set("collection", crypto.randomUUID().replaceAll("-", ""));
  const batch = { stop: false };
  state.importing = batch;
  $("#modal").close();
  $("#dialog-body").replaceChildren();
  render();
  const supported = new Set(selection.allowed);
  const report = selection.files
    .filter((f) => !supported.has(f))
    .map((f) => ({ path: filePath(f), detail: "Unsupported format or hidden file." }));
  const queue = selection.allowed;
  if (queue[0].webkitRelativePath)
    queue.sort((a, b) => filePath(a).localeCompare(filePath(b), undefined, { numeric: true }));
  const taken = new Map();
  if (!sample())
    sources().forEach((s, i) => {
      if (!s.example) reserve(s, state.ranges[i].first, state.ranges[i].last);
    });
  function reserve(src, first = 1, last = src.source_rows) {
    if (!taken.has(src.sha256)) taken.set(src.sha256, []);
    taken.get(src.sha256).push([src.source_start + first, src.source_start + last]);
  }
  const status = $("#progress");
  let current = 0;
  const update = (detail = "", fraction = null) => {
    if (state.importing !== batch || current >= queue.length) return;
    status.innerHTML = `<div class="row"><strong>${batch.stop ? "Stopping after this file" : "Preparing " + fmt(current + 1) + " of " + fmt(queue.length)} · ${esc(filePath(queue[current]))}</strong>
      ${batch.stop ? "" : button("cancel-import", "Stop after file", "x", "text")}</div>
      <progress aria-label="Current import stage" ${fraction == null ? "" : `max="1" value="${fraction}"`}></progress><small>${esc(detail)}</small>`;
  };
  let pending = false;
  const timer = setInterval(async () => {
    if (pending) return;
    pending = true;
    const ix = current;
    try {
      const status = await api("field/import-status");
      if (ix !== current) return;
      const stage = (label, count, total, display) =>
        update(`${label} · ${display(count)}${total ? " of " + display(total) : ""}`, total ? count / total : null);
      if (status.bytes != null)
        stage("Receiving", status.bytes, status.total_bytes, sizeText);
      else if (status.indexed_bytes != null)
        stage("Indexing rows", status.indexed_bytes, status.total_bytes, sizeText);
      else if (status.total_rows)
        stage(`Preparing · ${fmt(status.parts)} parts complete`, status.rows, status.total_rows, fmt);
      else update("Reading samples and computing VeDBA…");
    } catch {
      /* The upload request reports any connection error. */
    } finally {
      pending = false;
    }
  }, 1500);
  try {
    progress("Importing recordings…");
    $("#progress").scrollIntoView({ block: "nearest" });
    for (; current < queue.length; current++) {
      const file = queue[current],
        path = filePath(file);
      if (batch.stop) {
        report.push({ path, detail: "Stopped by user." });
        continue;
      }
      update();
      if (studyTarget) params.set("study_id", file.studyId);
      else params.set("name", path);
      try {
        if (!file.size) throw Error("Empty recording.");
        const received = await api("field/sources?" + params, "POST", studyTarget ? undefined : file, true);
        const parts = received.parts || [received];
        if (
          parts.some((s) =>
            taken
              .get(s.sha256)
              ?.some(([first, last]) => last > s.source_start && first <= s.source_start + s.source_rows),
          )
        ) {
          for (const s of parts) await api("field/sources/" + s.id, "DELETE");
          throw Error("Identical sensor data already selected. Overlapping copies are excluded.");
        }
        const notes = new Set(),
          rows = parts.reduce((n, s) => n + s.rows, 0);
        for (const src of parts) {
          reserve(src);
          state.history.sources.unshift(src);
          addRange(src);
          notes.add(rates(src));
          for (const w of src.warnings) notes.add(w);
        }
        const detail = Array.from(notes).join(" · ");
        report.push({
          path,
          parts: parts.length,
          rows,
          detail,
          source_ids: parts.map((s) => s.id),
          sha256: parts[0].sha256,
        });
        log(`${path} · ${parts.length} parts · ${fmt(rows)} prepared rows · ${detail}`);
      } catch (err) {
        report.push({ path, detail: err.message });
        log(`${path} · ${err.message}`);
      }
    }
  } finally {
    clearInterval(timer);
    state.importing = null;
    state.lastImport = report;
    progress();
  }
  if (studyTarget) {
    if (report.length !== queue.length || report.some((r) => !r.parts)) {
      state.ranges = previous;
      render();
      importReport();
      error(
        Error(
          "Study selection incomplete. Your previous selection was kept. Check the files below before retrying.",
        ),
      );
      return;
    }
    if (studyTarget === "inference") state.model = "motion-6";
    state.threshold = 0;
    if (studyTarget === "training") {
      state.train.mode = "training";
      state.train.use_mag = true;
      state.train.loao = new Set(queue.map((f) => f.studyId.split("_")[1])).size > 1;
    }
    state.view = null;
    location.hash = studyTarget;
  }
  if (testModel) {
    if (!report.some((r) => r.parts)) {
      state.ranges = previous;
      render();
      importReport();
      return;
    }
    state.model = testModel;
    state.threshold = 0;
    state.view = null;
    state.labels = null;
    location.hash = "predict";
  }
  if (replaceDemo && !report.some((r) => r.parts)) state.ranges = previous;
  else if (studyTarget || replaceDemo) state.labels = null;
  await refreshInput();
  if (!report.some((r) => r.parts))
    error(
      Error(
        `No new recordings were imported. ${report.find((r) => r.path === filePath(queue[0]))?.detail || ""} See Import report for details.`,
      ),
    );
}

function importCollections() {
  const groups = new Map();
  for (const s of state.history.sources) {
    if (!s.collection) continue;
    if (!groups.has(s.collection)) groups.set(s.collection, []);
    groups.get(s.collection).push(s);
  }
  const entries = [...groups.entries()].filter(([, items]) => items.length > 1);
  if (!entries.length) return "";
  return `<section class="panel"><h2>Saved imports</h2><p>Reopen a folder or a group of files in the original order. This replaces the current selection. Open a saved analysis above to restore later edits to animal IDs and ranges.</p>
   ${table(
     ["Folder or first file", "Imported", "Files", "Parts", ""],
     entries.map(([id, items]) => [
       esc(items.at(-1).name.split("/")[0]),
       date(items.at(-1).created),
       fmt(new Set(items.map((s) => s.group_id)).size),
       fmt(items.length),
       button("collection-" + id, "Select all", "folder"),
     ]),
   )}</section>`;
}
