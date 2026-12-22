"use strict";

const partName = (src) =>
  src.name + (src.part_count > 1 ? ` · part ${src.part_index}/${src.part_count}` : "");
const sizeText = (bytes) =>
  bytes >= 1024 ** 3 ? fmt(bytes / 1024 ** 3) + " GiB" : fmt(bytes / 1024 ** 2) + " MiB";
const filePath = (f) => f.webkitRelativePath || f.name;
const streamableSelection = files => files.reduce((sum, file) => sum + file.size, 0) >= 32 * 1024 ** 2;

// Preview the chosen file with the same reader that prepares the samples.
// Only send the first text line or a bounded binary prefix, even for a folder.
async function readColumnMapping(file) {
  const params = new URLSearchParams({ name: file.name, paper: $("#paperCodes").checked, thumb: $("#thumb").checked });
  if ($("#rate").value && $("#rate").validity.valid) params.set("rate", $("#rate").value);
  const bytes = new Uint8Array(await file.slice(0, 65536).arrayBuffer());
  const binary = /\.(raw|bin)$/i.test(file.name) || bytes.subarray(0, 1024).includes(0);
  const newline = bytes.indexOf(10);
  if (!binary && newline < 0 && file.size > bytes.length) throw Error("The header exceeds 64 KiB.");
  const limit = binary ? 1024 : newline < 0 ? bytes.length : newline + 1;
  return api("field/column-mapping?" + params, "POST", file.slice(0, limit), true);
}

function clockAudit(src) {
  const a = src.clock_audit;
  if (!a) return "";
  return `<div class="mapping-note"><b>Whole-second timestamps</b> · Fractions reconstructed in source order
    ${a.method === "observed_counts" ? "from the number of samples in each second" : "at the specified source rate"}.
    Nominal ${fmt(a.nominal_hz)} Hz · maximum ${fmt(a.max_rows_per_second)} rows/s ·
    ${fmt(a.dense_seconds)} dense seconds · ${fmt(a.overlap_seconds)} possible bookmark overlaps.
    ${a.examples.length ? `<details><summary>Check original rows</summary>${a.examples.map(e =>
      `<p>${esc(e.timestamp)} · ${esc(e.reason)} · ${fmt(e.rows)} samples · rows ${fmt(e.first_row)}–${fmt(e.last_row)}</p>`).join("")}</details>` : ""}
    </div>`;
}

function mappingTable(src, context) {
  if (!src.column_mapping?.length)
    return '<p class="mapping-note">This import predates the column audit. Import the recording again to verify the exact source fields.</p>';
  const ignored = src.ignored_columns || [];
  const rows = [...src.column_mapping, ...ignored].sort((a, b) => (a.index ?? Infinity) - (b.index ?? Infinity));
  const fields = rows.map((entry) => {
    const { index, source, target, unit, note } = entry;
    const selected = context === "selection" && (target === "vedba" || target === "vedba_ddmt")
      && (state.page === "training" || state.vedbaSource !== "ddmt" ? target === "vedba" : target === "vedba_ddmt");
    const name = target ? `<code>${esc(target)}</code>` : '<span class="mapping-skip">Ignored</span>';
    return `<tr class="${target ? "" : "mapping-ignored"}">
      <td>${index == null ? "–" : esc(index)}</td><td>${esc(source || "Derived")}</td>
      <td>${name}${selected ? '<span class="mapping-use">Selected</span>' : ""}</td>
      <td>${esc(unit || "–")}</td><td>${esc(note)}</td></tr>`;
  });
  const delimiter = { "\t": "Tab", ",": "Comma", ";": "Semicolon" }[src.separator];
  const count = new Set(rows.map((r) => r.index).filter((i) => i != null)).size;
  const detail = [src.format, delimiter, src.rate_hz ? rates(src) : "",
    count ? fmt(count) + " source columns" : "", fmt(ignored.length) + " ignored"];
  if (src.needs_thumb) detail.push("Confirm Thumb hardware");
  if (src.supplied_vedba)
    detail.push(src.deferred || src.ddmt_available == null ? "DDMT VeDBA detected · values unchecked"
      : src.ddmt_available ? "DDMT VeDBA available" : "DDMT VeDBA unusable");
  if (src.needs_id) detail.push("Confirm the animal ID");
  return `<div class="mapping-meta">${detail.filter(Boolean).map((s) => `<span>${esc(s)}</span>`).join("")}</div>
    ${clockAudit(src)}
    ${src.deferred ? '<p class="mapping-note">Clock indexed. Studio checks sensor values and computes features block by block during inference.</p>' : ""}
    <div class="mapping-scroll" tabindex="0" role="region" aria-label="Source fields and transformations">
      <table><thead><tr><th scope="col">#</th><th scope="col">Source field</th><th scope="col">Studio field</th>
      <th scope="col">Unit</th><th scope="col">Interpretation</th></tr></thead><tbody>${fields.join("")}</tbody></table>
    </div>
    ${context === "selection" && state.labels ? `<div class="mapping-note">Labels from <b>${esc(state.labels.name)}</b> replace embedded labels for this run.</div>` : ""}`;
}

// Group repeated ranges and split parts before building the selector. Render
// only one part's table, so the number of DOM rows is bounded by the header.
const mappingGroups = new Map();
function mappingAudit(list = sources(), context = "selection") {
  const groups = new Map();
  for (const src of list) {
    if (!src || src.synthetic) continue;
    const key = src.group_id || src.id || src.name;
    if (!groups.has(key)) groups.set(key, new Map());
    groups.get(key).set(src.id || src.part_index, src);
  }
  if (!groups.size) return "";
  const files = Array.from(groups.values(), (group) =>
    [...group.values()].sort((a, b) => a.part_index - b.part_index));
  mappingGroups.set(context, files);
  const picker = files.length > 1
    ? `<label>Recording<select class="mapping-source">${files.map(([src], i) => option(i, src.name, 0)).join("")}</select></label>`
    : `<strong>${esc(files[0][0].name)}</strong>`;
  return `<details class="mapping-audit" data-mapping="${esc(context)}" ${context === "report" ? "open" : ""}>
    <summary>Column mappings <small>${fmt(files.length)} recording${files.length === 1 ? "" : "s"} · source fields, units and exclusions</small></summary>
    <div class="mapping-tools">${picker}<div class="mapping-parts">${mappingParts(files[0])}</div></div>
    <div class="mapping-content">${mappingTable(files[0][0], context)}</div>
  </details>`;
}
function mappingParts(parts) {
  if (parts.length === 1 && !(parts[0].part_count > 1)) return "";
  return `<label>Recording part<select class="mapping-part">${parts.map((src, i) =>
    option(i, `Part ${src.part_index} · rows ${fmt(src.source_start + 1)}–${fmt(src.source_start + src.source_rows)}`, 0)).join("")}</select></label>`;
}
document.addEventListener("change", (e) => {
  const audit = e.target.closest(".mapping-audit[data-mapping]");
  if (!audit) return;
  const context = audit.dataset.mapping;
  const parts = mappingGroups.get(context)[audit.querySelector(".mapping-source")?.value || 0];
  if (e.target.matches(".mapping-source")) audit.querySelector(".mapping-parts").innerHTML = mappingParts(parts);
  const src = parts[audit.querySelector(".mapping-part")?.value || 0];
  audit.querySelector(".mapping-content").innerHTML = mappingTable(src, context);
});

// Retain distinct mapping decisions once per file, with the affected part
// numbers. Value checks can change the accepted channels between parts.
function mappingProfiles(parts) {
  const profiles = new Map();
  for (const { format, column_mapping, ignored_columns, supplied_vedba, ddmt_available, part_index } of parts) {
    const profile = { format, column_mapping, ignored_columns, supplied_vedba, ddmt_available };
    const key = JSON.stringify(profile);
    if (!profiles.has(key)) profiles.set(key, { ...profile, parts: [] });
    profiles.get(key).parts.push(part_index || 1);
  }
  return [...profiles.values()];
}

function selectedSummary(list) {
  const files = new Set(list.map((s) => s.group_id || s.id));
  const rows = state.ranges.reduce((n, r) => n + r.last - r.first + 1, 0);
  return `<div class="source"><div class="file-icon">${icon("folder")}</div><div class="source-info">
    <div><strong title="${esc(files.size === 1 ? list[0].name : "")}">${files.size === 1 ? esc(list[0].name) : fmt(files.size) + " recordings"}</strong></div>
    <small>${fmt(rows)} source rows · ${list.every((s) => s.has_mag) ? "Acc + Mag" : "Acc only available for all"}</small>
    <button class="text" data-action="ranges">Review data &amp; ranges ${icon("more")}</button></div></div>`;
}
function importNote() {
  const report = state.lastImport;
  if (!report) return "";
  const ok = report.filter((r) => r.parts),
    skipped = report.length - ok.length;
  return `<div class="row import-note ${skipped ? "attention" : ""}">
   <span>Last import · ${fmt(ok.length)} file${ok.length === 1 ? "" : "s"} · ${fmt(ok.reduce((n, r) => n + r.source_rows, 0))} ${ok.some(r => r.deferred) ? "indexed" : "source"} rows${skipped ? " · " + fmt(skipped) + " skipped" : ""}</span>
   ${button("report", "Import report", "file", "text")}</div>`;
}
function importReport() {
  const sourcesById = new Map(state.history.sources.map((s) => [s.id, s]));
  const imported = state.lastImport.flatMap((r) => (r.source_ids || []).map((id) => sourcesById.get(id)));
  dialog(
    "Import report",
    `<p>Only successfully imported recordings were added. Reopen saved files from Run history. Check animal IDs before training.</p>
    ${mappingAudit(imported, "report")}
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
  <div id="index-choice" hidden>
    <div class="index-prompt"><button type="button" id="index-file" data-action="index-file">${icon("clock")}Choose dates first</button>
      <div><strong hidden>Recommended for large files</strong><small>Read the calendar locally and import just the interval you need.</small></div>
    </div>
    <div id="index-picker"></div>
  </div>
  <div class="import-layout"><div class="import-inputs">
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
  <p>${testModel || ["inference","predict"].includes(state.page)
    ? "Large text recordings open a calendar first. For the whole file, skip the scan and prepare sensor data in blocks as the model runs."
    : "Studio checks disk space and splits large files automatically."} Select up to 1,024 files. Keep at least 1 GiB free beyond the space needed for local copies, tables and exports.</p>
  <label class="check" id="folder-choice" hidden><input type="checkbox" id="folder-ids">Use the immediate subfolder as the animal ID where the file has none</label>
  <label class="check"><input type="checkbox" id="paperCodes"> Interpret Marked event using the paper’s deer codes (0–8)</label>
  <details id="import-options"><summary>Source rate, row interval &amp; binary settings</summary>
    <div class="fields">
      <label>Source Hz<input id="rate" placeholder="Auto" type="number" min="1" max="1000" step="any"></label>
      <label>First data row<input type="number" id="from" min="1" value="1"></label>
      <label>Last data row<input id="to" type="number" placeholder="End" min="1"></label>
    </div>
    <p>Settings apply to each file. Enter the rate for data without timestamps. Measured rates of 9–11 Hz are retained. Studio calculates VeDBA from the original axes for training and by default for inference.</p>
    <label class="check"><input type="checkbox" id="thumb"> I confirm Thumb hardware for SPA binary data</label>
    <p>Binary support is experimental. Use RS .raw, DDMT acceleration exports or Thumb SPA 32 GB.</p>
  </details>
  </div><div id="mapping-preview" hidden></div></div>
  <div class="actions">${button("import", "Import files", "up", "primary run")}${state.scope === "study" ? button("sample", "Use paper example") : ""}</div>`,
  );
  $("#drop").testModel = testModel;
  const preview = $("#mapping-preview");
  let pending = 0;
  function setIndexChoice(enabled, size) {
    const large = enabled && size >= 32 * 1024 ** 2;
    $("#index-choice").hidden = !enabled;
    $("#index-choice strong").hidden = !large;
    $("#index-file").classList.toggle("primary", large);
    const submit = $('#modal [data-action="import"]');
    submit.classList.toggle("primary", !large);
    submit.innerHTML = icon("up") + (enabled ? "Import without time filter" : "Import files");
  }
  async function inspectHeader() {
    const request = ++pending;
    const file = $("#drop")?.selection?.allowed[preview.querySelector("select")?.value || 0];
    const body = preview.querySelector(".mapping-content");
    if (!file || !body) return;
    body.textContent = "Reading source fields…";
    try {
      const info = await readColumnMapping(file);
      if (request !== pending || !body.isConnected) return;
      body.innerHTML = mappingTable(info, "preview");
      if (!info.fields && !fileTime) setIndexChoice(false, file.size);
    } catch (err) {
      if (request === pending && body.isConnected) body.textContent = err.message;
    }
  }
  function previewMappings(files) {
    preview.hidden = !files.length;
    preview.replaceChildren();
    if (!files.length) return;
    preview.innerHTML = `<details class="mapping-audit" open>
      <summary>Column mapping preview <small>Studio checks sample values during import</small></summary>
      <div class="mapping-tools">${files.length > 1
        ? `<label>Recording<select>${files.map((file, i) => option(i, filePath(file), 0)).join("")}</select></label>`
        : `<strong>${esc(filePath(files[0]))}</strong>`}</div>
      <div class="mapping-content" role="status"></div></details>`;
    preview.onchange = inspectHeader;
    inspectHeader();
  }
  for (const el of $$("#import-options input, #paperCodes")) {
    el.oninput = () => resetFileTime();
    el.onchange = () => {
      if (["paperCodes", "rate", "thumb"].includes(el.id)) inspectHeader();
    };
  }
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
      `${fmt(allowed.length)} file${allowed.length === 1 ? "" : "s"} · ${sizeText(total)}${files.length === allowed.length ? "" : ` · ${fmt(files.length - allowed.length)} other files skipped`} ${message}`;
    $(".error").hidden = true;
    $("#folder-choice").hidden = !allowed.some((f) => filePath(f).split("/").length > 2);
    $("#folder-ids").checked = false;
    $("#import-options").open = allowed.some((f) => /\.(bin|col|raw)$/i.test(f.name));
    resetFileTime();
    $("#drop").selection = { files, allowed, total, message };
    const canIndex = (testModel || ["inference", "predict"].includes(state.page))
      && !message && allowed.length > 0 && allowed.every(f => /\.(csv|txt|tsv|col)$/i.test(f.name));
    setIndexChoice(canIndex, total);
    previewMappings(message ? [] : allowed);
    if (canIndex && (streamableSelection(allowed) || allowed.length > 1)
        && Number($("#from").value || 1) === 1 && !$("#to").value) {
      chooseFileTime().catch(error);
      $("#index-choice").scrollIntoView({block: "start"});
    }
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
  const inferenceImport = !studyTarget && (testModel || ["inference", "predict"].includes(state.page));
  const large = inferenceImport && streamableSelection(selection.allowed);
  const stream = file => large && /\.(csv|txt|tsv|col)$/i.test(file.name);
  const batch = { stop: false, streaming: selection.allowed.some(stream) };
  state.importing = batch;
  $("#modal").close();
  $("#dialog-body").replaceChildren();
  render();
  const supported = new Set(selection.allowed);
  const report = selection.files
    .filter((f) => !supported.has(f))
    .map((f) => ({ path: filePath(f), detail: "Unsupported format or hidden file." }));
  report.push(...(selection.skipped || []));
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
    status.innerHTML = `<div class="row"><strong>${batch.stop ? "Stopping after this file" : (stream(queue[current]) ? "Indexing " : "Preparing ") + fmt(current + 1) + " of " + fmt(queue.length)} · ${esc(filePath(queue[current]))}</strong>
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
        stage(`${stream(queue[ix]) ? "Reading timestamps" : "Preparing"} · ${fmt(status.parts)} parts complete`, status.rows, status.total_rows, fmt);
      else update(stream(queue[ix]) ? "Indexing time and recording boundaries…" : "Reading samples and computing VeDBA…");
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
      const fileParams = new URLSearchParams(params);
      if (stream(file)) fileParams.set("stream", "true");
      if (studyTarget) fileParams.set("study_id", file.studyId);
      else fileParams.set("name", path);
      for (const [key, value] of Object.entries(file.sliceMeta || {})) fileParams.set(key, value);
      try {
        if (!file.size) throw Error("Empty recording.");
        const received = await api("field/sources?" + fileParams, "POST", studyTarget ? undefined : file, true);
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
          source_rows: parts.reduce((n, s) => n + s.source_rows, 0),
          detail,
          source_ids: parts.map((s) => s.id),
          sha256: parts[0].sha256,
          deferred: parts.some(s => s.deferred),
          clock_audits: parts.filter(s => s.clock_audit).map(s => ({ part: s.part_index, ...s.clock_audit })),
          column_profiles: mappingProfiles(parts),
        });
        log(`${path} · ${parts.length} parts · ${fmt(rows)} ${parts[0].deferred ? "indexed" : "prepared"} rows · ${detail}`);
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
  return `<section class="panel"><h2>Saved imports${fieldHelp("saved", "Saved imports")}</h2><p>Reopen a folder or a group of files in the original order. This replaces the current selection. Open a saved analysis above to restore later edits to animal IDs and ranges.</p>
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
