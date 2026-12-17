"use strict";

const timeIndexScript = new URL(document.currentScript.src);
timeIndexScript.pathname = "/static/field_slice_worker.js";
let fileTime = null;

function resetFileTime() {
  if (!fileTime) return;
  clearTimeout(fileTime.timer);
  fileTime.worker?.terminate();
  fileTime = null;
  $("#modal").removeEventListener("close", resetFileTime);
  $("#index-picker")?.replaceChildren();
  const prompt = $("#index-choice .index-prompt");
  if (prompt) prompt.hidden = false;
  const submit = $('#modal [data-action="import"]');
  if (submit) submit.disabled = false;
}

async function chooseFileTime() {
  resetFileTime();
  const input = $("#drop");
  const file = input.selection?.allowed[0];
  if (!file || input.selection.allowed.length !== 1) throw Error("Select a single text recording.");
  if (Number($("#from").value || 1) !== 1 || $("#to").value) {
    $("#import-options").open = true;
    throw Error("Reset the first row to 1 and clear the last row before choosing a time interval.");
  }
  if (!$("#rate").checkValidity()) {
    $("#import-options").open = true;
    $("#rate").reportValidity();
    return;
  }
  const picker = $("#index-picker");
  const current = fileTime = { file, serial: 0 };
  const active = () => fileTime === current && input.isConnected && $("#modal").open;
  const fail = (message) => {
    if (!active()) return;
    resetFileTime();
    error(Error(message));
  };
  $("#modal").addEventListener("close", resetFileTime);
  $("#modal .error").hidden = true;
  $("#index-choice .index-prompt").hidden = true;
  $('#modal [data-action="import"]').disabled = true;
  picker.innerHTML = `<div class="row"><strong>Scan recording clock</strong>
    <button type="button" class="text" id="slice-cancel">Cancel scan</button></div>
    <progress aria-label="Read local file" max="${file.size}" value="0"></progress>
    <small role="status">Reading in your browser. Only the chosen data rows will be imported.</small>`;
  $("#slice-cancel").onclick = resetFileTime;
  picker.scrollIntoView({ block: "nearest" });
  try {
    const layout = await readColumnMapping(file);
    if (!active()) return;
    if (!layout.fields) throw Error("Use the standard import for binary recordings.");
    const worker = current.worker = new Worker(timeIndexScript);
    worker.onerror = () => fail("Could not read the file locally. Try the standard import.");
    worker.onmessage = ({ data }) => {
      if (!active()) return;
      if (data.type === "error") fail(data.message);
      else if (data.type === "progress") {
        picker.querySelector("progress").value = data.bytes;
        picker.querySelector("small").textContent =
          `${sizeText(data.bytes)} of ${sizeText(file.size)} scanned locally · ${fmt(data.rows)} rows`;
      } else if (data.type === "ready") renderFileTime(current, data, input);
      else if (data.type === "range" && data.id === current.serial) current.accept(data);
    };
    worker.postMessage({ type: "index", file, layout, rate: Number($("#rate").value) });
  } catch (err) {
    fail(err.message);
  }
}

function renderFileTime(current, info, input) {
  const { file, worker } = current;
  const { first, stop, last, step } = info;
  const span = stop - first;
  const picker = $("#index-picker");
  const iso = (value) => new Date(value).toISOString().slice(0, step === 1000 ? 19 : 23);
  const clock = info.synthetic ? "Source Hz · synthetic clock" : info.utc ? "UTC" : "Logger clock";
  const temporal = `type="datetime-local" min="${iso(first)}" max="${iso(stop)}" step="${step / 1000}"`;
  picker.innerHTML = `<div class="row"><strong>Choose a time interval</strong>
    <button type="button" id="slice-cancel" class="text">Clear time filter</button></div>
    <small>${clock} · ${fmt(info.rows)} rows · ${fmt(span / 3600000)} hours elapsed
      ${info.breaks ? " · " + fmt(info.breaks) + " jumps over 1 min" : ""}</small>
    <div class="slice-bounds"><span>${iso(first).replace("T", " ")}</span><span>${iso(last).replace("T", " ")}</span></div>
    <div class="slice-track"><div></div></div>
    <label class="slice-move">Move interval<input id="slice-position" type="range" min="0" step="${step}"></label>
    <div class="slice-fields">
      <label>From, inclusive<input id="slice-start" ${temporal}></label>
      <label>Until, exclusive<input id="slice-stop" ${temporal}></label>
    </div>
    <div class="actions slice-presets">
      ${[[15,"15 min"], [60,"1 h"], [360,"6 h"], [1440,"1 day"], [0,"Entire file"]].map(
        ([n, name]) => `<button type="button" data-minutes="${n}">${name}</button>`).join("")}
    </div>
    <small>End excludes the next sample. The full extent includes one estimated final sample interval.
      ${step === 1000 ? "Keep whole seconds together to reconstruct fractional times." : ""}
      ${info.synthetic ? "Time is relative to 1 January 1970. Gaps cannot be detected." : ""}</small>
    <div class="row slice-apply"><strong role="status" id="slice-total"></strong>
      <button id="slice-import" type="button" class="primary" disabled>${icon("up")}Import interval</button></div>`;
  const from = $("#slice-start"), until = $("#slice-stop"), move = $("#slice-position");
  const summary = $("#slice-total"), submit = $("#slice-import"), bar = $(".slice-track div");
  const update = () => {
    const id = ++current.serial;
    clearTimeout(current.timer);
    submit.disabled = true;
    current.selection = null;
    const start = from.valueAsNumber, end = until.valueAsNumber;
    const valid = start < end && start >= first && end <= stop && from.validity.valid && until.validity.valid;
    move.disabled = !valid || end - start === span;
    bar.hidden = !valid;
    if (!valid) {
      summary.textContent = "Choose an increasing interval within the recording.";
      return;
    }
    const duration = end - start;
    move.max = span - duration;
    move.value = start - first;
    bar.style.left = (start - first) / span * 100 + "%";
    bar.style.width = duration / span * 100 + "%";
    summary.textContent = "Finding boundary rows…";
    current.timer = setTimeout(() => worker.postMessage({ type: "range", id, start, end }), 100);
  };
  const set = (value, length) => {
    const start = Math.max(first, Math.min(value, stop - length));
    from.value = iso(start);
    until.value = iso(Math.min(start + length, stop));
    update();
  };
  current.accept = ({ left, right }) => {
    const rows = right.row - left.row;
    if (rows < 2) {
      summary.textContent = "Fewer than two samples. Choose another interval.";
      return;
    }
    current.selection = { left, right };
    const size = right.pos - left.pos + info.header;
    const seconds = (until.valueAsNumber - from.valueAsNumber) / 1000;
    const bytes = size < 1024 ** 2 ? fmt(size / 1024) + " KiB" : sizeText(size);
    summary.textContent = `Rows ${fmt(left.row + 1)}–${fmt(right.row)} · ${fmt(rows)} samples · ${seconds < 60 ? fmt(seconds) + " s" : time(seconds)} · ${bytes}`;
    submit.disabled = false;
  };
  $("#slice-cancel").onclick = resetFileTime;
  from.oninput = until.oninput = update;
  move.oninput = () => set(first + Number(move.value), until.valueAsNumber - from.valueAsNumber);
  for (const button of $$(".slice-presets button")) {
    button.onclick = () => set(from.valueAsNumber || first, Number(button.dataset.minutes) * 60000 || span);
  }
  submit.onclick = () => {
    if (!current.selection || fileTime !== current || input.selection.allowed[0] !== file) return;
    const { left, right } = current.selection;
    const params = new URLSearchParams({
      start: 0, slice_offset: left.row, slice_size: file.size, slice_modified: file.lastModified,
      folder_ids: $("#folder-ids").checked, paper: $("#paperCodes").checked,
    });
    if ($("#rate").value) params.set("rate", $("#rate").value);
    const part = new File([file.slice(0, info.header), file.slice(left.pos, right.pos)], file.name,
      { type: file.type, lastModified: file.lastModified });
    if (file.webkitRelativePath) Object.defineProperty(part, "webkitRelativePath", { value: file.webkitRelativePath });
    resetFileTime();
    prepareQueue({ files: [part], allowed: [part], total: part.size }, params, null, input.testModel).catch(error);
  };
  set(first, Math.min(span, 3600000));
  picker.scrollIntoView({ block: "nearest" });
}
