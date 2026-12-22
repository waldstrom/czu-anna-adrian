"use strict";

const timeIndexScript = new URL(document.currentScript.src);
timeIndexScript.pathname = "/static/field_slice_worker.js";
let fileTime = null;

function resetFileTime() {
  if (!fileTime) return;
  clearTimeout(fileTime.timer);
  fileTime.worker?.terminate();
  const { submit, actions, original } = fileTime;
  submit.innerHTML = original;
  submit.removeAttribute("id");
  actions.prepend(submit);
  fileTime = null;
  $("#modal").removeEventListener("close", resetFileTime);
  $("#index-picker")?.replaceChildren();
  const prompt = $("#index-choice .index-prompt");
  if (prompt) prompt.hidden = false;
}

async function chooseFileTime() {
  resetFileTime();
  const input = $("#drop");
  const { allowed, total, message } = input.selection || {};
  if (message || !allowed?.length) throw Error(message || "Select one or more text recordings.");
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
  // Keep the regular whole-file import available throughout the scan.
  // Submitting closes the dialog, terminating the current worker.
  const submit = $('#modal [data-action="import"]');
  const current = fileTime = { files: allowed, info: [], failures: new Map(), serial: 0,
    submit, actions: submit.parentElement, original: submit.innerHTML };
  const active = () => fileTime === current && input.isConnected && $("#modal").open;
  const fail = (message) => {
    if (!active()) return;
    resetFileTime();
    error(Error(message));
  };
  $("#modal").addEventListener("close", resetFileTime);
  $("#modal .error").hidden = true;
  $("#index-choice .index-prompt").hidden = true;
  const whole = allowed.length === 1 ? "entire file" : `all ${fmt(allowed.length)} files`;
  submit.id = "slice-stream";
  submit.innerHTML = icon("up") + `${streamableSelection(allowed) ? "Stream" : "Import"} ${whole}`;
  picker.innerHTML = `<div class="row slice-header"><strong>Building your calendar</strong>
    <button type="button" class="text" id="slice-cancel">Cancel scan</button></div>
    <progress aria-label="Read local files" max="${total}" value="0"></progress>
    <small role="status">Reading in your browser. Only the chosen data rows will be imported.</small>`;
  $("#slice-cancel").onclick = resetFileTime;
  $("#slice-cancel").after(submit);
  picker.scrollIntoView({ block: "nearest" });
  let key = 0, bytes = 0, rows = 0;
  function finished(data) {
    if (!active()) return;
    const file = allowed[key];
    if (data.message) {
      if (allowed.length === 1) return fail(filePath(file) + " · " + data.message);
      current.failures.set(key, data.message);
    } else {
      current.info.push(data);
      rows += data.rows;
    }
    bytes += file.size;
    if (++key < allowed.length) return scan();
    if (!current.info.length)
      return fail(`No recording could be indexed. ${filePath(allowed[0])} · ${current.failures.get(0)}`);
    if (current.info.some(x => x.synthetic) && current.info.some(x => !x.synthetic))
      return fail("Select clockless files separately from dated recordings.");
    renderFileTime(current, input);
  }
  const scan = async () => {
    try {
      const file = allowed[key];
      const layout = await readColumnMapping(file);
      if (!active()) return;
      if (!layout.fields) throw Error("Use the standard import for binary recordings.");
      current.worker.postMessage({ type: "index", key, file, layout, rate: Number($("#rate").value) });
    } catch (err) {
      finished({ message: err.message });
    }
  };
  try {
    const worker = current.worker = new Worker(timeIndexScript);
    worker.onerror = () => fail("Could not read the files locally. Try the standard import.");
    worker.onmessage = ({ data }) => {
      if (!active()) return;
      if (data.type === "ready" || data.type === "error") finished(data);
      else if (data.type === "progress") {
        picker.querySelector("progress").value = bytes + data.bytes;
        picker.querySelector("small").textContent =
          `File ${key+1} of ${allowed.length} · ${sizeText(bytes+data.bytes)} of ${sizeText(total)} scanned locally · ${fmt(rows+data.rows)} rows`;
      } else if (data.type === "range" && data.id === current.serial) current.accept(data);
    };
    await scan();
  } catch (err) {
    fail(err.message);
  }
}

function sliceCalendar(root, info, select) {
  const days = new Map();
  for (const file of info) {
    for (const entry of file.days) {
      const day = days.get(entry.start) || { rows: 0, files: 0, hours: 0 };
      day.files++;
      day.rows += entry.rows;
      day.hours |= entry.hours;
      days.set(entry.start, day);
    }
  }
  const months = [...new Set([...days.keys()].map(t => isoClock(t).slice(0, 7)))].sort();
  let month = 0, anchor = null;
  root.innerHTML = `<div class="slice-month">
      <button type="button" id="slice-previous" aria-label="Previous recorded month">‹</button>
      <select aria-label="Recorded month" id="slice-month">${months.map(m =>
        option(m,dayLabel(Date.parse(m + "-01T00:00Z"),{month:"long",year:"numeric"}),months[0])).join("")}</select>
      <button type="button" id="slice-next" aria-label="Next recorded month">›</button>
    </div><div class="slice-days"></div>
    <div class="slice-guide"><small>Select a day. The green bars mark hours with samples.</small>
    <button type="button" id="slice-extend" aria-pressed="false">Extend selection</button></div>`;
  const previous = $("#slice-previous"), next = $("#slice-next"), jump = $("#slice-month");
  const extend = $("#slice-extend"), grid = root.querySelector(".slice-days");
  let start, end;
  const highlight = (a, b) => {
    start = a;
    end = b;
    for (const cell of grid.querySelectorAll("[data-slice-day]")) {
      const t = +cell.dataset.sliceDay;
      cell.setAttribute("aria-pressed", String(!cell.disabled && a < t + DAY_MS && b > t));
    }
    extend.disabled = !(start < end);
  };
  const show = i => {
    month = i;
    previous.disabled = i === 0;
    next.disabled = i === months.length-1;
    jump.value = months[i];
    const first = Date.parse(months[i] + "-01T00:00Z"), date = new Date(first);
    const until = date.setUTCMonth(date.getUTCMonth()+1);
    const col = (new Date(first).getUTCDay() + 6) % 7 + 1;
    let html = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"].map(day => `<span>${day}</span>`).join("");
    for (let t=first; t<until; t+=DAY_MS) {
      const d = days.get(t), n = new Date(t).getUTCDate();
      const label = isoClock(t).slice(0,10) + (d ? ` · ${d.files} file${d.files===1?"":"s"} · ${fmt(d.rows)} samples` : " · No samples");
      const hours = d ? Array.from({length:24}, (_,h) => d.hours & (1 << h) ?
        `<rect x="${h}" width="1" height="3"/>` : "").join("") : "";
      html += `<button type="button" data-slice-day="${t}" ${d ? "" : "disabled"} title="${label}"
        aria-label="${label}" ${n === 1 ? `style="grid-column:${col}"` : ""}>${n}
        ${d ? `<svg viewBox="0 0 24 3" preserveAspectRatio="none" aria-hidden="true">${hours}</svg>` : ""}</button>`;
    }
    grid.innerHTML = html;
    highlight(start,end);
  };
  previous.onclick = () => show(month-1);
  next.onclick = () => show(month+1);
  jump.onchange = () => show(jump.selectedIndex);
  extend.onclick = () => extend.setAttribute("aria-pressed",String(extend.getAttribute("aria-pressed") !== "true"));
  grid.onclick = e => {
    const cell = e.target.closest("[data-slice-day]");
    if (!cell || cell.disabled) return;
    const day = Number(cell.dataset.sliceDay);
    if (e.shiftKey || extend.getAttribute("aria-pressed") === "true") {
      const from = anchor ?? dayStart(start);
      select(Math.min(from,day),Math.max(from,day)+DAY_MS);
    } else {
      select(day,day+DAY_MS);
      anchor = day;
    }
    extend.setAttribute("aria-pressed","false");
  };
  show(0);
  return (a,b) => {
    anchor = null;
    highlight(a,b);
  };
}

function renderFileTime(current, input) {
  const { files, info, failures, worker } = current;
  const headers = new Map(info.map(d => [d.key, d.header]));
  let first = Math.min(...info.map(d => d.first)), stop = Math.max(...info.map(d => d.stop));
  const last = Math.max(...info.map(d => d.last)), step = Math.max(...info.map(d => d.step));
  first = Math.floor(first/step)*step;
  stop = Math.ceil(stop/step)*step;
  const span = stop - first;
  const picker = $("#index-picker");
  const iso = (value) => isoClock(value).slice(0, step === 1000 ? 19 : 23);
  const clock = info[0].synthetic ? "Source Hz · synthetic clock" : info.every(d => d.utc) ? "UTC" : "Logger clock";
  const sum = key => info.reduce((n,d) => n + d[key], 0);
  const temporal = `type="datetime-local" min="${iso(first)}" max="${iso(stop)}" step="${step / 1000}"`;
  picker.innerHTML = `<div class="row slice-header"><strong>Choose dates to import${fieldHelp("time", "date selection")}</strong>
    <button type="button" id="slice-cancel" class="text">Clear time filter</button></div>
    <small>${clock} · ${fmt(sum("rows"))} rows · ${fmt(span / 3600000)} hours elapsed
      ${sum("breaks") ? " · " + fmt(sum("breaks")) + " jumps over 1 min" : ""}
      ${sum("resets") ? " · " + fmt(sum("resets")) + " clock resets. Select continuous source rows." : ""}</small>
    ${failures.size ? `<small class="slice-warning">${failures.size} of ${files.length} files could not be indexed and will be excluded from the interval. Review them below or import all files.</small>` : ""}
    <div class="slice-layout"><div id="slice-calendar"></div><div class="slice-fine">
    <b>Fine-tune the interval</b>
    <div class="slice-bounds"><span>${iso(first).replace("T", " ")}</span><span>${iso(last).replace("T", " ")}</span></div>
    <div class="slice-track"><div></div></div>
    <label class="slice-move">Move interval<input id="slice-position" type="range" min="0" step="${step}"></label>
    <div class="slice-fields">
      <label>From, inclusive<input id="slice-start" ${temporal}></label>
      <label>Until, exclusive<input id="slice-stop" ${temporal}></label>
    </div>
    <div class="actions slice-presets">
      ${[[15,"15 min"], [60,"1 h"], [360,"6 h"], [1440,"1 day"], [0,"All dates"]].map(
        ([n, name]) => `<button type="button" data-minutes="${n}">${name}</button>`).join("")}
    </div>
    <small>End excludes the next sample. The full extent includes one estimated final sample interval.
      ${step === 1000 ? "Keep whole seconds together to reconstruct fractional times." : ""}
      ${info.some(d => d.utc) && !info.every(d => d.utc) ? "Some files specify UTC offsets. Verify that all clocks refer to the same time zone." : ""}
      ${info[0].synthetic ? "Time is relative to 1 January 1970. Gaps cannot be detected." : ""}</small>
    </div></div>
    <details hidden id="slice-preview"><summary></summary><ul></ul></details>
    <div class="row slice-apply"><strong role="status" id="slice-total"></strong>
      <button id="slice-import" type="button" class="primary" disabled>${icon("up")}Import interval</button></div>`;
  const from = $("#slice-start"), until = $("#slice-stop"), move = $("#slice-position");
  const summary = $("#slice-total"), submit = $("#slice-import"), bar = $(".slice-track div"), preview = $("#slice-preview");
  preview.open = failures.size > 0;
  const highlight = sliceCalendar($("#slice-calendar"),info,(a,b) => {
    from.value = iso(Math.max(first, a));
    until.value = iso(Math.min(stop, b));
    update();
  });
  const update = () => {
    const id = ++current.serial;
    clearTimeout(current.timer);
    submit.disabled = true;
    preview.hidden = true;
    current.selection = null;
    const start = from.valueAsNumber, end = until.valueAsNumber;
    const valid = start < end && start >= first && end <= stop && from.validity.valid && until.validity.valid;
    move.disabled = !valid || end - start === span;
    bar.hidden = !valid;
    highlight(start,end);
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
  current.accept = ({ cuts, message }) => {
    if (message) {
      summary.textContent = message;
      return;
    }
    const byIndex = new Map(cuts.map(c => [c.key,c]));
    const parts = [], skipped = [];
    let rows = 0, size = 0;
    const details = files.map((file,key) => {
      const path = filePath(file);
      const cut = byIndex.get(key), count = cut ? cut.right.row - cut.left.row : 0;
      let detail;
      if (count < 2) {
        detail = failures.get(key) || (count === 0 ? "Outside selected dates" : "Only one sample");
        skipped.push({ path, detail });
      } else {
        parts.push(cut);
        rows += count;
        size += cut.right.pos - cut.left.pos + headers.get(key);
        detail = `Rows ${fmt(cut.left.row + 1)}–${fmt(cut.right.row)}`;
      }
      return `<li>${esc(path)} · ${esc(detail)}</li>`;
    });
    if (files.length > 1) {
      preview.hidden = false;
      preview.querySelector("summary").textContent = `${parts.length} of ${files.length} files in this interval · Review rows`;
      preview.querySelector("ul").innerHTML = details.join("");
    }
    if (!parts.length) {
      summary.textContent = "Fewer than two samples. Choose another interval.";
      return;
    }
    current.selection = { parts, size, skipped };
    const seconds = (until.valueAsNumber - from.valueAsNumber) / 1000;
    const bytes = size < 1024 ** 2 ? fmt(size / 1024) + " KiB" : sizeText(size);
    const label = files.length === 1 ? `Rows ${fmt(parts[0].left.row + 1)}–${fmt(parts[0].right.row)}` : `${parts.length} of ${files.length} files`;
    summary.textContent = `${label} · ${fmt(rows)} samples · ${seconds < 60 ? fmt(seconds) + " s" : time(seconds)} · ${bytes}`;
    submit.disabled = false;
  };
  $("#slice-cancel").onclick = resetFileTime;
  $("#slice-cancel").after(current.submit);
  from.oninput = until.oninput = update;
  move.oninput = () => set(first + Number(move.value), until.valueAsNumber - from.valueAsNumber);
  for (const button of $$(".slice-presets button")) {
    button.onclick = () => set(from.valueAsNumber || first, Number(button.dataset.minutes) * 60000 || span);
  }
  submit.onclick = () => {
    if (!current.selection || fileTime !== current || input.selection.allowed !== files) return;
    const { parts, size, skipped } = current.selection;
    const params = new URLSearchParams({
      start: 0, folder_ids: $("#folder-ids").checked, paper: $("#paperCodes").checked,
    });
    if ($("#rate").value) params.set("rate", $("#rate").value);
    const allowed = parts.map(({key,left,right}) => {
      const file = files[key];
      if (left.row === 0 && right.pos === file.size) return file;
      const part = new File([file.slice(0,headers.get(key)),file.slice(left.pos,right.pos)],file.name,
        { type: file.type, lastModified: file.lastModified });
      if (file.webkitRelativePath) Object.defineProperty(part, "webkitRelativePath", { value: file.webkitRelativePath });
      part.sliceMeta = { slice_offset:left.row, slice_size:file.size, slice_modified:file.lastModified };
      return part;
    });
    const ignored = input.selection.files.filter(f => !files.includes(f));
    resetFileTime();
    prepareQueue({ files: [...allowed,...ignored], allowed, total: size, skipped }, params, null, input.testModel).catch(error);
  };
  set(first, Math.min(span, files.length > 1 ? span : 3600000));
  picker.scrollIntoView({ block: "nearest" });
}
