"use strict";

// Logger dates are wall-clock values. UTC arithmetic keeps days 24 h long
// regardless of the researcher's time zone and daylight-saving changes.
const HOUR_MS = 3600000, DAY_MS = 24 * HOUR_MS;
const isoClock = (ms) => new Date(ms).toISOString().slice(0, 23);
const dayStart = (ms) => Math.floor(ms / DAY_MS) * DAY_MS;
const dayLabel = (ms, options = { day: "numeric", month: "short" }) =>
  new Date(ms).toLocaleDateString("en-GB", { timeZone: "UTC", ...options });
const clockLabel = (ms) => isoClock(ms).replace("T", " ").replace(/\.000$/, "");
const spanText = (ms) => ms < 60000 ? fmt(ms / 1000) + " s" :
  ms < HOUR_MS ? fmt(ms / 60000) + " min" : fmt(ms / HOUR_MS) + " h";

function signalChoice() {
  const available = sources().every((s) => s.ddmt_available);
  const ddmt = state.vedbaSource === "ddmt";
  return `<div class="signal-choice">
    <label for="vedba-source">VeDBA for inference</label>
    <select id="vedba-source" ${state.active || state.importing ? "disabled" : ""}>
      ${option("calculated", "Calculate new VeDBA (for compatibility with pre-trained models)", state.vedbaSource)}
      <option value="ddmt" ${ddmt ? "selected" : ""} ${available ? "" : "disabled"}>Use VeDBA from DDMT</option>
    </select>
    <small class="${ddmt ? "source-warning" : ""}">${ddmt
      ? "DDMT values replace local and context VeDBA predictors. Model training used recalculated values. Check performance against observations."
      : available ? "The original VeDBA is also available. The model uses the selected signal."
        : "DDMT requires a valid, unsmoothed VeDBA column in every import. Check column mappings."}</small>
  </div>`;
}

function timeExplorer(job) {
  if (state.active || state.importing) return "";
  if (sample()) return `<div class="time-start">${button("prepare-time", "Explore by time", "clock")}
    <small>Choose an interval on the example recording before running the model.</small></div>`;
  const indexed = sources().every((s) => s.clock_sha256);
  if (!indexed && !job?.result?.activity)
    return '<p class="note">Re-import older recordings to select inference by time.</p>';
  if (!state.navigator || state.navigator.id !== job?.id)
    state.navigator = new RecordingNavigator(job, indexed);
  return '<section class="panel time-panel" id="time-panel" aria-label="Time explorer"></section>';
}

class RecordingNavigator {
  constructor(job, indexed) {
    this.id = job?.id;
    this.indexed = indexed;
    this.predictions = !!job?.result?.activity;
    this.output = this.predictions;
    const selected = sources();
    this.partial = indexed && selected.some((s,i) =>
      state.ranges[i].first !== 1 || state.ranges[i].last !== s.source_rows);
    this.lo = Math.min(...selected.map(s => s.clock_start ?? localClock(s.start)));
    this.hi = Math.max(...selected.map(s =>
      (s.clock_end ?? localClock(s.end)) + Math.ceil(1000 / (s.median_hz || 10))));
    this.hi = Math.max(this.lo + 1000, this.hi);
    this.source = state.vedbaSource;
    this.session = "";
    this.seq = 0;
    this.resetRange();
  }
  resetRange() {
    const range = this.predictions && state.view.result.interval;
    const session = this.predictions && this.session !== "" && this.sessions?.[+this.session];
    this.left = session ? localClock(session.start) : range?.start ?? this.lo;
    this.right = session ? this.left + Math.ceil(session.seconds * 1000) : range?.stop ?? this.hi;
    if (this.predictions && !session && !range && this.sessions?.length) {
      this.left = Math.min(...this.sessions.map(s => localClock(s.start)));
      this.right = Math.max(...this.sessions.map(s => localClock(s.start) + Math.ceil(s.seconds*1000)));
    }
    this.focus = this.left;
    this.mode = this.right - this.left > DAY_MS ? "rows" : "curve";
    this.metric = this.predictions ? "dominant" : "mean";
    this.fullCurve();
  }
  fullCurve() {
    this.a = this.left;
    this.b = this.right;
  }
  async mount() {
    this.root = $("#time-panel");
    if (!this.root) return;
    const root = this.root;
    root.innerHTML = '<p role="status">Reading recording dates…</p>';
    try {
      if (this.partial) {
        const bounds = await api("field/timeline/bounds", "POST", state.ranges);
        if (!root.isConnected) return;
        this.lo = bounds.start;
        this.hi = bounds.stop;
        this.partial = false;
        this.resetRange();
      }
      if (this.output && !this.sessions) {
        const data = await api("field/jobs/" + this.id + "/activity");
        if (!root.isConnected) return;
        this.sessions = data.sessions;
        this.resetRange();
      }
      await this.load();
    } catch (e) {
      if (root.isConnected) root.innerHTML = `<p role="alert">${esc(e.message)}</p>`;
    }
  }
  geometry() {
    const d = new Date(this.focus);
    if (this.mode === "calendar") {
      const month = d.getUTCMonth(), year = d.getUTCFullYear();
      return [Date.UTC(year, month, 1), Date.UTC(year, month + 1, 1), DAY_MS];
    }
    if (this.mode === "rows") {
      const start = dayStart(this.focus);
      return [start, Math.min(start + 14 * DAY_MS, dayStart(this.right - 1) + DAY_MS), 900000];
    }
    const raw = Math.max(1000, Math.ceil((this.b - this.a) / 550));
    const steps = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200, 14400, 28800, 86400];
    const step = 1000 * (steps.find(s => s * 1000 >= raw) || Math.ceil(raw / DAY_MS) * 86400);
    // Keep the prediction grid aligned with a fractional session start at
    // maximum zoom. Large views align to the minute and five-minute indexes.
    if (step === 1000) {
      const first = this.left + Math.round((this.a-this.left)/step)*step;
      return [first, first + Math.ceil((this.b-this.a)/step)*step, step];
    }
    return [Math.floor(this.a / step) * step, Math.ceil(this.b / step) * step, step];
  }
  async load() {
    const seq = ++this.seq;
    const root = this.root;
    const [start, stop, step] = this.geometry();
    const params = { start, stop, step };
    root.setAttribute("aria-busy", "true");
    try {
      if (this.session !== "") params.session = this.session;
      const report = this.predictions
        ? await api(`field/jobs/${this.id}/profile?${new URLSearchParams(params)}`)
        : await api("field/timeline", "POST", { start, stop, step, ranges: state.ranges, vedba_source: this.source });
      if (seq !== this.seq || !root.isConnected) return;
      Object.assign(this, { report, start, stop, step });
      this.bins = new Map(report.bins.map(row => [row[0], row]));
      this.draw();
    } catch (e) {
      if (root.isConnected && seq === this.seq)
        root.innerHTML = `<p role="alert">${esc(e.message)}</p>`;
    } finally {
      if (seq === this.seq) root.removeAttribute("aria-busy");
    }
  }
  measures() {
    if (!this.predictions)
      return [["mean", "Mean VeDBA · g"], ["peak", "Peak VeDBA · g"], ["labels", "Embedded label coverage"]];
    return [["dominant", "Dominant behaviour"], ["confidence", "Mean confidence"], ["matched", "Observation coverage"],
      ["disagree", "Disagreement rate"], ...Object.keys(state.view.result.counts).sort().map(l => ["class:" + l, l + " · share"])];
  }
  value(row) {
    if (!row) return null;
    switch (this.metric) {
      case "mean": return row[2];
      case "peak": return row[3];
      case "labels": return row[4] / row[1];
      case "confidence": return row[4];
      case "matched": return row[5] / row[1];
      case "disagree": return row[5] ? row[6] / row[5] : null;
      case "dominant": return row[3];
      default: return (row[7][this.metric.slice(6)] || 0) / row[1];
    }
  }
  valueText(row) {
    const n = this.value(row);
    if (n == null) return row ? "No comparison" : "No data";
    if (this.signal) return n.toFixed(3) + " g";
    return (this.metric === "dominant" ? row[2] + " · " : "") + fmt(100 * n) + "%";
  }
  shade(row) {
    const n = this.value(row);
    if (n == null) return row ? "#d2dada" : "#eef2ef";
    const base = this.metric === "dominant" ? color(row[2]) :
      this.metric.startsWith("class:") ? color(this.metric.slice(6)) :
      this.metric === "disagree" ? "#b63f2f" : "#0c705e";
    return `color-mix(in srgb, ${base} ${Math.round(14 + 86 * n / this.max)}%, white)`;
  }
  describe(i) {
    const r = this.bins.get(i);
    const stamp = clockLabel(this.start + i * this.step);
    if (!r) return stamp + " · No data";
    return stamp + " · " + this.valueText(r) + (this.predictions
      ? ` · ${fmt(r[1])} predicted s · ${pct(r[4])} confidence · ${fmt(r[5])} comparable · ${fmt(r[6])} disagreements`
      : ` · ${fmt(r[1])} samples · ${fmt(r[4])} labelled · peak ${r[3].toFixed(3)} g`);
  }
  calendar() {
    const skip = (new Date(this.start).getUTCDay() + 6) % 7;
    const days = (this.stop - this.start) / DAY_MS;
    let cells = '<div class="nav-month">' + ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
      .map(d => `<span>${d}</span>`).join("");
    for (let i = 0; i < days; i++) {
      const r = this.bins.get(i);
      const label = !r ? "" : this.predictions ? spanText(r[1] * 1000) : fmt(r[1]) + " samples";
      cells += `<button type="button" data-bin="${i}" style="${!i ? `grid-column:${skip + 1};` : ""}--shade:${this.shade(r)}"
        ${r ? "" : "disabled"} title="${esc(this.describe(i))}" aria-label="${esc(this.describe(i))}">
        <strong>${i + 1}</strong><span>${esc(label)}</span>
        <small>${r ? esc(this.valueText(r)) : ""}</small></button>`;
    }
    return cells + "</div>";
  }
  daily() {
    const hours = Array.from({length: 9}, (_, i) => `<span>${String(i * 3).padStart(2, "0")}</span>`).join("");
    const lines = [`<div class="nav-hours"><b>Day</b><div>${hours}</div></div>`];
    for (let t = this.start, offset = 0; t < this.stop; t += DAY_MS, offset += 96) {
      let marks = "";
      for (let i = 0; i < 96; i++) {
        const row = this.bins.get(offset + i);
        if (row) marks += `<rect x="${i * 10}" width="9.8" height="26" fill="${this.shade(row)}"/>`;
      }
      lines.push(`<div class="nav-day"><button type="button" class="text" data-day="${t}" ${marks ? "" : "disabled"}>${dayLabel(t)}</button>
        <div class="nav-brush" data-offset="${offset}" data-size="96" tabindex="0" role="group" aria-label="Select interval on ${isoClock(t).slice(0,10)}">
          <svg viewBox="0 0 960 26" preserveAspectRatio="none">${marks}</svg><i></i></div></div>`);
    }
    return `<div class="nav-lines">${lines.join("")}</div>`;
  }
  curve() {
    const count = Math.ceil((this.stop - this.start) / this.step);
    const width = 1000 / count;
    let last = -2, previous = "", bars = "", path = "";
    for (const [i, row] of this.bins) {
      const v = this.metric === "dominant" ? row[4] : this.value(row);
      if (v == null) continue;
      const y = 148 - 138 * v / this.max, x = (i + .5) * width;
      const point = x.toFixed(2) + " " + y.toFixed(2);
      if (i === last + 1) path += (previous ? "M" + previous : "") + "L" + point;
      else bars += `<circle cx="${x}" cy="${y}" r="2" fill="#166757"/>`;
      previous = i > last + 1 ? point : "";
      last = i;
      bars += `<rect x="${i * width}" y="156" width="${width + .1}" height="18" fill="${this.shade(row)}"/>`;
    }
    const labels = Array.from({length: 5}, (_, i) => {
      const t = this.start + (this.stop - this.start) * i / 4;
      return `<span>${dayStart(this.stop-1) !== dayStart(this.start) ? dayLabel(t) + " " : ""}${isoClock(t).slice(11, this.step < 60000 ? 19 : 16)}</span>`;
    });
    return `<div class="nav-curve"><div class="nav-brush" data-offset="0" data-size="${count}" tabindex="0" role="group" aria-label="Drag across the curve to select a time range">
      <svg viewBox="0 0 1000 175" preserveAspectRatio="none">
        <path d="M0 10H1000 M0 79H1000 M0 148H1000" stroke="#dae4df" stroke-dasharray="3,4"/>
        ${bars}<path d="${path}" fill="none" stroke="#156e5c" stroke-width="1.6" vector-effect="non-scaling-stroke"/>
      </svg><i></i><span class="nav-scale">${this.signal ? this.max.toFixed(3) + " g" : "100%"}</span>
      </div><div class="nav-ticks">${labels.join("")}</div></div>`;
  }
  draw() {
    const r = this.report, cal = this.mode === "calendar", curve = this.mode === "curve";
    this.signal = ["mean", "peak"].includes(this.metric);
    this.max = this.signal ? Math.max(.00001, ...r.bins.map(row => this.value(row))) : 1;
    const button = (action, label, disabled = false, pressed = null) =>
      `<button type="button" data-navigate="${action}" ${disabled ? "disabled" : ""} ${pressed == null ? "" : 'aria-pressed="' + pressed + '"'}>${label}</button>`;
    const views = [["calendar","Calendar"],["rows","Daily rows"],["curve","Curve"]];
    const title = cal ? dayLabel(this.start, {month:"long",year:"numeric"}) :
      curve && dayStart(this.stop-1) === dayStart(this.start) ? isoClock(this.start).slice(0,10) :
        dayLabel(this.start) + " – " + dayLabel(this.stop - 1, {day:"numeric",month:"short",year:"numeric"});
    const legend = this.metric === "dominant"
      ? Object.entries(r.counts).sort((a,b) => b[1] - a[1]).map(([name,n]) =>
          `<span>${dot(name)} · ${fmt(100*n/r.windows)}%</span>`).join("")
      : `<span>0</span><i class="nav-ramp" style="--end:${this.metric === "disagree" ? "#b63f2f" :
          this.metric.startsWith("class:") ? color(this.metric.slice(6)) : "#0c705e"}"></i>
         <span>${this.signal ? this.max.toFixed(3)+" g" : "100%"}</span>`;
    const text = this.predictions
      ? `${fmt(r.windows)} predicted seconds · ${fmt(r.matched)} comparable · ${fmt(r.disagree)} disagreements`
      : `${fmt(r.samples)} samples · ${fmt(r.labelled)} with embedded labels · ${this.source === "ddmt" ? "DDMT" : "calculated"} VeDBA`;
    this.root.innerHTML = `<div class="row"><div><h2>Time explorer</h2>
      <small>${clockLabel(this.left)} – ${clockLabel(this.right)} · ${spanText(this.right-this.left)} elapsed</small></div>
      <div class="nav-segment">${views.map(([key,label]) => button(key,label,false,key === this.mode)).join("")}</div></div>
      <div class="nav-controls">
        ${this.output && this.indexed ? `<select id="nav-layer" aria-label="Timeline layer">${option("pred","Predictions",this.predictions?"pred":"")}${option("input","Input signals",this.predictions?"":"input")}</select>` : ""}
        ${this.predictions && this.sessions.length > 1 ? `<select id="nav-session" aria-label="Recording in overview">${option("","All sessions",this.session)}${this.sessions.map((s,i) => option(String(i),s.animal+" · "+s.session,this.session)).join("")}</select>` : ""}
        <select id="nav-metric" aria-label="Timeline measure">${this.measures().map(([v,l]) => option(v,l,this.metric)).join("")}</select>
        <div class="nav-page">${button("back","‹",this.start <= this.left)}
          <label>${esc(title)}<input type="date" id="nav-date" aria-label="Go to date" value="${isoClock(this.focus).slice(0,10)}" min="${isoClock(this.left).slice(0,10)}" max="${isoClock(this.right-1).slice(0,10)}"></label>
          ${button("next","›",this.stop >= this.right)}</div>
        ${curve ? `<div class="nav-segment">${button("out","−",this.a===this.left && this.b===this.right)}${button("in","+",this.b-this.a <= 1000)}${button("full","Full")}</div>` : ""}
        ${button("csv",icon("down")+"Bins CSV",!r.bins.length)}
      </div>
      <div class="nav-figure">${cal ? this.calendar() : curve ? this.curve() : this.daily()}</div>
      <div class="nav-legend">${legend}<span><i class="nav-empty"></i> No data</span></div>
      <output class="nav-detail" aria-live="off">${esc(text)}</output>
      <small>${spanText(this.step)} bins · ${cal ? "Select a day" : "Drag to select an interval"}${curve ? " · Ctrl + scroll to zoom" : ""}.
        ${this.predictions ? (this.metric === "dominant" ? (curve ? "Line shows mean confidence. " : "") + "Colour shows the leading behaviour, intensity its share." : this.metric === "disagree" ? "Raw top class vs comparable observations. Grey means no comparison." : "") : "Internal gaps can occur within a bin."}
        ${this.predictions && this.sessions.length > 1 && !this.session ? "Overlapping sessions count separately." : ""}
        ${!this.predictions && state.ranges.length > 1 ? "All selected ranges contribute, including overlapping recordings." : ""}
      </small>
      <div class="nav-range"></div>`;
    this.root.querySelector(".nav-detail").dataset.initial = text;
    this.bind();
    this.rangeControls();
  }
  get range() {
    return state.interval || {start: this.lo, stop: this.hi};
  }
  rangeControls() {
    const {start,stop} = this.range;
    const field = (id, name, ms) => `<label>${name}
      <input type="datetime-local" step="0.001" id="range-${id}" value="${isoClock(ms)}"></label>`;
    const preset = (key, name) => `<button type="button" data-navigate="${key}">${name}</button>`;
    const box = this.root.querySelector(".nav-range");
    box.innerHTML = `<div class="nav-presets"><b>${this.indexed ? "Next inference" : "Inspect interval"}</b>
        ${preset("15m","15 min")}${preset("1h","1 h")}${preset("24h","24 h")}
        ${preset("view","Use view")}${preset("all","All selected rows")}</div>
      <div class="nav-fields">${field("start","Start · logger time",start)}${field("stop","End · excluded",stop)}
        <div class="nav-selection"></div></div>
      <div class="nav-presets">${preset("zoom","Zoom to selection")}
        ${this.output ? preset("inspect",this.sessions.length > 1 && this.session === "" ? "Inspect first matching session" : "Inspect predictions") : ""}
        ${this.indexed ? '<button class="primary" type="button" data-navigate="run">'+icon("play")+'Run inference</button>' : ""}
        <small>${this.indexed ? "Applies to all selected rows across recordings. Only complete seconds are predicted." :
           "Re-import for inference by time."}</small></div>`;
    box.querySelectorAll("input").forEach(el => {
      el.oninput = () => {
        const start = $("#range-start").valueAsNumber, stop = $("#range-stop").valueAsNumber;
        const valid = start >= this.lo && stop <= this.hi && stop - start >= 1000;
        if (valid) state.interval = {start,stop};
        this.sync(!valid);
      };
    });
    this.sync();
  }
  sync(invalid = false) {
    this.invalid = invalid;
    const {start, stop} = this.range;
    const label = state.interval ? "Run interval" : "Run inference";
    const runButton = $('.picker [data-action="run"]');
    if (runButton) {
      runButton.innerHTML = icon("play") + label;
    }
    this.root.querySelectorAll('[data-navigate="run"],[data-navigate="inspect"],[data-navigate="zoom"]').forEach(b => {
      b.disabled = invalid;
      if (b.dataset.navigate === "run") b.innerHTML = icon("play") + label;
    });
    const summary = this.root.querySelector(".nav-selection");
    summary.classList.toggle("source-warning",invalid);
    summary.textContent = invalid ? "Choose at least 1 s inside the imported recording." :
      spanText(stop-start) + (state.interval ? " selected" : " · all rows");
    this.highlight(invalid ? null : state.interval);
    syncRunButtons();
    syncQueueSelection();
  }
  highlight(range) {
    for (const el of this.root.querySelectorAll(".nav-brush")) {
      const left = this.start + Number(el.dataset.offset) * this.step;
      const width = Number(el.dataset.size) * this.step;
      const frac = ms => Math.max(0, Math.min(1,(ms-left)/width));
      const marker = el.querySelector("i");
      marker.hidden = !range || range.stop <= left || range.start >= left+width;
      if (marker.hidden) continue;
      marker.style.left = 100*frac(range.start) + "%";
      marker.style.width = 100*(frac(range.stop)-frac(range.start)) + "%";
    }
    for (const el of this.root.querySelectorAll("[data-bin]")) {
      const t = this.start + Number(el.dataset.bin) * this.step;
      el.setAttribute("aria-pressed",String(!!range && range.start < t+this.step && range.stop > t));
    }
  }
  pick(start, stop) {
    const lo = Math.max(start, this.lo), hi = Math.min(stop, this.hi);
    if (hi - lo < 1000) {
      this.root.querySelector(".nav-detail").textContent = "Select at least one second inside the recording.";
      return;
    }
    state.interval = {start:lo,stop:hi};
    this.rangeControls();
  }
  fit(start, width) {
    width = Math.min(Math.max(1000,width),this.right-this.left);
    this.a = Math.round(Math.max(this.left,Math.min(this.right-width,start)));
    this.b = this.a + Math.round(width);
    this.focus = this.a;
    this.mode = "curve";
    return this.load();
  }
  zoom(factor, fraction = .5) {
    const width = this.b-this.a;
    return this.fit(this.a+width*(1-factor)*fraction, width*factor);
  }
  async inspect() {
    const a = state.explorer;
    const {start,stop} = this.range;
    const i = this.sessions.findIndex((s,j) => (this.session === "" || j === +this.session)
      && localClock(s.start) < stop && localClock(s.start) + s.seconds*1000 > start);
    if (i < 0) throw Error("No predicted session intersects this interval.");
    if (!a?.info || a.job?.id !== this.id) throw Error("Wait for the activity explorer to load.");
    const s = this.sessions[i], t = localClock(s.start);
    const lo = Math.max(0, (start-t)/1000);
    a.position = i;
    a.reset();
    await a.move(lo,Math.min(s.seconds,(stop-t)/1000)-lo);
    if (a.open) $("#explorer").scrollIntoView({block:"start"});
  }
  csv() {
    const labels = this.predictions ? Object.keys(state.view.result.counts).sort() : [];
    const session = this.predictions && this.session !== "" ? this.sessions[+this.session] : null;
    const head = ["start_inclusive","end_exclusive","vedba_source",...(this.predictions
      ? ["run","session_index","animal_id","recording","predicted_seconds","dominant_behaviour","dominant_share","mean_confidence",
          "comparable_seconds","disagreements",...labels.map(l => "seconds_"+l)]
      : ["samples","mean_vedba_g","peak_vedba_g","labelled_samples"])];
    const rows = this.report.bins.map(([i,...values]) => {
      const t = this.start+i*this.step;
      return [isoClock(t),isoClock(t+this.step),this.source,...(this.predictions
        ? [this.id,session ? this.session : "all",session?.animal,session?.session,...values.slice(0,6),
           ...labels.map(l => values[6][l] || 0)] : values)];
    });
    const csv = [head,...rows].map(row => row.map(v =>
      '"' + String(v ?? "").replaceAll('"','""') + '"').join(",")).join("\r\n");
    downloadLocal(`${this.predictions ? this.id : "signals"}_${this.mode}_bins.csv`,csv+"\r\n","text/csv");
  }
  async navigate(action) {
    $("#alert").hidden = true;
    const sign = action === "next" ? 1 : -1;
    const {start,stop} = this.range;
    switch(action) {
      case "calendar": case "rows": case "curve":
        if (action === this.mode) return;
        if (action === "curve" && this.mode !== "curve") {
          const lo = Math.max(this.start,this.left), hi = Math.min(this.stop,this.right);
          return this.fit(lo,hi-lo);
        }
        this.mode = action;
        return this.load();
      case "back": case "next":
        if (this.mode === "curve") return this.fit(this.a+sign*(this.b-this.a)*.8,this.b-this.a);
        this.focus = Math.max(this.left, this.mode === "rows" ? this.start + sign*14*DAY_MS :
          sign === 1 ? this.stop : this.start-DAY_MS);
        return this.load();
      case "full": return this.fit(this.left,this.right-this.left);
      case "in": return this.zoom(.5);
      case "out": return this.zoom(2);
      case "csv": return this.csv();
      case "15m": case "1h": case "24h": {
        const width = {"15m":HOUR_MS/4,"1h":HOUR_MS,"24h":DAY_MS}[action];
        const lo = Math.max(this.lo,Math.min(state.interval?.start ?? Math.max(this.left,this.start),this.hi-width));
        return this.pick(lo,lo+width);
      }
      case "view": return this.pick(Math.max(this.left,this.start),Math.min(this.right,this.stop));
      case "all":
        state.interval = null;
        return this.rangeControls();
      case "zoom":
        if (stop <= this.left || start >= this.right) throw Error("Switch to input signals to zoom outside this run.");
        return this.fit(Math.max(start,this.left),Math.min(stop,this.right)-Math.max(start,this.left));
      case "inspect": return this.inspect();
      case "run": return run();
    }
  }
  bind() {
    const root = this.root, detail = root.querySelector(".nav-detail");
    root.onclick = e => {
      const el = e.target.closest("button");
      if (!el || el.disabled) return;
      const {navigate, day, bin} = el.dataset;
      if (navigate) this.navigate(navigate).catch(error);
      if (day != null || bin != null) {
        const t = day != null ? Number(day) : this.start + Number(bin)*this.step;
        this.focus = Math.max(this.left,t);
        this.pick(this.focus,Math.min(t+DAY_MS,this.right));
      }
    };
    $("#nav-metric").onchange = e => {
      this.metric = e.target.value;
      this.draw();
    };
    if ($("#nav-layer")) $("#nav-layer").onchange = e => {
      this.predictions = e.target.value === "pred";
      this.session = "";
      this.resetRange();
      this.load();
    };
    if ($("#nav-session")) $("#nav-session").onchange = e => {
      this.session = e.target.value;
      this.resetRange();
      this.load();
    };
    $("#nav-date").onchange = e => {
      if (!e.target.value || !e.target.validity.valid) return;
      this.focus = Math.max(this.left,e.target.valueAsNumber);
      if (this.mode === "curve") this.fit(this.focus,Math.min(this.b-this.a,DAY_MS));
      else this.load();
    };
    for (const cell of root.querySelectorAll("[data-bin]")) {
      cell.onpointerenter = cell.onfocus = () => detail.textContent = this.describe(+cell.dataset.bin);
      cell.onpointerleave = cell.onblur = () => detail.textContent = detail.dataset.initial;
    }
    for (const el of root.querySelectorAll(".nav-brush")) {
      const fraction = e => {
        const box = el.getBoundingClientRect();
        return Math.max(0,Math.min(.999999,(e.clientX-box.left)/box.width));
      };
      const at = e => {
        const other = document.elementFromPoint(e.clientX,e.clientY)?.closest(".nav-brush");
        const line = other && root.contains(other) ? other : el;
        return Number(line.dataset.offset)+Math.floor(fraction(e)*Number(line.dataset.size));
      };
      let down = null, cursor = Number(el.dataset.offset);
      const span = i => ({
        start: Math.max(this.left,this.start + Math.min(i,down)*this.step),
        stop: Math.min(this.right,this.start + (Math.max(i,down)+1)*this.step),
      });
      el.onpointerdown = e => {
        if (e.button !== 0) return;
        down = at(e);
        el.setPointerCapture(e.pointerId);
      };
      el.onpointermove = e => {
        cursor = at(e);
        detail.textContent = this.describe(cursor);
        if (down != null) this.highlight(span(cursor));
      };
      el.onpointerup = e => {
        if (down == null) return;
        const {start,stop} = span(at(e));
        down = null;
        this.highlight(state.interval);
        this.pick(start,stop);
      };
      el.onpointercancel = () => {down = null; this.highlight(state.interval);};
      el.onpointerleave = el.onblur = () => detail.textContent = detail.dataset.initial;
      el.onkeydown = e => {
        if (["ArrowLeft","ArrowRight"].includes(e.key)) {
          const lo = +el.dataset.offset;
          cursor = Math.max(lo,Math.min(lo+Number(el.dataset.size)-1,cursor+(e.key === "ArrowRight" ? 1 : -1)));
          detail.textContent = this.describe(cursor);
        } else if (e.key === "Enter") {
          const t = this.start+cursor*this.step;
          this.pick(Math.max(this.left,t),Math.min(this.right,t+this.step));
        } else if (this.mode === "curve" && ["+","-"].includes(e.key)) this.zoom(e.key === "+" ? .5 : 2);
        else return;
        e.preventDefault();
      };
      if (this.mode === "curve") el.onwheel = e => {
        if (!e.ctrlKey) return;
        e.preventDefault();
        this.zoom(e.deltaY > 0 ? 2 : .5,fraction(e));
      };
    }
  }
}
