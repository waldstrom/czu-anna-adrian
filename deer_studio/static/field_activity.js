"use strict";

// The plotted time range, score filters and bout page belong to one run.
// Never let an earlier request replace a newer zoom or another run.
class ActivityExplorer {
  constructor(job, trace, result) {
    this.job = job;
    this.preview = trace ? { trace, result } : null;
    this.position = 0;
    this.channel = state.channel;
    this.start = 0;
    this.end = null;
    this.limit = 300;
    this.offset = 0;
    this.filter = "";
    this.scope = "run";
    this.threshold = job?.result?.threshold ?? job?.activity?.threshold ?? 0;
    this.sequence = 0;
    this.follow = true;
  }
  get live() {
    return active(this.job);
  }
  get path() {
    return "field/jobs/" + this.job.id;
  }
  get session() {
    return this.info.sessions[this.position];
  }
  get duration() {
    return this.session.seconds;
  }
  get stop() {
    return this.end ?? this.duration;
  }
  get width() {
    return this.stop - this.start;
  }
  get area() {
    return new URLSearchParams({ start: this.start, stop: this.stop });
  }
  get isTraining() {
    return this.job?.mode === "training";
  }
  get open() {
    return state.explorer === this && $("#explorer");
  }
  clock(t, withDate = false) {
    return new Date(localClock(this.session.start) + Math.round(t * 1000))
      .toISOString()
      .slice(withDate ? 0 : 11, this.width < 10 ? 23 : 19)
      .replace("T", " ");
  }
  reset() {
    this.start = 0;
    this.end = null;
    this.offset = 0;
    this.filter = "";
  }
  async load(update = false) {
    const seq = ++this.sequence;
    const current = () => this.open && this.sequence === seq;
    if (!this.open) return;
    // A pending session/zoom changes the score parameters. No old view
    // should start a score request or export under the new parameters.
    if ($("#compare-panel")) $("#compare-panel").inert = true;
    for (const download of $$("#explorer a[download]")) download.inert = true;
    if (!this.info || update) {
      if (this.preview) {
        const { trace, result } = this.preview;
        this.info = {
          sessions: [
            { animal: trace.id, session: trace.session, start: trace.start, seconds: trace.seconds },
          ],
          classes: result?.classes || [],
        };
      } else {
        if (this.live && !this.job.activity) return;
        const info = await api(this.path + "/activity");
        if (!current()) return;
        if (!this.info) this.threshold = info.threshold;
        this.info = info;
        if (this.follow && this.live && this.position !== info.sessions.length - 1) {
          this.position = info.sessions.length - 1;
          this.reset();
        }
      }
    }
    if (this.preview) {
      const { trace, result } = this.preview;
      const bouts = (result?.bouts || [])
        .filter((b) => b.session === trace.session && b.animal_id === trace.id)
        .map((b) => ({
          ...b,
          left: (localClock(b.start) - localClock(trace.start)) / 1000,
          right: (localClock(b.end) - localClock(trace.start)) / 1000,
        }));
      const selected = bouts.filter(
        (b) => b.left < this.stop && b.right > this.start && (!this.filter || this.filter === b.label),
      );
      this.detail = {
        ...result,
        trace,
        all: bouts,
        bouts: selected.slice(this.offset, this.offset + this.limit),
        total: selected.length,
        resolution: 1,
      };
    } else {
      const params = this.area;
      params.set("offset", this.offset);
      params.set("limit", this.limit);
      params.set("label", this.filter);
      const detail = await api(this.path + "/activity/" + this.position + "?" + params);
      if (!current()) return;
      this.detail = detail;
      if (state.view?.id === this.job.id) state.view.segment = detail;
    }
    this.draw();
    if (!this.preview && !this.live) await this.score(seq);
  }
  async score(seq = ++this.sequence) {
    const q = new URLSearchParams({ threshold: this.threshold });
    if (this.scope === "animal") q.set("animal", this.session.animal);
    if (this.scope === "session" || this.scope === "view") q.set("session", this.position);
    if (this.scope === "view") {
      q.set("start", this.start);
      q.set("stop", this.stop);
    }
    const key = q.toString();
    if (key !== this.scoreKey) {
      const metrics = await api(this.path + "/comparison?" + q);
      if (!this.open || this.sequence !== seq) return;
      this.scores = metrics;
      this.scoreKey = key;
    }
    if (this.open && this.sequence === seq) {
      $("#compare-panel").inert = false;
      $("#compare-panel").innerHTML = comparisonView(this);
      if ($("#compare-scope")) this.bindScores();
    }
  }
  bindScores() {
    const reload = () => {
      $("#score-download").disabled = true;
      $("#score-body").innerHTML = '<p role="status">Updating scores…</p>';
      this.score().catch(error);
    };
    $("#compare-scope").onchange = (e) => {
      this.scope = e.target.value;
      reload();
    };
    $("#score-threshold").oninput = (e) =>
      ($("#score-value").textContent = Math.round(+e.target.value * 100) + "%");
    $("#score-threshold").onchange = (e) => {
      this.threshold = +e.target.value;
      reload();
    };
    $("#score-download").onclick = () =>
      downloadLocal(
        "scores-" + this.job.id.slice(0, 7) + ".json",
        JSON.stringify(
          {
            run: this.job.id,
            model: this.job.model || this.job.id,
            mode: this.job.mode,
            selection: this.scope,
            recording: this.scores.scope.session == null ? undefined : this.session,
            training_overlap: this.job.result.training_overlap,
            ...this.scores,
          },
          null,
          2,
        ),
        "application/json",
      );
    $("#compare-reset").onclick = () => {
      this.threshold = this.info.threshold;
      this.scope = "run";
      reload();
    };
    if ($("#class-details"))
      $("#class-details").ontoggle = (e) => {
        this.expanded = e.target.open;
      };
    if ($("#matrix-mode"))
      $("#matrix-mode").onchange = (e) => {
        this.matrixMode = e.target.value;
        $("#matrix").innerHTML = confusionView(this.scores, this.matrixMode);
      };
  }
  draw() {
    const el = this.open;
    if (!el) return;
    const session = this.session,
      d = this.detail;
    const hasData = !!d.windows;
    const multi = this.info.sessions.length > 1;
    const liveBadge = this.live ? `<span class="live-badge">Live · ${fmt(this.info.windows)} s</span>` : "";
    const selector = multi
      ? `<select id="session" aria-label="Recording shown below">${this.info.sessions.map((s, i) => option(i, s.animal + " · " + s.session + " · " + time(s.seconds), this.position)).join("")}</select>`
      : "";
    const viewDownload =
      this.job && !this.live && !this.preview
        ? `<a class="download" download href="/api/${this.path}/activity/${this.position}/visible.csv?${esc(this.area)}">${icon("down")}Visible seconds</a>`
        : "";
    const options = ["Acceleration X", "Acceleration Y", "Acceleration Z", "VeDBA"];
    const disabled = this.width >= this.duration ? "disabled" : "";
    const focus = el.contains(document.activeElement) ? document.activeElement.id : "";
    el.innerHTML = `<section class="panel timeline explorer">
      <div class="row"><div><h2>Activity explorer ${liveBadge}${fieldHelp("activity", "Activity explorer")}</h2>
        <small>${esc(session.animal)} · ${esc(session.start.slice(0, 10))} · ${time(this.duration)}${hasData ? " · " + fmt(d.bout_count) + " bouts" : ""}</small></div>
        <div class="actions">${selector}${this.live ? `<button id="follow" aria-pressed="${this.follow}">${this.follow ? "Following latest" : "Follow latest"}</button>` : ""}${multi ? ethogramLink(this.job, this.position) : ""}${viewDownload}</div>
      </div>
      <div class="row plot-controls"><div class="actions">
        ${this.isTraining ? '<span class="tag">Held-out seconds</span>' : `<select id="channel" aria-label="Sensor channel">${options.map((o, i) => option(i, o, this.channel)).join("")}</select>`}
        <span class="span-label">${this.clock(this.start,this.duration >= 86400)} – ${this.clock(this.stop,this.duration >= 86400)} · ${time(Math.round(this.width))}</span>
        ${!this.preview && !this.live && $("#time-panel") && state.navigator.indexed ? '<button id="use-visible">Use visible interval</button>' : ""}
      </div>
      <div class="zoom" role="group" aria-label="Time scale">
        <button data-zoom="out" aria-label="Zoom out" ${disabled}>−</button>
        ${[1, 4, 16, 64].map((z) => `<button data-zoom="${z}" data-action="zoom-${z}" class="${Math.abs(this.duration / this.width - z) < 0.01 ? "chosen" : ""}">${z === 1 ? "Full" : z + "×"}</button>`).join("")}
        <button data-zoom="in" aria-label="Zoom in" ${this.width <= 1 ? "disabled" : ""}>+</button>
      </div></div>
      ${this.plot()}
      <div class="ruler"><button id="pan-left" aria-label="Earlier" ${this.start <= 0 ? "disabled" : ""}>‹</button>
      <input id="pan" type="range" min="0" max="${this.duration - this.width}" value="${this.start}" step="any" aria-label="Time offset" ${disabled}>
      <button id="pan-right" aria-label="Later" ${this.stop >= this.duration ? "disabled" : ""}>›</button></div>
      <div class="legend">${[...new Set([...this.info.classes, ...Object.keys(d.counts || {})])].map((l) => `<span>${dot(l)}</span>`).join("")}
      ${d.tracks ? '<span><i class="hatched"></i>Label gap</span><span><i class="mismatch"></i>Top class disagrees</span>' : ""}</div>
      <div class="explorer-help"><small>Drag to zoom · Double-click to reset · Ctrl + scroll to zoom</small>
        <small>${this.preview ? (this.job ? "Archived preview · up to 300 bouts. Re-run to explore all windows." : "Sampled preview · Run inference for full detail") : d.resolution > 1 ? fmt(d.resolution) + " s bins · Grey changes need a closer zoom" : "1 s windows"}</small></div>
      </section>
      ${!this.preview && !this.live ? '<div id="compare-panel"><p role="status" class="note">Checking reference labels…</p></div>' : ""}
      ${hasData ? `<div class="two breakdown">${budget(d)}${this.boutTable()}</div>` : ""}`;
    this.bindPlot();
    if ($("#use-visible")) $("#use-visible").onclick = () => {
      const origin = localClock(this.session.start);
      if (!$(".nav-range")) return;
      state.navigator.pick(origin+Math.round(this.start*1000), origin+Math.round(this.stop*1000));
      $(".nav-range").scrollIntoView({block: "center"});
    };
    if (hasData) this.bindTable();
    if (multi)
      $("#session").onchange = (e) => {
        e.stopPropagation();
        this.position = +e.target.value;
        this.follow = false;
        this.reset();
        this.load().catch(error);
      };
    if ($("#follow"))
      $("#follow").onclick = () => {
        this.follow = !this.follow;
        if (this.follow) this.reset();
        this.load(true).catch(error);
      };
    if ($("#channel"))
      $("#channel").onchange = (e) => {
        e.stopPropagation();
        state.channel = this.channel = +e.target.value;
        this.load().catch(error);
      };
    if (focus) document.getElementById(focus)?.focus({ preventScroll: true });
  }
  plot() {
    const { trace, tracks, all } = this.detail;
    const data = trace.offsets
      .map((t, i) => [t, trace.samples[i][this.channel]])
      .filter(([t]) => t >= this.start && t <= this.stop);
    const values = data.map((pair) => pair[1]),
      min = Math.min(...values, 0),
      max = Math.max(...values, 0.01);
    const x = (t) => (1000 * (t - this.start)) / this.width;
    const points = data
      .map(([t, v]) => x(t).toFixed(2) + "," + (137 - (129 * (v - min)) / (max - min)).toFixed(2))
      .join(" ");
    const rect = (a, b, fill) => {
      const left = Math.max(0, x(a)),
        right = Math.min(1000, x(b));
      return left < right
        ? `<rect x="${left.toFixed(3)}" width="${(right - left).toFixed(3)}" height="24" fill="${fill}"/>`
        : "";
    };
    // Group adjoining windows by colour to avoid seams at non-integer pixels.
    const lane = (label, kind, spans) => {
      const runs = [];
      for (const [a, b, fill] of spans) {
        const last = runs.at(-1);
        if (!fill) continue;
        if (last && last[1] === a && last[2] === fill) last[1] = b;
        else runs.push([a, b, fill]);
      }
      return `<div class="lane ${kind}"><span>${label}</span><svg role="img" aria-label="${label ? label + " behaviour over time" : "Top class disagrees with the observation"}" class="${kind === "predicted" ? "bands" : ""}" viewBox="0 0 1000 24" preserveAspectRatio="none">${runs.map((args) => rect(...args)).join("")}</svg></div>`;
    };
    const observed = tracks
      ? lane(
          "Observed",
          "observed",
          tracks.map(([a, b, , , obs, status]) => [
            a,
            b,
            status === "matched"
              ? color(obs)
              : ["partial", "gap"].includes(status)
                ? null
                : status === "unknown"
                  ? "#c2a971"
                  : "#b7c4c5",
          ]),
        )
      : "";
    const predicted = all?.length
      ? all.map((b) => [b.left, b.right, color(b.label)])
      : tracks?.map(([a, b, pred, , , status]) => [
          a,
          b,
          pred ? color(pred) : status === "partial" ? null : "#b7c4c5",
        ]);
    const mismatch = tracks
      ? lane(
          "",
          "disagree",
          tracks.map(([a, b, , , obs, status, pred]) => [
            a,
            b,
            status === "matched" && pred && pred !== obs ? "#c44235" : null,
          ]),
        )
      : "";
    const ticks = Array.from({ length: 7 }, (_, i) => {
      const t = this.start + (this.width * i) / 6;
      return this.width < 86400 ? this.clock(t) : this.clock(t, true).slice(5,16);
    });
    return `<div class="plot" id="trace" tabindex="0" aria-label="Activity, use plus and minus to zoom and left or right to pan">
      ${
        this.isTraining
          ? ""
          : `<div class="sensor-track">
      <div class="scale">${[max, (max + min) / 2, min].map((v) => `<span>${v.toFixed(2)}</span>`).join("")}</div>
      <svg class="signal" viewBox="0 0 1000 145" preserveAspectRatio="none" role="img" aria-label="Sampled sensor values">
      <defs><linearGradient id="area" x2="0" y2="1"><stop stop-color="#138875" stop-opacity=".52"/><stop offset="1" stop-color="#66b49e" stop-opacity=".09"/></linearGradient></defs>
      <path d="M0 8H1000 M0 72H1000 M0 137H1000" stroke="#cedbd5" stroke-dasharray="4 4" fill="none"/>
      ${
        data.length
          ? `<polygon points="${x(data[0][0])},137 ${points} ${x(data.at(-1)[0])},137" fill="url(#area)"/>
      <polyline points="${points}" stroke="#167c70" stroke-width="1.35" vector-effect="non-scaling-stroke" stroke-linejoin="round" fill="none"/>`
          : ""
      }</svg>
      ${data.length ? "" : "<small>Zoom out to see sampled values.</small>"}</div>`
      }
      ${observed}${predicted ? lane("Predicted", "predicted", predicted) : ""}${mismatch}
      <div class="ticks">${ticks.map((t) => `<span>${t}</span>`).join("")}</div>
      <div id="brush" hidden></div><div id="cursor" hidden></div><output id="tip" hidden></output>
    </div>`;
  }
  move(start, width) {
    const size = Math.max(Math.min(1, this.duration), Math.min(width, this.duration));
    this.start = Math.max(0, Math.min(this.duration - size, start));
    this.end = size === this.duration ? null : Math.min(this.duration, this.start + size);
    this.offset = 0;
    this.follow = false;
    return this.load().catch(error);
  }
  zoom(factor, frac = 0.5) {
    const size = Math.min(this.duration, Math.max(1, this.width * factor));
    return this.move(this.start + (this.width - size) * frac, size);
  }
  bindPlot() {
    const plot = $("#trace"),
      tip = $("#tip"),
      brush = $("#brush"),
      cursor = $("#cursor");
    const fraction = (e) =>
      Math.max(0, Math.min(1, (e.clientX - plot.getBoundingClientRect().left) / plot.clientWidth));
    const elapsed = (f) => this.start + this.width * f;
    let drag = null;
    plot.onpointerdown = (e) => {
      if (e.button !== 0) return;
      plot.setPointerCapture(e.pointerId);
      drag = fraction(e);
      this.dragging = true;
    };
    plot.onpointermove = (e) => {
      const f = fraction(e),
        t = elapsed(f);
      cursor.hidden = false;
      cursor.style.left = f * 100 + "%";
      if (drag !== null) {
        tip.hidden = true;
        brush.hidden = false;
        brush.style.left = 100 * Math.min(f, drag) + "%";
        brush.style.width = 100 * Math.abs(f - drag) + "%";
        return;
      }
      const row = this.detail.tracks?.find((r) => r[0] <= t && t < r[1]);
      const { trace } = this.detail;
      const i = trace.offsets.findIndex((v) => v >= t);
      const sample = trace.samples[i < 0 ? trace.samples.length - 1 : i];
      const lines = [this.clock(t, true)];
      if (sample)
        lines.push(["X", "Y", "Z", "VeDBA"][this.channel] + " ≈ " + sample[this.channel].toFixed(3) + " g");
      if (row) {
        const [a, b, p, conf, obs, status, raw] = row;
        const ref = {
          gap: "Label gap",
          mixed: "Transition",
          unknown: "Unknown · " + obs,
          matched: obs,
          varied: "Several labels or gaps",
          partial: "Partial coverage",
        }[status];
        lines.push(
          "Observed · " + ref,
          "Predicted · " + (p || "Zoom for detail") + (p === "Uncertain" && raw ? " (" + raw + ")" : ""),
        );
        if (p) lines.push((b - a > 1 ? "Mean confidence · " : "Confidence · ") + pct(conf));
      } else if (this.isTraining) lines.push("No held-out window");
      else if (this.detail.all?.length) {
        const bout = this.detail.all.find((b) => b.left <= t && t < b.right);
        if (bout) lines.push(bout.label + " · " + pct(bout.confidence));
      }
      tip.hidden = false;
      tip.textContent = lines.join("\n");
      tip.style.left =
        Math.max(0, Math.min(plot.clientWidth - tip.offsetWidth, f * plot.clientWidth + 9)) + "px";
    };
    plot.onpointerup = (e) => {
      const x = drag,
        y = fraction(e);
      drag = null;
      this.dragging = false;
      brush.hidden = true;
      if (x !== null && Math.abs(y - x) * plot.clientWidth > 5)
        this.move(elapsed(Math.min(x, y)), Math.abs(y - x) * this.width);
    };
    plot.onpointercancel = () => {
      drag = null;
      this.dragging = false;
      brush.hidden = true;
    };
    plot.onpointerleave = () => {
      cursor.hidden = tip.hidden = true;
    };
    plot.ondblclick = () => this.move(0, this.duration);
    plot.onwheel = (e) => {
      if (!e.ctrlKey && !e.metaKey) return;
      e.preventDefault();
      this.zoom(e.deltaY < 0 ? 0.7 : 1 / 0.7, fraction(e));
    };
    plot.onkeydown = (e) => {
      if (["ArrowLeft", "ArrowRight", "+", "=", "-", "Home"].includes(e.key)) {
        e.preventDefault();
        if (e.key.startsWith("Arrow"))
          this.move(this.start + (e.key === "ArrowRight" ? 0.25 : -0.25) * this.width, this.width);
        else if (e.key === "Home") this.move(0, this.duration);
        else this.zoom(e.key === "-" ? 2 : 0.5);
      }
    };
    for (const b of $$("#explorer [data-zoom]"))
      b.onclick = (e) => {
        e.stopPropagation();
        const z = b.dataset.zoom;
        this.zoom(z === "out" ? 2 : z === "in" ? 0.5 : this.duration / this.width / Number(z));
      };
    $("#pan").oninput = (e) => {
      const left = Number(e.target.value);
      $(".span-label").textContent = this.clock(left) + " – " + this.clock(left + this.width);
    };
    $("#pan").onchange = (e) => {
      e.stopPropagation();
      this.move(+e.target.value, this.width);
    };
    $("#pan-left").onclick = () => this.move(this.start - this.width * 0.7, this.width);
    $("#pan-right").onclick = () => this.move(this.start + this.width * 0.7, this.width);
  }
  boutTable() {
    const d = this.detail;
    const pages = Math.ceil(d.total / this.limit);
    return `<section class="panel bout-table"><div class="row"><h2>Behaviour bouts <span class="tag">${fmt(d.total)}</span>${fieldHelp("bouts", "Behaviour bouts")}</h2>
      <select id="filter" aria-label="Filter bouts"><option value="">All behaviours</option>${Object.keys(
        d.counts,
      )
        .map((l) => option(l, l, this.filter))
        .join("")}</select></div>
      <small>Overlapping this view · Select a start time to zoom</small>
      <div id="bouts">${
        d.total
          ? table(
              ["Start", "Behaviour", "Duration", "Confidence"],
              d.bouts.map((b, i) => [
                `<button class="text" title="${esc(b.start)}" data-bout="${i}">${esc(b.start.slice(11, 19))}</button>`,
                dot(b.label),
                time(b.seconds),
                pct(b.confidence),
              ]),
            )
          : '<p class="note">No matching bouts in this interval.</p>'
      }</div>
      ${
        !this.preview
          ? `<div class="row pager"><select id="bout-limit" aria-label="Bouts per page">${[100, 300, 1000, 2500, 5000].map((n) => option(n, fmt(n) + " / page", this.limit)).join("")}</select>
        <div class="actions"><button id="back-page" aria-label="Previous bouts" ${this.offset ? "" : "disabled"}>‹</button>
        <small>${d.total ? fmt(this.offset + 1) + "–" + fmt(this.offset + d.bouts.length) + " of " + fmt(d.total) : "0"}</small>
        <button id="next-page" aria-label="Next bouts" ${this.offset + this.limit < d.total ? "" : "disabled"}>›</button>
        ${pages > 2 ? `<button id="last-page" aria-label="Last bouts" ${this.offset + this.limit < d.total ? "" : "disabled"}>»</button>` : ""}</div>
      </div>`
          : ""
      }</section>`;
  }
  bindTable() {
    const page = (n) => {
      this.follow = false;
      this.offset = n;
      this.load().catch(error);
    };
    $("#filter").onchange = (e) => {
      e.stopPropagation();
      this.filter = e.target.value;
      page(0);
    };
    if (!this.preview) {
      $("#bout-limit").onchange = (e) => {
        this.limit = +e.target.value;
        page(0);
      };
      $("#back-page").onclick = () => page(this.offset - this.limit);
      $("#next-page").onclick = () => page(this.offset + this.limit);
      if ($("#last-page"))
        $("#last-page").onclick = () => page(Math.floor((this.detail.total - 1) / this.limit) * this.limit);
    }
    $("#bouts").onclick = (e) => {
      const button = e.target.closest("[data-bout]");
      if (!button) return;
      const b = this.detail.bouts[+button.dataset.bout],
        size = Math.max(10, b.seconds * 1.6);
      this.move((b.left + b.right - size) / 2, size).then(() =>
        $(".explorer")?.scrollIntoView({ block: "center" }),
      );
    };
  }
}

function explorer(job, trace, result) {
  const id = state.page + ":" + (job?.id || "sample");
  let a = state.explorer;
  if (!a || a.id !== id || a.preview?.trace !== trace || a.preview?.result !== result) {
    a = state.explorer = new ActivityExplorer(job, trace, result);
    a.id = id;
  }
  a.job = job;
  return `<div id="explorer"><section class="panel live-placeholder" role="status">
    <h2>Activity explorer${fieldHelp("activity", "Activity explorer")}</h2><p>${a.live ? "Preparing the first segment. Predictions will appear here as each batch finishes." : "Loading activity…"}</p>
  </section></div>`;
}
