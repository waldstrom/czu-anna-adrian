"use strict";

// This separate asset describes the all-deer fits. The held-out importance
// table contains macro-F1 drops and cannot recover class-specific SHAP values.
let sensorData, sensorLoading = false, sensorError;
async function loadSensorData() {
  sensorLoading = true;
  try {
    const data = await api("field/study/sensor_shap.json");
    if (data.run_id !== state.study.run_id || data.input_sha256 !== state.study.input_sha256 ||
        data.families.join("|") !== "Accelerometer|Magnetometer|VeDBA" ||
        data.animals !== state.study.animals || !data.per_animal || data.windows !== data.animals * data.per_animal)
      throw Error("Feature attributions do not match the study. Restore the matching report.");
    for (const fit of Object.values(data.models)) prepareSourceViews(fit);
    sensorData = data;
  } catch (e) {
    sensorError = e.message;
    log(e.message);
  } finally {
    sensorLoading = false;
    if (state.page === "paper") render();
  }
}

// Colours use the group identity so hiding magnetic features never recolours other families.
const importanceGroups = { source: "Sensor & family", family: "Feature families", block: "Feature blocks", scale: "Time scales", sensor: "Sensors" };
const groupHeading = () => ({ source: "Feature family", family: "Feature family", block: "Feature block", scale: "Time scale", sensor: "Sensor" })[state.importanceGroup || "source"];
const importancePalette = {
  "Acceleration axes": "#2166ac", "Magnetic axes": "#da6b16", "Local VeDBA": "#247852",
  "Acceleration context": "#80bee5", "Magnetic context": "#ffb65c", "VeDBA context": "#8bd1a8",
  "Cross-scale contrasts": "#8867ae", "Magnitude variation": "#25465a",
  "Dynamic acceleration": "#cf5863", Jerk: "#efca54", "Orientation changes": "#118886",
  Periodicity: "#c0aad7", "Relative posture": "#a13c6b",
  "Local statistics": "#2166ac", "Temporal context": "#f1a24f", Motion: "#168275",
  Accelerometer: "#1f77b4", Magnetometer: "#ff7f0e", VeDBA: "#2ca02c",
  local_1s: "#2166ac", ctx_3s: "#f9bc69", ctx_10s: "#da6b16", ctx_30s: "#984112",
  ctx_3s_minus_10s: "#c0aad7", ctx_3s_minus_30s: "#7653a5",
  motion_1s: "#85d0bc", motion_3s: "#118886", motion_10s: "#205560",
  posture_3s: "#e88596", posture_10s: "#993358",
};
// A derived family is not necessarily a hardware source. Attribute each predictor
// before grouping so a contrast never appears under both of its time windows.
const sourceFamilies = [
  ["Acceleration axes", "#174887"], ["Local VeDBA", "#008375"],
  ["Acceleration context", "#80bfec"], ["VeDBA context", "#71d5c3"],
  ["Magnitude variation", "#24485a"], ["Dynamic acceleration", "#588be0"],
  ["Jerk", "#a3e2ed"], ["Orientation changes", "#4453a0"],
  ["Periodicity", "#bbbaed"], ["Relative posture", "#64558f"],
  ["Acceleration contrasts", "#40789c"], ["VeDBA contrasts", "#215b55"],
  ["Magnetic axes", "#a7440d"], ["Magnetic context", "#ffb255"], ["Magnetic contrasts", "#dd681b"],
];
const sourceLabels = { ACC: "Accelerometer", MAG: "Magnetometer" };
const windowOrder = ["1", "3", "10", "30", "3-10", "3-30"];
const windowLabel = code => code.replaceAll("|", ", ").replaceAll("-", "−");

function sourceInfo(p) {
  const source = { Accelerometer: "ACC", VeDBA: "ACC", Magnetometer: "MAG" }[p.sensor];
  const family = p.family === "Cross-scale contrasts" ?
    { Accelerometer: "Acceleration contrasts", VeDBA: "VeDBA contrasts", Magnetometer: "Magnetic contrasts" }[p.sensor] :
    p.family;
  const match = /^(?:local|motion|posture|ctx)_(\d+)s(?:_minus_(\d+)s)?$/.exec(p.scale);
  const seconds = match && (match[2] ? match[1] + "-" + match[2] : match[1]);
  if (!source || !windowOrder.includes(seconds)) throw Error("Unknown sensor or window in the study report.");
  return { source, family, seconds };
}

function sourceView(fit, expanded) {
  const rows = [], sections = [];
  for (const source of Object.keys(sourceLabels)) {
    const inputs = fit.predictors.filter(p => p.origin.source === source);
    if (!inputs.length) continue;
    const section = { source, count: inputs.length, start: rows.length };
    for (const [family, ink] of sourceFamilies) {
      const members = inputs.filter(p => p.origin.family === family);
      if (!members.length) continue;
      const widths = windowOrder.filter(w => members.some(p => p.origin.seconds === w));
      for (const seconds of expanded ? widths : [widths.join("|")]) {
        const predictors = expanded ? members.filter(p => p.origin.seconds === seconds) : members;
        rows.push({ i: rows.length, source, label: family, seconds, count: predictors.length, ink, predictors });
      }
    }
    section.end = rows.length;
    sections.push(section);
  }
  const classes = fit.classes.map(({ label, total }, j) => {
    const mean_abs = rows.map(row => row.predictors.reduce((a, p) => a + p.mean_abs[j], 0));
    const percent = total ? mean_abs.map(a => 100 * a / total) : null;
    return { label, total, mean_abs, percent };
  });
  for (const section of sections) {
    section.shares = classes.map(row => row.percent?.slice(section.start, section.end).reduce((a,b) => a+b, 0));
  }
  return { names: rows.map(r => r.label), feature_counts: rows.map(r => r.count), rows, sections, classes };
}

function prepareSourceViews(fit) {
  if (!fit.predictors?.length) throw Error("Restore the current report with predictor values.");
  for (const p of fit.predictors) {
    p.origin = sourceInfo(p);
    if (p.mean_abs?.length !== fit.classes.length || !p.mean_abs.every(v => Number.isFinite(v) && v >= 0))
      throw Error("Invalid predictor values in the study report.");
  }
  for (const expanded of [false, true]) {
    const view = sourceView(fit, expanded);
    if (view.feature_counts.reduce((a,b) => a+b, 0) !== fit.predictors.length)
      throw Error("Unclassified predictors in the study report.");
    for (const [j, c] of fit.classes.entries()) {
      const expected = { ACC: c.mean_abs[0] + c.mean_abs[2], MAG: c.mean_abs[1] };
      for (const source of Object.keys(expected)) {
        const sum = view.rows.filter(r => r.source === source)
          .reduce((a, r) => a + view.classes[j].mean_abs[r.i], 0);
        if (Math.abs(sum - expected[source]) > 1e-7) throw Error("Feature contributions do not match the sensor totals.");
      }
    }
    fit.views[expanded ? "sourceWindows" : "source"] = view;
  }
}

function groupLabel(name) {
  return name.replace(/^local_/, "Local ").replace(/^ctx_/, "Context ").replace(/^motion_/, "Motion ")
    .replace(/^posture_/, "Posture ").replace("_minus_", " minus ").replace(/(\d+)s/g, "$1 s");
}
function importanceView(fit, group = state.importanceGroup || "source") {
  if (group === "source" && state.importanceStyle === "windows") return fit.views?.sourceWindows;
  if (group === "sensor") return { names: sensorData.families, feature_counts: fit.feature_counts, classes: fit.classes };
  return fit.views?.[group];
}
function validSensorFit(model, fit) {
  if (!model || !fit?.predictors?.length || !sensorData || (fit.feature_counts?.[1] > 0) !== model.mag)
    return false;
  const view = importanceView(fit), n = view?.names?.length;
  if (!n || view.feature_counts?.length !== n || view.classes?.length !== model.classes.length ||
      view.feature_counts.reduce((a,b) => a + b, 0) !== fit.predictors.length ||
      !view.feature_counts.every((count) => Number.isInteger(count) && count >= 0)) return false;
  return view.classes.every((row, i) =>
    row.label === model.classes[i].label && row.mean_abs?.length === n &&
    row.mean_abs.every((v, j) => Number.isFinite(v) && v >= 0 && (view.feature_counts[j] || v === 0)) &&
    Number.isFinite(row.total) && Math.abs(row.total - fit.classes[i].total) < 1e-6 &&
    Math.abs(row.mean_abs.reduce((a, b) => a + b, 0) - row.total) < 1e-6 &&
    (row.total === 0 ? row.percent === null :
      row.percent?.length === n && row.percent.every((v, j) =>
        Number.isFinite(v) && v >= 0 && Math.abs(v - 100 * row.mean_abs[j] / row.total) < 1e-4))
  );
}
function groupKeys(view) {
  if (view.rows) return view.rows;
  return view.names.flatMap((name, i) => view.feature_counts[i] ?
    [{ i, label: groupLabel(name), ink: importancePalette[name] || "#567", count: view.feature_counts[i] }] : []);
}
function contrastInk(hex) {
  const rgb = hex.slice(1).match(/../g).map(x => parseInt(x, 16) / 255)
    .map(x => x <= 0.04045 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4);
  return .2126 * rgb[0] + .7152 * rgb[1] + .0722 * rgb[2] > .179 ? "#080f16" : "#fff";
}
function behaviourLabel(label, x, y, size = 14) {
  const words = label.split(" ").map((word, i) =>
    `<tspan x="${x}" y="${y + i * (size + 2)}">${esc(word)}</tspan>`).join("");
  return `<text font-size="${size}">${words}</text>`;
}
function importanceBars(view, keys) {
  const compact = keys.length <= 4;
  const right = compact ? 869 : 644, left = 75, top = compact ? 111 : 88, bottom = 449;
  const pitch = (right - left) / view.classes.length, width = pitch * .72;
  const heights = (p) => (bottom - top) * p / 100;
  const bars = view.classes.map((row, j) => {
    const x = left + (j + .5) * pitch;
    let y = bottom;
    const segments = row.percent ? keys.map(({ label, i, ink }) => {
      const share = row.percent[i], h = heights(share);
      y -= h;
      if (!share) return "";
      return `<g><title>${esc(row.label)} · ${esc(label)} · ${share.toFixed(2)}%</title>
        <rect x="${x - width / 2}" y="${y}" width="${width}" height="${h}" fill="${ink}"/>
        ${h >= 16 ? `<text x="${x}" y="${y + h / 2 + 4.5}" font-weight="bold" font-size="${compact ? 15 : 13}" fill="${contrastInk(ink)}">${share.toFixed(1)}%</text>` : ""}</g>`;
    }).join("") : `<text x="${x}" y="270">N/A</text>`;
    return segments + behaviourLabel(row.label, x, 472, compact ? 16 : 14);
  }).join("");
  // In a long key the first (bottom) stack is the bottom legend entry.
  const legend = keys.map(({ label, count, ink }, j) => {
    const x = compact ? 450 + (j - (keys.length - 1) / 2) * 201 - (label.length * 3.85 + 10) : 668;
    const y = compact ? 81 : 429 - j * Math.min(30, 312 / (keys.length - 1));
    return `<rect x="${x}" y="${y - 8}" width="14" height="14" fill="${ink}"/>
      <text text-anchor="start" x="${x + 21}" y="${y + 4}">${esc(label)}</text>
      ${compact ? "" : `<text x="883" y="${y + 4}" fill="#485d65" text-anchor="end">${count}</text>`}`;
  }).join("");
  return `<g font-size="${compact ? 15 : 14}">${legend}</g>
    ${compact ? "" : `<g font-size="13" font-weight="bold"><text x="668" y="90" text-anchor="start">${groupHeading()}</text><text x="883" y="90" text-anchor="end">Features</text></g>`}
    ${[0, 20, 40, 60, 80, 100].map(t =>
      `<path d="M${left} ${bottom - heights(t)}H${right}" stroke="#d4dddf"/>
       <text text-anchor="end" x="${left - 11}" y="${bottom + 5 - heights(t)}">${t}</text>`).join("")}
    <text transform="translate(21 275) rotate(-90)">Relative feature importance (%)</text>
    ${bars}<path d="M${left} ${top}V${bottom}H${right}" stroke="#233" fill="none"/>
    <text x="${(right + left) / 2}" y="518">Behaviour class</text>`;
}
function importanceMatrix(view, keys) {
  const left = 246, dx = 636 / view.classes.length, dy = Math.min(58, 363 / keys.length);
  const top = 123 + (363 - dy * keys.length) / 2;
  const labels = view.classes.map((row, j) =>
    behaviourLabel(row.label, left + (j + .5) * dx, top - (row.label.includes(" ") ? 28 : 12))).join("");
  const cells = keys.map(({ i, label, count }, index) => {
    const y = top + index * dy, cy = y + dy / 2 + 5;
    return `<text x="17" y="${cy}" text-anchor="start">${esc(label)}</text>
      <text x="232" y="${cy}" text-anchor="end" fill="#506871">${count}</text>` +
      view.classes.map((row, j) => {
        const v = row.percent?.[i], x = left + j * dx;
        const value = v == null ? "N/A" : v > 0 && v < .005 ? "&lt;0.01" : v.toFixed(2);
        // Fixed linear colour scale within the view. Use a smaller upper bound for detailed groupings.
        const limit = keys.length > 4 ? 50 : 100;
        const f = Math.min(1, (v || 0) / limit);
        const ink = "#" + [242,248,248].map((a,k) =>
          Math.round(a + f * ([10,80,93][k] - a)).toString(16).padStart(2, "0")).join("");
        return `<g><title>${esc(row.label)} · ${esc(label)} · ${value}%</title>
          <rect x="${x}" y="${y}" width="${dx-2}" height="${dy-2}" fill="${ink}"/>
          <text x="${x+dx/2-1}" y="${cy-1}" fill="${contrastInk(ink)}">${value}</text></g>`;
      }).join("");
  }).join("");
  return `<g font-size="15"><text x="17" y="${top-12}" font-weight="bold" text-anchor="start">${groupHeading()}</text>
    <text x="232" y="${top-12}" font-weight="bold" text-anchor="end">Features</text>${labels}${cells}</g>
    <text x="450" y="516" font-size="14" fill="#43555d">Relative importance (%) · Each column totals 100% before rounding</text>`;
}
function sourcePercent(v, digits = 2) {
  if (v == null) return "N/A";
  return v > 0 && v < .005 ? "&lt;0.01" : v.toFixed(digits);
}

function sourceBars(view) {
  const left = 78, right = 730, top = 98, bottom = 550;
  const pitch = (right - left) / view.classes.length;
  const lineHeight = Math.min(32, 462 / view.rows.length);
  let y = 132;
  const legend = view.sections.map(section => {
    const { source, start, end, count } = section;
    const heading = `<rect x="770" y="${y - 22}" width="392" height="32" rx="3" fill="${sourceColour(source)}"/>
      <text x="782" y="${y}" text-anchor="start" font-weight="bold" fill="#fff">${sourceLabels[source]} (${source})</text>
      <text x="1150" y="${y}" text-anchor="end" fill="#fff" font-weight="bold">${count}</text>`;
    y += 34;
    const items = view.rows.slice(start, end).map(r => {
      const cy = y;
      y += lineHeight;
      return `<rect x="779" y="${cy-13}" width="15" height="15" fill="${r.ink}"/>
        <text x="802" y="${cy}" text-anchor="start">${esc(r.label)}</text>
        <text x="1046" y="${cy}">${windowLabel(r.seconds)}</text>
        <text x="1150" y="${cy}" text-anchor="end">${r.count}</text>`;
    }).join("");
    y += 9;
    return heading + items;
  }).join("");
  const bars = view.classes.map((row, j) => {
    const x = left + (j + .5) * pitch, width = pitch * .74;
    let yy = top;
    const segments = row.percent ? view.rows.map(r => {
      const share = row.percent[r.i], h = (bottom - top) * share / 100;
      yy += h;
      if (!share) return "";
      return `<g><title>${esc(row.label)} · ${r.source} · ${esc(r.label)} · ${windowLabel(r.seconds)} s · ${sourcePercent(share)}%</title>
        <rect x="${x-width/2}" y="${yy-h}" width="${width}" height="${h}" fill="${r.ink}"/>
        ${h >= 19 ? `<text x="${x}" y="${yy-h/2+5}" fill="${contrastInk(r.ink)}" font-weight="bold" font-size="15">${share.toFixed(1)}%</text>` : ""}</g>`;
    }).join("") : `<text x="${x}" y="320">N/A</text>`;
    return segments + behaviourLabel(row.label, x, 574, 16);
  }).join("");
  const totals = view.sections.map(({ source, shares }, n) => {
    const cy = 625 + 31*n;
    return `<rect x="14" y="${cy-20}" width="716" height="29" rx="2" fill="${source === "ACC" ? "#e9f2fa" : "#fff1df"}"/>
      <g font-weight="bold" fill="${sourceColour(source)}"><text x="46" y="${cy}">${source}</text>
      ${shares.map((v,j) => `<text x="${left+(j+.5)*pitch}" y="${cy}">${sourcePercent(v)}%</text>`).join("")}</g>`;
  }).join("");
  return `<g font-weight="bold" font-size="15"><text x="779" y="96" text-anchor="start">Feature family</text>
    <text x="1046" y="96">Windows (s)</text><text x="1150" y="96" text-anchor="end">n</text></g>
    ${legend}
    ${[0,20,40,60,80,100].map(t => `<path d="M${left} ${bottom-(bottom-top)*t/100}H${right}" stroke="#d9e2e8"/>
      <text x="${left-12}" y="${bottom+5-(bottom-top)*t/100}" text-anchor="end">${t}</text>`).join("")}
    <text transform="translate(22 326) rotate(-90)" font-size="18">Relative feature importance (%)</text>
    ${bars}<path d="M${left} ${top}V${bottom}H${right}" stroke="#243c4b" fill="none"/>
    ${totals}`;
}
function sourceColour(source) {
  return source === "MAG" ? "#9c420b" : "#174e77";
}
function sourceHeatmap(view, step) {
  const left = 414, dx = 748 / view.classes.length;
  const labels = view.classes.map((c, j) =>
    behaviourLabel(c.label, left+(j+.5)*dx, c.label.includes(" ") ? 91 : 109, 17)).join("");
  let y = 121;
  const sections = view.sections.map(section => {
    const { source, start, end, count, shares } = section;
    const heading = `<rect x="17" y="${y}" width="1145" height="36" rx="2" fill="${sourceColour(source)}"/>
      <g fill="#fff" font-weight="bold"><text x="30" y="${y+24}" text-anchor="start">${sourceLabels[source]} (${source})</text>
      <text x="302" y="${y+24}">Total</text><text x="394" y="${y+24}" text-anchor="end">${count}</text>
      ${shares.map((v, j) => `<text x="${left+(j+.5)*dx}" y="${y+24}">${sourcePercent(v)}%</text>`).join("")}</g>`;
    y += 39;
    const rows = view.rows.slice(start, end).map(r => {
      const cy = y + step/2 + 5;
      const cells = view.classes.map((c, j) => {
        const v = c.percent?.[r.i], x = left + j*dx;
        const value = sourcePercent(v);
        const light = source === "ACC" ? [243,248,253] : [255,248,239];
        const dark = source === "ACC" ? [17,81,130] : [159,65,9];
        // One fixed 0–50% scale for individual rows across sensors, windows and fits.
        const ink = "#" + light.map((l,k) => Math.round(l + Math.min(1, (v || 0)/50)*(dark[k]-l))
          .toString(16).padStart(2, "0")).join("");
        return `<g><title>${esc(c.label)} · ${source} · ${esc(r.label)} · ${windowLabel(r.seconds)} s · ${value}%</title>
          <rect x="${x}" y="${y}" width="${dx-2}" height="${step-2}" fill="${ink}"/>
          <text x="${x+dx/2-1}" y="${cy}" fill="${contrastInk(ink)}">${value}</text></g>`;
      }).join("");
      const label = r.i > 0 && view.rows[r.i-1].label === r.label ? "" : esc(r.label);
      const line = label ? `<path d="M18 ${y-1} H410" stroke="#dbe4ea"/>` : "";
      y += step;
      return `${line}<text x="30" y="${cy}" text-anchor="start">${label}</text>
        <text x="302" y="${cy}">${windowLabel(r.seconds)}</text>
        <text x="394" y="${cy}" text-anchor="end" fill="#415564">${r.count}</text>${cells}`;
    }).join("");
    y += 8;
    return heading + rows;
  }).join("");
  return `<g font-weight="bold"><text x="30" y="109" text-anchor="start">Feature family</text>
    <text x="302" y="109">Windows (s)</text><text x="394" y="109" text-anchor="end">n</text>
    ${labels}</g>${sections}`;
}

function sourceSvg(model, fit, view) {
  const matrix = state.importanceStyle === "matrix" || state.importanceStyle === "windows";
  const step = state.importanceStyle === "windows" ? 30 : 35;
  const height = matrix ? 190 + 47 * view.sections.length + step * view.rows.length : 730;
  const title = "Feature importance by sensor and time window";
  const subtitle = `${esc(labelFor(model))} · ${fit.predictors.length} predictors · TreeSHAP · ${fmt(sensorData.windows)} sampled seconds · Fit on all ${sensorData.animals} deer`;
  return `<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="${height}" viewBox="0 0 1180 ${height}" role="img"
    aria-label="${title} for ${esc(labelFor(model))}" font-family="Arial, Helvetica, sans-serif" text-anchor="middle" fill="#182c3a" font-size="17">
    <title>${title}</title>
    <desc>Mean absolute TreeSHAP shares per class grouped by the physical sensor. VeDBA is derived from acceleration. Window widths are nominal. Sensor totals include their component families.</desc>
    <rect width="1180" height="${height}" fill="#fff"/>
    <text x="590" y="33" font-size="26" font-weight="bold">${title}</text>
    <text x="590" y="61" fill="#465f70" font-size="18">${subtitle}</text>
    ${matrix ? sourceHeatmap(view, step) : sourceBars(view)}
    <g fill="#435766" font-size="16">
      <text x="590" y="${height-38}">Relative importance per class (%) · n = predictors · VeDBA is derived from acceleration</text>
      <text x="590" y="${height-14}">Nominal centred windows in seconds · 3−10 and 3−30 subtract the 10 s or 30 s value from the 3 s value.</text>
    </g>
  </svg>`;
}


function sensorSvg(model, fit) {
  const view = importanceView(fit), keys = groupKeys(view);
  if (view.rows) return sourceSvg(model, fit, view);
  const title = {
    family: "Feature importance by behaviour class",
    scale: "Feature importance by time scale",
    block: "Feature importance by extraction block",
    sensor: "Sensor-wise feature importance by behaviour class",
  }[state.importanceGroup || "source"];
  const subtitle = esc(labelFor(model)) + " · Fit on all " + sensorData.animals + " deer · TreeSHAP · " + fmt(sensorData.windows) + " sampled seconds";
  const matrix = state.importanceStyle === "matrix";
  return `<svg xmlns="http://www.w3.org/2000/svg" width="900" height="532" viewBox="0 0 900 532" role="img"
    aria-label="${title} for ${esc(labelFor(model))}" font-family="Arial, Helvetica, sans-serif" text-anchor="middle" fill="#182c34" font-size="16">
    <title>${title}</title>
    <desc>Relative feature importance for each XGBoost output in the all-deer fit. Each column sums to 100% using mean absolute TreeSHAP values, excluding the bias. VeDBA is derived from acceleration.</desc>
    <rect width="900" height="532" fill="#fff"/>
    <text x="450" y="31" font-size="23" font-weight="bold">${title}</text>
    <text x="450" y="56" fill="#455a63">${subtitle}</text>
    ${matrix ? importanceMatrix(view, keys) : importanceBars(view, keys)}
  </svg>`;
}

function compactSensorChart(view, keys) {
  const ix = Math.min(state.importanceClass || 0, view.classes.length - 1);
  const row = view.classes[ix];
  const values = keys.map(({ i, label, count, ink, seconds }) => {
    const value = row.percent?.[i];
    const section = view.sections?.find(s => s.start === i);
    const header = section ? `<li class="source-total" style="background:${sourceColour(section.source)}">
      <b>${sourceLabels[section.source]} (${section.source}) · ${section.count}</b><b>${sourcePercent(section.shares[ix])}%</b></li>` : "";
    return `${header}<li><span><i class="dot" style="background:${ink}"></i>${esc(label)} (${count})${seconds ? `<small>${windowLabel(seconds)} s</small>` : ""}</span>
      <b>${value == null ? "N/A" : sourcePercent(value) + "%"}</b></li>`;
  }).join("");
  const bar = row.percent ? keys.map(({ ink, i }) =>
    `<i style="background:${ink};flex:${row.percent[i]}"></i>`).join("") : "";
  return `<div class="sensor-compact"><label>Behaviour class<select id="importance-class">
    ${view.classes.map((c, j) => option(j, c.label, ix)).join("")}</select></label>
    <div class="stack" aria-hidden="true">${bar}</div><ul>${values}</ul></div>`;
}

function handleImportanceChange(el) {
  const selectors = {
    "importance-group": "importanceGroup",
    "importance-style": "importanceStyle",
    "importance-class": "importanceClass",
  };
  if (!Object.hasOwn(selectors, el.id)) return false;
  state[selectors[el.id]] = el.id === "importance-class" ? Number(el.value) : el.value;
  if (el.id === "importance-group" && el.value !== "source" && state.importanceStyle === "windows")
    state.importanceStyle = "matrix";

  // Keep the recording, model grid and any open reference material in place.
  const panel = el.closest(".sensor-shap");
  const expanded = panel.querySelector("details").open;
  panel.outerHTML = sensorChart(currentStudy(panel.dataset.fit));
  const details = $(".sensor-shap details");
  if (details) details.open = expanded;
  $("#" + el.id)?.focus({ preventScroll: true });
  return true;
}

function sensorChart(model) {
  if (!model.packaged)
    return '<p class="note">Class-specific feature importance is available for the four saved XGBoost fits. Choose Motion with both sensors or Relative posture with acceleration only.</p>';
  if (!sensorData) {
    if (sensorError) return `<p role="alert" class="note">Feature importance unavailable. ${esc(sensorError)}</p>`;
    if (!sensorLoading) loadSensorData();
    return '<p role="status">Loading feature importance by behaviour…</p>';
  }
  const fit = sensorData.models?.[model.id];
  if (!validSensorFit(model, fit)) return '<p class="note">No matching feature report. Restore the current sensor_shap.json file.</p>';
  const group = state.importanceGroup || "source", view = importanceView(fit), keys = groupKeys(view);
  const note = {
    source: `${model.mag ? "ACC and MAG show the total share for each sensor." : "This model uses acceleration only."} VeDBA is derived from acceleration (ACC). Choose Heatmap by window to see the contribution at each duration.`,
    family: "The families separate one-second summaries, longer context and motion descriptors. Differences between time scales form their own family.",
    block: "Blocks show which stage of feature extraction produced each predictor. The context block includes differences between time scales.",
    scale: "Each predictor belongs to one window or one pair of windows. A contrast subtracts the longer window from the three-second window.",
    sensor: "The accelerometer group includes orientation and posture. VeDBA is derived from acceleration and shown separately.",
  }[group];
  const entries = keys.map(({ i, label, count, ink, seconds, source }) => [
    ...(view.rows ? [source, windowLabel(seconds)] : []),
    `<i class="dot" style="background:${ink}"></i> ${esc(label)}`, count,
    ...view.classes.map((row) => row.percent ? sourcePercent(row.percent[i]) + "%" : "N/A"),
  ]);
  return `<section class="panel sensor-shap${view.rows ? " by-source" : ""}${["matrix", "windows"].includes(state.importanceStyle) ? " matrix" : ""}" data-fit="${esc(model.id)}">
    <div class="row"><div><span class="smallcap">Final fit · TreeSHAP</span>
      <h2>Feature importance by behaviour${fieldHelp("sensors", "feature importance by behaviour")}</h2></div>
      <div class="actions">
        <label>Group predictors by<select id="importance-group" aria-label="Group predictors by">
          ${Object.entries(importanceGroups).map(([key, name]) => option(key, name, group)).join("")}
        </select></label>
        <label>Chart format<select id="importance-style" aria-label="Chart format">
          ${option("bars", "Stacked bars", state.importanceStyle || "bars")}${option("matrix", "Heatmap", state.importanceStyle)}
          ${view.rows ? option("windows", "Heatmap by window", state.importanceStyle) : ""}
        </select></label>
      </div>
    </div>
    <p><b>${fit.predictors.length} predictors · ${keys.length} groups.</b> ${note}</p>
    <div class="sensor-plot" role="region" aria-label="Feature contribution chart" tabindex="0">${sensorSvg(model, fit)}</div>
    ${compactSensorChart(view, keys)}
    <div class="downloads">${button("sensor-svg", "Figure SVG", "down")}${button("sensor-png", "Figure PNG", "down")}
      ${button("sensor-csv", "Group values CSV", "down")}${button("predictor-csv", "Predictors CSV", "down")}</div>
    <p class="note">Each class totals 100% before rounding. ${state.importanceStyle === "matrix" || state.importanceStyle === "windows" ? "Darker cells indicate a larger share. Colour saturates at " + (view.rows || keys.length > 4 ? 50 : 100) + "%. " : ""} This explains ${esc(labelFor(model))} fitted on all ${sensorData.animals} deer. See the animal holdouts for performance on unseen deer.</p>
    <details><summary>Values and calculation</summary>
      ${table([...(view.rows ? ["Sensor", "Windows (s)"] : []), groupHeading(), "Features", ...view.classes.map(c => esc(c.label))], entries)}
      ${view.rows ? "<p>Window widths are nominal and centred. 3−10 means the 3 s statistic minus the 10 s statistic. 3−30 uses the 30 s statistic instead. Each difference counts once. Filtering, the 2 s static acceleration estimate and recording boundaries affect the raw samples used.</p>" : ""}
      <p>For each class score we used the same ${fmt(sensorData.windows)} labelled seconds, ${fmt(sensorData.per_animal)} per deer.
      We averaged absolute TreeSHAP values on the raw score scale, excluded the bias and summed by group. Each sum is divided by the total for that class. Each predictor appears once per view.</p>
      <p>Correlations and feature counts affect the shares. Use the paired comparisons to assess the effect of removing magnetometry. The predictor CSV includes the group assignments and individual contributions.</p>
      <div class="downloads">${studyLink("sensor_shap.json", "All fits and sampled seconds")}</div>
    </details>
  </section>`;
}

async function exportSensorPng(svg, name) {
  const img = new Image();
  img.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(svg);
  await img.decode();
  const canvas = document.createElement("canvas");
  canvas.width = img.naturalWidth * 4;
  canvas.height = img.naturalHeight * 4;
  canvas.getContext("2d").drawImage(img, 0, 0, canvas.width, canvas.height);
  const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
  if (!blob) throw Error("PNG export failed. Try the SVG figure.");
  downloadLocal(name + ".png", blob, "image/png");
}

function handleSensorDownload(action) {
  if (!["sensor-svg", "sensor-png", "sensor-csv", "predictor-csv"].includes(action)) return false;
  const id = $(".sensor-shap")?.dataset.fit;
  const model = currentStudy(id), fit = sensorData?.models?.[id];
  if (!validSensorFit(model, fit)) throw Error("Choose a packaged study model first.");
  const group = state.importanceGroup || "source";
  const view = importanceView(fit);
  const name = id + "-" + group + "-shap" + (state.importanceStyle === "windows" ? "-windows" : "");
  if (action === "sensor-csv" || action === "predictor-csv") {
    const individual = action === "predictor-csv";
    const groupFields = view.rows ? ["source", "family", "window_seconds"] : [group];
    const columns = ["model", "fit", "behaviour",
      ...(individual ? ["predictor", "family", "block", "scale", "sensor", "source", "source_family", "window_seconds", "mean_abs_shap"] :
        [...groupFields, "features", "mean_abs_shap_sum"]),
      "total_mean_abs_shap", "percent", "windows", "windows_per_deer", "seed", "model_sha256", "sample_sha256"];
    const rows = view.classes.flatMap((row, j) => {
      const entries = individual ? fit.predictors.map(p => [
        p.name, p.family, p.block, p.scale, p.sensor, p.origin.source, p.origin.family, p.origin.seconds, p.mean_abs[j], fit.classes[j].total,
        fit.classes[j].total ? 100 * p.mean_abs[j] / fit.classes[j].total : "",
      ]) : view.names.map((groupName, i) => [
        ...(view.rows ? [view.rows[i].source, groupName, view.rows[i].seconds] : [groupName]), view.feature_counts[i], row.mean_abs[i], row.total, row.percent?.[i] ?? "",
      ]);
      return entries.map(entry => [id, "all_deer", row.label, ...entry, sensorData.windows,
        sensorData.per_animal, sensorData.seed, fit.sha256, sensorData.sample_sha256]);
    });
    const csvField = value => /[",\r\n]/.test(value) ? '"' + String(value).replaceAll('"', '""') + '"' : value;
    const csv = [columns, ...rows].map(row => row.map(csvField).join(",")).join("\r\n") + "\r\n";
    downloadLocal((individual ? id + "-predictors" : name) + ".csv", csv, "text/csv");
  } else {
    const svg = sensorSvg(model, fit);
    const file = name + (state.importanceStyle === "matrix" ? "-heatmap" : "");
    if (action === "sensor-svg") downloadLocal(file + ".svg", svg, "image/svg+xml");
    else exportSensorPng(svg, file).catch(error);
  }
  return true;
}
