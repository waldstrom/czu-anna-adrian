"use strict";

// Read local File objects in bounded blocks. Keep byte offsets and row counts
// per block only. Changing a time range rereads at most its two edge blocks.
const BLOCK = 4 * 1024 * 1024;
const ROW_LIMIT = 65536;
let recording;

// A single-byte decoder preserves byte positions even for multibyte UTF-8
// identifiers. Delimiters, quotes and timestamps are ASCII. The client sends
// slices of the original file verbatim, never the decoded strings.
const decoder = new TextDecoder("windows-1252");
async function blockAt(file, start) {
  const bytes = new Uint8Array(await file.slice(start, start + BLOCK).arrayBuffer());
  const end = start + bytes.length === file.size ? bytes.length : bytes.lastIndexOf(10) + 1;
  if (!end) throw Error("No line break in a block. Use one measurement per line.");
  return decoder.decode(bytes.subarray(0, end));
}

function field(line, separator, index) {
  let begin = 0;
  for (let i = 0; i <= index; i++) {
    const quoted = line[begin] === '"';
    let end;
    if (quoted) {
      let quote = begin;
      do {
        quote = line.indexOf('"', quote + 1);
        if (quote < 0) throw Error("Multiline or malformed quoted field.");
        if (line[quote + 1] !== '"') break;
        quote++;
      } while (true);
      end = quote + 1;
    } else {
      end = line.indexOf(separator, begin);
      if (end < 0) end = line.length;
    }
    if (i === index) return (quoted ? line.slice(begin + 1, end - 1) : line.slice(begin, end)).trim();
    if (line[end] !== separator) throw Error("Incomplete measurement.");
    begin = end + 1;
  }
}

function clockReader({ fields, separator }, rate) {
  const synthetic = fields.timestamp == null && fields.date == null && fields.time == null;
  if (synthetic && !(rate >= 1 && rate <= 1000)) throw Error("Enter the source rate in Hz, then try again.");
  if (!synthetic && fields.timestamp == null && (fields.date == null || fields.time == null))
    throw Error("Supply both Date and Time, or one Timestamp column.");
  let lastDate, midnight, offsetClock;
  const read = (line, row) => {
    if (synthetic) return Math.floor(Math.round(row * (1e9 / rate)) / 1e6);
    let date, time;
    if (fields.timestamp != null) {
      const stamp = field(line, separator, fields.timestamp);
      const split = stamp.search(/[T ]/);
      date = stamp.slice(0, split);
      time = stamp.slice(split + 1);
    } else {
      date = field(line, separator, fields.date);
      time = field(line, separator, fields.time);
    }
    if (lastDate !== date) {
      const dmy = /^(\d{1,2})\/(\d{1,2})\/(\d{4})$/.exec(date);
      const ymd = /^(\d{4})-(\d\d)-(\d\d)$/.exec(date);
      if (!dmy && !ymd) throw Error("Use DD/MM/YYYY or YYYY-MM-DD dates.");
      const [year, month, day] = dmy ? [+dmy[3], +dmy[2], +dmy[1]] : ymd.slice(1).map(Number);
      midnight = Date.UTC(year, month - 1, day);
      if (month < 1 || month > 12 || new Date(midnight).getUTCDate() !== day) throw Error("Invalid date.");
      lastDate = date;
    }
    const t = /^(\d{1,2}):(\d\d):(\d\d)(?:[.,](\d{1,9}))?(Z|([+-])(\d\d):?(\d\d))?$/.exec(time);
    if (!t || +t[1] >= 24 || +t[2] >= 60 || +t[3] >= 60 || +t[7] >= 24 || +t[8] >= 60)
      throw Error("Use HH:MM:SS with optional fractions and UTC offset.");
    if (offsetClock != null && offsetClock !== Boolean(t[5])) throw Error("Mixed clock offsets.");
    offsetClock = Boolean(t[5]);
    const zone = t[6] ? (t[6] === "-" ? -1 : 1) * (+t[7] * 60 + +t[8]) : 0;
    // Boundaries are exact integer milliseconds. Taking the floor gives the
    // correct comparison to each boundary, even for nanosecond timestamps.
    const fraction = t[4] || "";
    read.sub = Number(fraction.slice(3).padEnd(6, "0"));
    return midnight + ((+t[1] * 60 + +t[2] - zone) * 60 + +t[3]) * 1000 +
      Number(fraction.slice(0, 3).padEnd(3, "0"));
  };
  read.sub = 0;
  return { read, synthetic, usesUTC: () => offsetClock };
}

function eachRow(text, row, read, visit) {
  let pos = 0;
  while (pos < text.length) {
    let end = text.indexOf("\n", pos);
    if (end < 0) end = text.length;
    if (end - pos > ROW_LIMIT) throw Error("Measurement exceeds 64 KiB.");
    const line = text.slice(pos, text[end - 1] === "\r" ? end - 1 : end);
    try {
      if (visit(read(line, row), pos, row) === false) break;
    } catch (err) {
      throw Error(`Row ${row + 1}: ${err.message}`);
    }
    row++;
    pos = end + 1;
  }
}

async function index({ file, layout, rate }) {
  const clock = clockReader(layout, rate);
  let header = 0;
  if (layout.has_header) {
    header = new Uint8Array(await file.slice(0, ROW_LIMIT).arrayBuffer()).indexOf(10) + 1;
    if (!header) throw Error("No complete header line.");
  }
  const blocks = [];
  let pos = header, rows = 0, first, last, sub = 0, repeated = false, whole = true;
  let breaks = 0, lastUpdate = 0;
  const intervals = [];
  while (pos < file.size) {
    const text = await blockAt(file, pos);
    const row = rows;
    eachRow(text, row, clock.read, (ms) => {
      if (last != null) {
        if (ms < last || (ms === last && clock.read.sub < sub))
          throw Error("Clock moved backwards. Import by row or use the standard import for separate sessions.");
        if (ms === last && clock.read.sub === sub) repeated = true;
        if (ms - last > 60000) breaks++;
        if (ms > last && intervals.length < 4096) intervals.push(ms - last);
      }
      if (ms % 1000 || clock.read.sub) whole = false;
      first ??= ms;
      last = ms;
      sub = clock.read.sub;
      rows++;
    });
    blocks.push({ pos, row, last });
    pos += text.length;
    if (performance.now() - lastUpdate > 120) {
      self.postMessage({ type: "progress", bytes: pos, rows });
      lastUpdate = performance.now();
    }
  }
  if (rows < 2 || last === first) throw Error("No usable time span found.");
  intervals.sort((a, b) => a - b);
  const step = repeated && whole ? 1000 : 1;
  const period = clock.synthetic ? 1000 / rate : intervals[Math.floor(intervals.length / 2)];
  const stop = last + (step === 1000 ? 1000 : Math.max(1, Math.min(1000, Math.round(period))));
  recording = { file, layout, rate, blocks, rows };
  self.postMessage({ type: "ready", first, stop, last, step, rows, header, breaks,
    synthetic: clock.synthetic, utc: clock.usesUTC() });
}

async function boundary(ms) {
  const { file, blocks, layout, rate, rows } = recording;
  let low = 0, high = blocks.length;
  while (low < high) {
    const mid = Math.floor((low + high) / 2);
    if (blocks[mid].last < ms) low = mid + 1;
    else high = mid;
  }
  if (low === blocks.length) return { pos: file.size, row: rows };
  const block = blocks[low];
  const text = await blockAt(file, block.pos);
  let found;
  eachRow(text, block.row, clockReader(layout, rate).read, (value, pos, row) => {
    if (value >= ms) {
      found = { pos: block.pos + pos, row };
      return false;
    }
  });
  if (!found) throw Error("The file changed while reading. Reselect the original.");
  return found;
}

let latest = 0;
self.onmessage = async ({ data }) => {
  try {
    if (data.type === "index") return await index(data);
    const { start, end, id } = data;
    latest = id;
    const left = await boundary(start);
    if (latest !== id) return;
    const right = await boundary(end);
    if (latest === id) self.postMessage({ type: "range", id, left, right });
  } catch (err) {
    self.postMessage({ type: "error", message: err.message });
  }
};
