"use strict";

// Read local File objects in bounded blocks. Keep byte offsets and row counts
// per block plus daily totals. Only partial blocks need rereading on a date change.
const BLOCK = 4 * 1024 * 1024;
const ROW_LIMIT = 65536;
const recordings = new Map();
const DAY = 86400000;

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

function field(line, separator, index, cursor = null) {
  let begin = cursor?.next || 0;
  for (let i = cursor?.index || 0; i <= index; i++) {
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
    if (i === index) {
      if (cursor) {
        cursor.next = end+1;
        cursor.index = i+1;
      }
      return (quoted ? line.slice(begin + 1, end - 1) : line.slice(begin, end)).trim();
    }
    if (line[end] !== separator) throw Error("Incomplete measurement.");
    begin = end + 1;
  }
}

function clockReader({ fields, separator }, rate) {
  const synthetic = fields.timestamp == null && fields.date == null && fields.time == null;
  if (synthetic && !(rate >= 1 && rate <= 1000)) throw Error("Enter the source rate in Hz, then try again.");
  if (!synthetic && fields.timestamp == null && (fields.date == null || fields.time == null))
    throw Error("Supply both Date and Time, or one Timestamp column.");
  let lastDate, lastTime, lastMS, midnight, offsetClock;
  const cursor = {next: 0, index: 0};
  const read = (line, row) => {
    if (synthetic) return Math.floor(Math.round(row * (1e9 / rate)) / 1e6);
    let date, time;
    if (fields.timestamp != null) {
      const stamp = field(line, separator, fields.timestamp);
      const split = stamp.search(/[T ]/);
      date = stamp.slice(0, split);
      time = stamp.slice(split + 1);
    } else {
      // Visit each source field at most once, including wide DDMT exports
      // where Date and Time follow all six sensor axes.
      cursor.next = cursor.index = 0;
      if (fields.date < fields.time) {
        date = field(line, separator, fields.date, cursor);
        time = field(line, separator, fields.time, cursor);
      } else {
        time = field(line, separator, fields.time, cursor);
        date = field(line, separator, fields.date, cursor);
      }
    }
    // A whole-second logger often repeats a timestamp ten times or more.
    if (lastDate === date && lastTime === time) return lastMS;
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
    lastTime = time;
    lastMS = midnight + ((+t[1] * 60 + +t[2] - zone) * 60 + +t[3]) * 1000 +
      Number(fraction.slice(0, 3).padEnd(3, "0"));
    return lastMS;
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

async function index({ file, key, layout, rate }) {
  const clock = clockReader(layout, rate);
  let header = 0;
  if (layout.has_header) {
    header = new Uint8Array(await file.slice(0, ROW_LIMIT).arrayBuffer()).indexOf(10) + 1;
    if (!header) throw Error("No complete header line.");
  }
  const blocks = [], days = new Map();
  let pos = header, rows = 0, first = Infinity, last = -Infinity, prev, sub = 0;
  let repeated = false, whole = true, breaks = 0, resets = 0, lastUpdate = 0, day;
  const intervals = [];
  while (pos < file.size) {
    const text = await blockAt(file, pos);
    const block = { pos, row: rows, min: Infinity, max: -Infinity };
    eachRow(text, rows, clock.read, (ms) => {
      if (prev != null) {
        if (ms < prev || (ms === prev && clock.read.sub < sub)) resets++;
        if (ms === prev && clock.read.sub === sub) repeated = true;
        if (ms - prev > 60000) breaks++;
        if (ms > prev && intervals.length < 4096) intervals.push(ms - prev);
      }
      if (ms % 1000 || clock.read.sub) whole = false;
      if (!day || ms < day.start || ms >= day.start + DAY) {
        const start = Math.floor(ms / DAY) * DAY;
        day = days.get(start);
        if (!day) {
          day = { start, rows: 0, hours: 0 };
          days.set(start, day);
        }
      }
      day.rows++;
      // One bit per logger hour, showing presence without imputing gaps.
      day.hours |= 1 << Math.floor((ms - day.start) / 3600000);
      block.min = Math.min(block.min, ms);
      block.max = Math.max(block.max, ms);
      prev = ms;
      sub = clock.read.sub;
      rows++;
    });
    blocks.push(block);
    first = Math.min(first, block.min);
    last = Math.max(last, block.max);
    pos += text.length;
    if (performance.now() - lastUpdate > 120) {
      self.postMessage({ type: "progress", bytes: pos, rows });
      lastUpdate = performance.now();
    }
  }
  if (resets && !intervals.length) throw Error("Clock moved backwards. Check the row order.");
  if (rows < 2 || last === first) throw Error("No usable time span found.");
  intervals.sort((a, b) => a - b);
  const step = repeated && whole ? 1000 : 1;
  const period = clock.synthetic ? 1000 / rate : intervals[Math.floor(intervals.length / 2)];
  const stop = last + (step === 1000 ? 1000 : Math.max(1, Math.min(1000, Math.round(period))));
  blocks.push({ pos: file.size, row: rows });
  recordings.set(key, { file, layout, rate, blocks });
  self.postMessage({ type: "ready", key, first, stop, last, step, rows, header, breaks, resets,
    days: Array.from(days.values()), synthetic: clock.synthetic, utc: clock.usesUTC() });
}

async function cut({ file, blocks, layout, rate }, start, end, id) {
  // Whole blocks can be included verbatim or skipped with no File reads.
  // After a clock reset, the partial blocks can occur anywhere in the file.
  // Never splice disjoint spans: row numbers would no longer be traceable.
  let left, right;
  const point = (pos, row) => ({ pos, row });
  const append = (from, until) => {
    if (right && right.row !== from.row)
      throw Error("Disjoint rows after a clock reset. Widen the dates or use the standard import.");
    left ??= from;
    right = until;
  };
  for (let i = 0; i < blocks.length - 1; i++) {
    const b = blocks[i], next = blocks[i + 1];
    if (b.min >= end || b.max < start) continue;
    if (b.min >= start && b.max < end) {
      append(point(b.pos, b.row), point(next.pos, next.row));
      continue;
    }
    const text = await blockAt(file, b.pos);
    if (latest !== id) return;
    let from;
    eachRow(text, b.row, clockReader(layout, rate).read, (ms, pos, row) => {
      if (ms >= start && ms < end) from ??= point(b.pos + pos, row);
      else if (from) {
        append(from, point(b.pos + pos, row));
        from = null;
      }
    });
    if (from) append(from, point(next.pos, next.row));
  }
  return left ? { left, right } : null;
}

let latest = 0;
self.onmessage = async ({ data }) => {
  try {
    if (data.type === "index") return await index(data);
    const { start, end, id } = data;
    latest = id;
    const cuts = [];
    for (const [key, recording] of recordings) {
      const span = await cut(recording, start, end, id);
      if (latest !== id) return;
      if (span) cuts.push({ key, ...span });
    }
    self.postMessage({ type: "range", id, cuts });
  } catch (err) {
    if (data.type === "index") self.postMessage({ type: "error", message: err.message });
    else if (data.id === latest) self.postMessage({ type: "range", id: data.id, message: err.message });
  }
};
