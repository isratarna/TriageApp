// Pure logic for the live page (no DOM, no network). Tested with: node --test tests/js

export const STATES = ["present", "absent", "not_discussed"];
const BN_DIGITS = "০১২৩৪৫৬৭৮৯";
const SPLIT = /[\s,.;:!?।|()[\]{}"'“”‘’\-–—/]+/u;

/** Normalized words: NFC, lower case, Bangla digits as ASCII, punctuation removed. */
export function words(text) {
  return String(text)
    .normalize("NFC")
    .toLowerCase()
    .replace(/[০-৯]/gu, (d) => String(BN_DIGITS.indexOf(d)))
    .split(SPLIT)
    .filter(Boolean);
}

/** Share of a script line's words that appear in what was heard (each word used once). */
export function coverage(expected, heard) {
  const want = words(expected);
  if (!want.length) return 1;
  const bag = new Map();
  for (const w of words(heard)) bag.set(w, (bag.get(w) || 0) + 1);
  let hit = 0;
  for (const w of want) {
    const n = bag.get(w) || 0;
    if (n) {
      hit += 1;
      bag.set(w, n - 1);
    }
  }
  return hit / want.length;
}

/**
 * Add a final speech segment. It joins the last turn if that turn is still open and has the
 * same speaker; otherwise every earlier turn is closed and a new turn starts. Immutable.
 */
export function addSegment(turns, speaker, text, t) {
  const clean = String(text).replace(/\s+/gu, " ").trim();
  if (!clean) return turns;
  const last = turns[turns.length - 1];
  if (last && !last.closed && last.speaker === speaker) {
    return [...turns.slice(0, -1), { ...last, text: `${last.text} ${clean}` }];
  }
  return [...turns.map((x) => (x.closed ? x : { ...x, closed: true })), { speaker, text: clean, t, closed: false }];
}

/** Correct one turn's text and speaker; the other turns are untouched. null when the text is empty. Immutable. */
export function editTurn(turns, i, { text, speaker }) {
  const clean = String(text).replace(/\s+/gu, " ").trim();
  return clean && turns[i] ? turns.map((x, j) => (j === i ? { ...x, text: clean, speaker } : x)) : null;
}

export function closeAll(turns) {
  return turns.map((x) => (x.closed ? x : { ...x, closed: true }));
}

/** The request body the server accepts (drops client-only fields). */
export function toRequestTurns(turns) {
  return turns.map((x) => ({ speaker: x.speaker, text: x.text, t: x.t ?? null }));
}

/** Expected readings after script line `upto` (inclusive): the latest statement wins. */
export function expectedAt(script, upto) {
  const out = {};
  for (const line of script.lines.slice(0, upto + 1)) Object.assign(out, line.expect || {});
  return out;
}

export function argmax(p) {
  return STATES.reduce((best, s) => (p[s] > p[best] ? s : best));
}

/**
 * Reader output against script expectations. Choice findings not stated so far are expected
 * "not_discussed"; quantities are compared only once the script has stated them, and only when the
 * reader answers numbers at all (no key = not read, which is not a wrong answer).
 */
export function compare(findings, readings, quantities, expected) {
  const rows = [];
  for (const f of findings) {
    const exp = expected[f.id];
    if (f.answer_type === "choice3") {
      const r = readings[f.id];
      if (!r) continue;
      const want = exp ?? "not_discussed";
      const got = argmax(r);
      rows.push({ id: f.id, expected: want, got, ok: got === want });
    } else if (exp !== undefined && f.id in quantities) {
      const got = quantities[f.id]?.value ?? null;
      rows.push({ id: f.id, expected: exp, got, ok: got !== null && Math.abs(got - exp) < 0.01 });
    }
  }
  return rows;
}

/**
 * Single-flight request scheduler. At most one request is in flight; requests made meanwhile
 * coalesce into one follow-up with the newest input. reset() makes any in-flight result stale,
 * and stale results are never delivered.
 */
export class Scheduler {
  constructor(run, onResult, onError) {
    this.run = run;
    this.onResult = onResult;
    this.onError = onError;
    this.pending = null;
    this.busy = false;
    this.generation = 0;
  }

  request(input) {
    this.pending = input;
    if (!this.busy) this.#next();
  }

  reset() {
    this.pending = null;
    this.generation += 1;
  }

  async #next() {
    if (this.pending === null) return;
    const input = this.pending;
    const generation = this.generation;
    this.pending = null;
    this.busy = true;
    try {
      const result = await this.run(input);
      if (generation === this.generation) this.onResult(result, input);
    } catch (err) {
      if (generation === this.generation) this.onError(err, input);
    } finally {
      this.busy = false;
      if (this.pending !== null) this.#next();
    }
  }
}

/** Web Speech API error codes (MDN SpeechRecognitionErrorEvent.error) -> handling. */
export const STT_ERRORS = {
  "not-allowed": { fatal: true, msg: "Microphone access was denied. Allow the microphone for this page in the browser's site settings, then try again." },
  "service-not-allowed": { fatal: true, msg: "The browser does not allow its speech recognition service here. Use Chrome or Edge on http://localhost." },
  "audio-capture": { fatal: true, msg: "No microphone could be opened. Check that one is connected and not used by another app." },
  "language-not-supported": { fatal: true, msg: "This browser's speech recognition does not support the selected language." },
  "phrases-not-supported": { fatal: true, msg: "This speech model does not support phrase hints." },
  "bad-grammar": { fatal: true, msg: "The speech service rejected the recognition settings." },
  network: { fatal: false, msg: "The speech service could not be reached. Retrying…" },
  "no-speech": { fatal: false, msg: "No speech heard. Still listening." },
  aborted: { fatal: false, msg: "Recognition was interrupted. Restarting…" },
};

export function sttError(code) {
  return STT_ERRORS[code] || { fatal: false, msg: `Speech recognition error: ${code}. Retrying…` };
}

/** Delay before restarting recognition after consecutive failures (ms, capped). */
export function restartDelay(failures) {
  return Math.min(8000, 250 * 2 ** Math.max(0, failures));
}

/** Split a script line into the pieces speech recognition might return as separate finals. */
export function simulatedSegments(text) {
  const parts = String(text).split(/(?<=[,।?!])\s+/u).filter(Boolean);
  return parts.length ? parts : [String(text)];
}

export function fmtMs(ms) {
  if (ms == null || Number.isNaN(ms)) return "–";
  return ms >= 1000 ? `${(ms / 1000).toFixed(1)} s` : `${Math.round(ms)} ms`;
}

export function fmtQuantity(q, unit) {
  if (!q || q.value == null) return "–";
  const v = Math.round(q.value * 10) / 10;
  if (unit === "months" && v >= 24) return `${v} months (${Math.round((v / 12) * 10) / 10} years)`;
  return `${v} ${unit.replaceAll("_", " ")}`;
}

// ------------------------------------------------------------------ transcripts and sessions

const SPEAKERS = new Map([
  ...["hw", "health worker", "doctor", "host", "স্বাস্থ্যকর্মী", "ডাক্তার"].map((x) => [x, "HW"]),
  ...["cg", "caregiver", "caller", "patient", "অভিভাবক", "রোগী"].map((x) => [x, "CG"]),
].map(([k, v]) => [k.normalize("NFC"), v]));
const speakerOf = (label) => SPEAKERS.get(String(label).normalize("NFC").trim().toLowerCase());
const other = (speaker) => (speaker === "HW" ? "CG" : "HW");

/** "Caregiver: text" -> ["CG", "text"]; no known label -> [null, text]. */
function unlabel(line) {
  const m = /^([^:：]{1,20})[:：]\s*(.*)$/su.exec(line.trim());
  const who = m && speakerOf(m[1]);
  return who ? [who, m[2]] : [null, line];
}

function turnsFromText(text, first) {
  if (text.includes(">>")) { // ">>" marks a change of speaker, as in captions
    let who = other(first);
    return text.split(/>>+/u).filter((x) => x.trim()).map((part) => {
      const [label, said] = unlabel(part);
      who = label ?? other(who);
      return { speaker: who, text: said, t: null };
    });
  }
  let who = "CG"; // unlabelled lines: the caregiver, as for recordings
  return text.split(/\r?\n/u).filter((x) => x.trim()).map((line) => {
    const [label, said] = unlabel(line);
    who = label ?? who;
    return { speaker: who, text: said, t: null };
  });
}

function turnsFromList(list) {
  return list.map((x, i) => {
    if (!x || typeof x.text !== "string") throw new Error(`Turn ${i + 1} has no text.`);
    const speaker = speakerOf(x.speaker);
    if (!speaker) throw new Error(`Turn ${i + 1}: unknown speaker "${x.speaker ?? ""}". Use HW (health worker) or CG (caregiver).`);
    return { speaker, text: x.text, t: Number.isFinite(x.t) && x.t >= 0 ? x.t : null };
  });
}

/**
 * A pasted or loaded transcript -> closed turns. Text: "HW: ..." / "CG: ..." lines, ">>" at each change of
 * speaker (`first` speaks first), or plain lines (caregiver). JSON: a list of {speaker, text, t}, or an
 * object with that list, or such text, under "turns", "transcript" or "text".
 */
export function parseTranscript(input, first = "HW", { maxTurns = 200, maxText = 2000 } = {}) {
  const raw = String(input).replace(/^\uFEFF/u, "").trim();
  let data = null;
  if (/^[[{]/u.test(raw)) {
    try {
      data = JSON.parse(raw);
    } catch {
      if (raw.startsWith("{")) throw new Error("This JSON file is damaged and cannot be read.");
    }
  }
  const body = data === null ? raw : Array.isArray(data) ? data : data.turns ?? data.transcript ?? data.text;
  if (typeof body !== "string" && !Array.isArray(body)) throw new Error('No transcript found: the JSON needs a "turns" list of {speaker, text}.');
  const turns = (typeof body === "string" ? turnsFromText(body, first) : turnsFromList(body))
    .map((x) => ({ ...x, text: x.text.replace(/\s+/gu, " ").trim(), closed: true }))
    .filter((x) => x.text);
  if (!turns.length) throw new Error("The transcript is empty.");
  if (turns.length > maxTurns) throw new Error(`The transcript has ${turns.length} turns; a reader accepts ${maxTurns}. Split it.`);
  const long = turns.findIndex((x) => x.text.length > maxText);
  if (long >= 0) throw new Error(`Turn ${long + 1} is longer than ${maxText} characters. Put each speaker's turn on its own line.`);
  return turns;
}

export const SESSION_TOOL = "triage live test";

/**
 * An exported session -> {turns, result, events, recording}, or null when the text is not one.
 * The file is untrusted: readings must be probabilities, and a decision with missing parts is dropped.
 */
export function parseSession(input, limits) {
  let data;
  try {
    data = JSON.parse(String(input).replace(/^\uFEFF/u, ""));
  } catch {
    return null;
  }
  if (data?.tool !== SESSION_TOOL) return null;
  const turns = parseTranscript(JSON.stringify(data.turns ?? []), "HW", limits);
  const isObject = (x) => x !== null && typeof x === "object" && !Array.isArray(x);
  let result = null;
  if (isObject(data.last_result)) {
    const r = data.last_result;
    const probabilities = (p) => isObject(p) && STATES.every((s) => typeof p[s] === "number" && p[s] >= 0 && p[s] <= 1);
    if (!isObject(r.readings) || !Object.values(r.readings).every(probabilities)) throw new Error("The readings in this session file are damaged.");
    const d = r.decision;
    const complete = isObject(d) && d.available === true && isObject(d.p_urgency) && Object.values(d.p_urgency).every(Number.isFinite)
      && Number.isFinite(d.p_isolate) && Array.isArray(d.escalate) && Array.isArray(d.timeline);
    result = { ...r, reader: String(r.reader ?? "unknown"), calls: Array.isArray(r.calls) ? r.calls.filter(isObject) : [],
      quantities: isObject(r.quantities) ? r.quantities : {}, evidence: isObject(r.evidence) ? r.evidence : {},
      asr_repairs: Array.isArray(r.asr_repairs) ? r.asr_repairs.filter(isObject) : [],
      decision: complete ? d : { available: false, reason: "no complete decision in the session file" } };
  }
  const rec = data.recording;
  return { turns, result, events: Array.isArray(data.events) ? data.events.filter(isObject) : [],
    exportedAt: String(data.exported_at ?? ""),
    recording: isObject(rec) && /^[0-9a-f]{32}$/u.test(rec.id) ? { ...rec, name: String(rec.name ?? "") } : null };
}

/** Findings two readings of the same call disagree on: [{id, from, to}]. */
export function diffReadings(a, b) {
  return Object.keys(b).filter((id) => a[id] && argmax(a[id]) !== argmax(b[id]))
    .map((id) => ({ id, from: argmax(a[id]), to: argmax(b[id]) }));
}

/** A technical message -> what went wrong and how to fix it. Messages that already say so pass through. */
export function friendlyError(message) {
  const m = String(message);
  const key = /\b[A-Z]+_API_KEY\b/u.exec(m)?.[0];
  if (/rejected|HTTP 40[13]/u.test(m)) return `The service refused the API key. Put a valid ${key || "key"} in the .env file and restart the server.`;
  if (key) return `This needs an API key that is not set. Add ${key}=... to the .env file in the project folder and restart the server, or choose an offline option.`;
  if (/quota/iu.test(m)) return "The free daily quota of this service is used up. Choose the offline engine, or try again tomorrow.";
  if (/rate limit/iu.test(m)) return "Too many requests in one minute. Wait a moment, then try again.";
  if (/is loading/u.test(m)) return "The model is still loading. Wait until its card says ready, or choose another reader.";
  if (/laya is not installed/u.test(m)) return 'The Laya model is not installed. Run pip install -e ".[laya]" and restart, or choose another reader.';
  if (/Failed to fetch|NetworkError|Lost connection|Cannot reach the local server/iu.test(m)) {
    return 'The page lost its local server. Check the window running "python -m triage live" and start it again if it stopped.';
  }
  if (/cannot reach|timed out/iu.test(m)) return "The service could not be reached. Check the internet connection, or choose an offline option.";
  return m;
}

/** Index of the turn being spoken at `time` seconds (the last one that has started), or -1. */
export function turnAt(turns, time) {
  let at = -1;
  turns.forEach((x, i) => {
    if (typeof x.t === "number" && x.t <= time) at = i;
  });
  return at;
}

// ------------------------------------------------------------------ speech helpers

const BN_SCRIPT = /[ঀ-৿]/u;
const END_PUNCT = /[।.!?,;:]$/u;

/**
 * End a recognized segment with a sentence mark: browsers rarely punctuate Bangla, and every
 * pause is a clause boundary the server's Bangla layer uses (negation scope stays in its clause).
 */
export function punctuate(text) {
  const t = String(text).replace(/\s+/gu, " ").trim();
  if (!t || END_PUNCT.test(t)) return t;
  return `${t}${BN_SCRIPT.test(t) ? "।" : "."}`;
}

/** Levenshtein distance between two sequences (arrays or strings). */
export function editDistance(a, b) {
  const m = a.length;
  const n = b.length;
  if (!m) return n;
  if (!n) return m;
  let prev = Array.from({ length: n + 1 }, (_, j) => j);
  for (let i = 1; i <= m; i += 1) {
    const cur = [i];
    for (let j = 1; j <= n; j += 1) {
      cur[j] = Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
    }
    prev = cur;
  }
  return prev[n];
}

/** Word error rate of `hyp` against `ref` (normalized words; 0 = perfect). */
export function wer(ref, hyp) {
  const r = words(ref);
  return r.length ? editDistance(r, words(hyp)) / r.length : 0;
}

/** Character error rate on normalized text without spaces (robust to Bangla word splits). */
export function cer(ref, hyp) {
  const r = [...words(ref).join("")];
  return r.length ? editDistance(r, [...words(hyp).join("")]) / r.length : 0;
}

/**
 * Pick among recognition alternatives [{transcript, confidence}]: with an expected script line,
 * the one covering most of the line's words (ties: higher confidence); else the first (the
 * recognizer's best). Returns {transcript, confidence, index}.
 */
export function bestAlternative(alts, expected) {
  if (!alts.length) return { transcript: "", confidence: null, index: -1 };
  let best = 0;
  if (expected) {
    const score = (a) => coverage(expected, a.transcript) - 0.15 * (words(a.transcript).length > words(expected).length * 1.5);
    for (let i = 1; i < alts.length; i += 1) {
      const d = score(alts[i]) - score(alts[best]);
      if (d > 1e-9 || (Math.abs(d) <= 1e-9 && (alts[i].confidence || 0) > (alts[best].confidence || 0))) best = i;
    }
  }
  return { transcript: alts[best].transcript, confidence: alts[best].confidence ?? null, index: best };
}

/** The best installed voice for a language tag: exact match, then same language, else null. */
export function pickVoice(voices, lang, preferredName) {
  if (preferredName) {
    const named = voices.find((v) => v.name === preferredName);
    if (named) return named;
  }
  const base = lang.split("-")[0].toLowerCase();
  const norm = (v) => String(v.lang || "").replace("_", "-").toLowerCase();
  return voices.find((v) => norm(v) === lang.toLowerCase())
    || voices.find((v) => norm(v).split("-")[0] === base)
    || null;
}

/** Split text into sentence-sized chunks for speech synthesis (long utterances get cut off). */
export function ttsChunks(text, max = 180) {
  const parts = String(text).split(/(?<=[।.!?])\s+/u).filter(Boolean);
  const out = [];
  for (const p of parts) {
    if (p.length <= max) out.push(p);
    else for (let i = 0; i < p.length; i += max) out.push(p.slice(i, i + max));
  }
  return out;
}

/** A spoken question for a finding, from its Bangla label (engineer draft wording). */
export function questionFor(finding) {
  if (!finding) return "";
  if (finding.question_bn) return finding.question_bn;
  if (finding.label_bn) return `বাচ্চার কি ${finding.label_bn} আছে?`;
  return `Does the child have: ${finding.en}?`;
}

/** 16-bit mono PCM WAV from Float32 sample blocks (server speech-to-text uploads). */
export function encodeWav(blocks, rate) {
  const n = blocks.reduce((k, b) => k + b.length, 0);
  const buf = new ArrayBuffer(44 + n * 2);
  const v = new DataView(buf);
  const str = (o, s) => [...s].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  str(0, "RIFF"); v.setUint32(4, 36 + n * 2, true); str(8, "WAVE");
  str(12, "fmt "); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, rate, true); v.setUint32(28, rate * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  str(36, "data"); v.setUint32(40, n * 2, true);
  let o = 44;
  for (const b of blocks) for (const x of b) { v.setInt16(o, Math.max(-1, Math.min(1, x)) * 0x7fff, true); o += 2; }
  return new Uint8Array(buf);
}

/**
 * Energy voice-activity detector: feed RMS per block, get "start" / "end" events.
 * Threshold = max(noise floor x ratio, minLevel); the floor follows quiet blocks only.
 * # ponytail: energy VAD, not a neural one; it mis-cuts in loud rooms. Swap in Silero VAD if recordings need it.
 */
export class Vad {
  constructor({ blockMs, startMs = 80, silenceMs = 700, maxMs = 25000, ratio = 3, minLevel = 0.008 }) {
    Object.assign(this, { blockMs, startMs, silenceMs, maxMs, ratio, minLevel });
    this.floor = null; this.active = false; this.loud = 0; this.quiet = 0; this.length = 0;
  }

  get threshold() {
    return Math.max((this.floor ?? this.minLevel) * this.ratio, this.minLevel);
  }

  push(rms) {
    const ms = this.blockMs;
    if (!this.active) {
      this.floor = this.floor === null ? rms : rms < this.floor ? rms : this.floor + (rms - this.floor) * 0.002;
      this.loud = rms > this.threshold ? this.loud + ms : 0;
      if (this.loud >= this.startMs) { this.active = true; this.quiet = 0; this.length = this.loud; return "start"; }
      return null;
    }
    this.length += ms;
    this.quiet = rms > this.threshold ? 0 : this.quiet + ms;
    if (this.quiet >= this.silenceMs || this.length >= this.maxMs) { this.active = false; this.loud = 0; return "end"; }
    return null;
  }
}
