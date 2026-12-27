// Live test page. Speech -> turns -> POST /api/score -> render. Pure logic lives in core.js,
// interface text in i18n.js.
import {
  SESSION_TOOL, STATES, Scheduler, Vad, addSegment, argmax, bestAlternative, cer, closeAll, compare, coverage, diffReadings, editTurn,
  encodeWav, expectedAt, fmtMs, friendlyError, parseSession, parseTranscript,
  fmtQuantity, pickVoice, punctuate, questionFor, restartDelay, simulatedSegments, sttError, toRequestTurns, ttsChunks,
  turnAt, wer,
} from "./core.js";
import { levelOf } from "./hw-core.js";
import { TIPS, makeT } from "./i18n.js";

const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
const SYNTH = window.speechSynthesis || null;
const $ = (id) => document.getElementById(id);
const URGENCY_LABEL = { GO_NOW: "Go now", FACILITY_24H: "Facility within 24 h", HOME_CARE_CALLBACK: "Home care + callback" };
const URGENCY_ORDER = Object.keys(URGENCY_LABEL);
const MAX_NETWORK_RETRIES = 6;
const LOW_CONFIDENCE = 0.55;
const READERS = [
  { id: "bert", name: "mmBERT-small", desc: "The project's own fine-tuned model on the whole call, on this computer." },
  { id: "laya-smart", name: "Laya + Bangla layer", desc: "Local model on focused, debiased questions, fused with Bangla negation and cue rules." },
  { id: "laya-smart-fast", name: "Laya + Bangla layer (fast)", desc: "As above with one option order instead of three: about 2.5x faster, same accuracy on probe v2 (n = 45 stated findings)." },
  { id: "jev-smart", name: "Jev + Bangla layer", desc: "Hosted Jev on the focused text, fused with the Bangla layer. Fewer tokens than plain Jev." },
  { id: "lexical", name: "Bangla layer only", desc: "No model: cue words, negation, hedges and yes/no answers in code. Instant, offline." },
  { id: "laya", name: "Laya (plain)", desc: "Local Laya on the whole call. Baseline for comparison; weak zero-shot." },
  { id: "jev", name: "Jev (plain)", desc: "Hosted Jev on the whole call. Baseline for comparison." },
];
/** Name and description of a reader; a fine-tuned checkpoint is called by its own name. */
function readerInfo(id) {
  const r = READERS.find((x) => x.id === id) || { id, name: id, desc: "" };
  const ft = S.status?.readers[id]?.fine_tuned;
  if (ft && id === "bert") return { ...r, name: `${ft} (fine-tuned)`, desc: t("bert_desc") };
  return ft ? { ...r, name: r.name.replace("Laya", ft).replace("(plain)", "(fine-tuned)"), desc: id === "laya" ? t("fine_tuned_desc") : r.desc } : r;
}

/** Element builder: text only via textContent, never innerHTML (speech and model output are untrusted). */
function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "text") el.textContent = v;
    else if (k === "style") Object.assign(el.style, v);
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? "" : String(v));
  }
  for (const c of children.flat()) if (c !== null && c !== undefined && c !== false) el.append(c instanceof Node ? c : String(c));
  return el;
}

const store = {
  get(key, fallback) {
    try {
      const v = localStorage.getItem(`triage-live:${key}`);
      return v === null ? fallback : JSON.parse(v);
    } catch {
      return fallback;
    }
  },
  set(key, value) {
    try {
      localStorage.setItem(`triage-live:${key}`, JSON.stringify(value));
    } catch {
      /* storage unavailable (private mode): settings just won't persist */
    }
  },
};

// ------------------------------------------------------------------ state

const S = {
  status: null, findings: [], scripts: [],
  turns: [], interim: "", speaker: "CG", turnAlts: {}, lowConf: new Set(),
  attested: false, listening: false, starting: false, speaking: false,
  script: null, line: -1, lineStartTurn: 0, coverage: 0, simulating: false, voiceSim: false, lineFromMic: false,
  result: null, prev: null, error: null, scoring: false, asr: [],
  t0: null, lastFinalAt: null, events: [], dirtySinceExport: false, costTotal: 0, calls: 0,
  reader: store.get("reader", "laya-smart"), lang: store.get("lang", "bn-BD"), ui: store.get("ui", "bn"),
  window: store.get("window", ""), readHw: store.get("readHw", false), onDevice: store.get("onDevice", false),
  autoPunct: store.get("autoPunct", true), ttsHw: store.get("ttsHw", false), ttsPause: store.get("ttsPause", true),
  ttsVoice: store.get("ttsVoice", ""), ttsRate: store.get("ttsRate", 1), startOpen: true,
  sttEngine: store.get("sttEngine", "browser"), sttCompare: store.get("sttCompare", ""), sttBias: store.get("sttBias", true),
  sttPause: store.get("sttPause", 700), autoSend: store.get("autoSend", true), pendingStt: 0, req: null,
  audio: null, audioToken: 0, playing: -1, uploadEngine: store.get("uploadEngine", "local-conformer"),
  imported: null, guideOpen: store.get("guideOpen", true), guideDone: store.get("guideDone", []),
};
const t = makeT(() => S.ui);

function callTime() {
  if (S.t0 === null) S.t0 = performance.now();
  return Math.round((performance.now() - S.t0) / 100) / 10;
}

function logEvent(type, data) {
  S.events.push({ type, at: new Date().toISOString(), ...data });
  S.dirtySinceExport = true;
}

let toastTimer;
function toast(msg, kind = "info") {
  const el = $("toast");
  el.textContent = kind === "error" ? friendlyError(msg) : msg;
  el.className = `toast show ${kind}`;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (el.className = "toast"), kind === "error" ? 8000 : 4000);
}

function needAttest() {
  if (S.attested) return false;
  toast(t("attest_first"), "error");
  $("attest").focus();
  showStart(true);
  return true;
}

// ------------------------------------------------------------------ microphone level meter

class Level {
  constructor() {
    this.stream = null;
    this.ctx = null;
    this.raf = 0;
  }

  async start() {
    if (this.stream || !navigator.mediaDevices?.getUserMedia) return;
    try {
      this.stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      this.ctx = new AudioContext();
      const an = this.ctx.createAnalyser();
      an.fftSize = 512;
      this.ctx.createMediaStreamSource(this.stream).connect(an);
      const buf = new Float32Array(an.fftSize);
      const tick = () => {
        an.getFloatTimeDomainData(buf);
        let sum = 0;
        for (const x of buf) sum += x * x;
        const rms = Math.sqrt(sum / buf.length);
        $("level-bar").style.width = `${Math.min(100, Math.round(rms * 400))}%`;
        this.raf = requestAnimationFrame(tick);
      };
      tick();
    } catch {
      this.stop(); // the meter is a nicety: recognition works without it
    }
  }

  stop() {
    cancelAnimationFrame(this.raf);
    this.stream?.getTracks().forEach((tr) => tr.stop());
    this.ctx?.close().catch(() => {});
    this.stream = null;
    this.ctx = null;
    const bar = $("level-bar");
    if (bar) bar.style.width = "0";
  }
}
const level = new Level();

// ------------------------------------------------------------------ speech recognition

class Speech {
  constructor() {
    this.rec = null;
    this.wanted = false;
    this.paused = false;
    this.failures = 0;
    this.timer = null;
    this.segmentStart = null;
  }

  start() {
    if (!SR) {
      toast(t("mic_unsupported"), "error");
      return;
    }
    this.wanted = true;
    this.paused = false;
    this.failures = 0;
    S.starting = true;
    renderMic();
    this.#open();
    level.start();
  }

  stop() {
    this.wanted = false;
    this.paused = false;
    clearTimeout(this.timer);
    level.stop();
    if (this.rec) {
      try {
        this.rec.stop(); // returns any pending final result, then fires "end"
      } catch {
        this.#ended();
      }
    } else {
      this.#ended();
    }
  }

  /** Stop listening while the computer speaks, without forgetting that listening is wanted. */
  pause() {
    if (!this.wanted || this.paused) return;
    this.paused = true;
    clearTimeout(this.timer);
    try {
      this.rec?.abort();
    } catch {
      /* already closed */
    }
  }

  resume() {
    if (!this.wanted || !this.paused) return;
    this.paused = false;
    clearTimeout(this.timer);
    this.timer = setTimeout(() => this.wanted && !this.paused && !this.rec && this.#open(), 150);
  }

  #open() {
    const rec = new SR();
    rec.lang = S.lang;
    rec.continuous = true;
    rec.interimResults = true;
    rec.maxAlternatives = 3; // the script line, when there is one, picks among them
    if (S.onDevice && "processLocally" in rec) rec.processLocally = true;
    rec.onstart = () => {
      S.listening = true;
      S.starting = false;
      renderMic();
    };
    rec.onresult = (e) => {
      this.failures = 0;
      let interim = "";
      for (let i = e.resultIndex; i < e.results.length; i += 1) {
        const r = e.results[i];
        if (r.isFinal) {
          const alts = Array.from(r, (a) => ({ transcript: a.transcript, confidence: a.confidence }));
          onFinalSegment(alts, this.segmentStart ?? callTime(), "mic");
          this.segmentStart = null;
        } else {
          if (this.segmentStart === null) this.segmentStart = callTime();
          interim += r[0].transcript;
        }
      }
      setInterim(interim);
    };
    rec.onerror = (e) => {
      if (e.error === "aborted" && this.paused) return; // our own pause
      const info = sttError(e.error);
      if (info.fatal) this.wanted = false;
      else if (e.error === "network") this.failures += 1;
      if (e.error === "network" && this.failures > MAX_NETWORK_RETRIES) {
        this.wanted = false;
        toast("Speech service unreachable after several retries. Check the connection and start again.", "error");
      } else if (e.error !== "no-speech" && e.error !== "aborted") {
        toast(info.msg, info.fatal ? "error" : "info");
      }
      logEvent("stt_error", { code: e.error });
    };
    rec.onend = () => {
      this.rec = null;
      setInterim("");
      if (this.wanted && !this.paused) {
        clearTimeout(this.timer); // Chrome ends sessions after silence or ~1 min: reopen
        this.timer = setTimeout(() => this.wanted && !this.paused && this.#open(), restartDelay(this.failures));
      } else if (!this.wanted) {
        this.#ended();
      } else {
        renderMic();
      }
    };
    this.rec = rec;
    try {
      rec.start();
    } catch (err) {
      this.rec = null;
      this.wanted = false;
      toast(`Could not start speech recognition: ${err.message}`, "error");
      this.#ended();
    }
  }

  #ended() {
    S.listening = false;
    S.starting = false;
    this.segmentStart = null;
    level.stop();
    renderMic();
  }
}

// ------------------------------------------------------------------ server speech to text (Groq / Gemini)

const STT_RATE = 16000;
const BLOCK_MS = (128 / STT_RATE) * 1000; // one AudioWorklet render quantum

/**
 * Captures the microphone at 16 kHz, cuts utterances at pauses (energy VAD, core.js) and sends each
 * one as WAV to /api/stt. The browser's own recognizer is off in this mode, so audio goes only to
 * the engine chosen in Settings. Transcripts are added in the order the utterances were spoken.
 */
class ServerSpeech {
  constructor() {
    this.wanted = false;
    this.paused = false;
    this.ctx = null;
    this.stream = null;
    this.vad = null;
    this.pre = [];
    this.blocks = [];
    this.segStart = null;
    this.chain = Promise.resolve();
  }

  async start() {
    if (!navigator.mediaDevices?.getUserMedia || !window.AudioWorkletNode) {
      toast("This browser cannot capture audio for server speech recognition.", "error");
      return;
    }
    this.wanted = true;
    this.paused = false;
    S.starting = true;
    renderMic();
    try {
      // Raw audio (no echo cancellation or noise suppression): the engines hear what the microphone
      // heard, and the voice round-trip (speakers -> microphone) is not cancelled out.
      this.stream = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: true },
      });
      this.ctx = new AudioContext({ sampleRate: STT_RATE });
      await this.ctx.audioWorklet.addModule("/static/capture-worklet.js");
      const node = new AudioWorkletNode(this.ctx, "capture");
      node.port.onmessage = (e) => this.#block(e.data);
      this.ctx.createMediaStreamSource(this.stream).connect(node);
      this.#resetVad();
      if (this.wanted) S.listening = true;
      else this.#close(); // stopped while the microphone was opening
    } catch (err) {
      toast(`Could not open the microphone: ${err.message}`, "error");
      this.wanted = false;
      this.#close();
    }
    S.starting = false;
    renderMic();
  }

  stop() {
    this.wanted = false;
    if (this.vad?.active) this.#cut();
    this.#close();
    S.listening = false;
    S.starting = false;
    setInterim("");
    renderMic();
  }

  /** The computer is about to speak: send what was said so far, then ignore the speakers. */
  pause() {
    if (!this.wanted || this.paused) return;
    if (this.vad?.active) this.#cut();
    this.paused = true;
    renderMic();
  }

  resume() {
    if (!this.wanted || !this.paused) return;
    this.paused = false;
    this.#resetVad();
    renderMic();
  }

  #resetVad() {
    this.vad = new Vad({ blockMs: BLOCK_MS, silenceMs: Number(S.sttPause) || 700 });
    this.pre = [];
    this.blocks = [];
  }

  #close() {
    this.stream?.getTracks().forEach((tr) => tr.stop());
    this.ctx?.close().catch(() => {});
    this.stream = null;
    this.ctx = null;
    $("level-bar").style.width = "0";
  }

  #block(x) {
    if (this.paused || !this.wanted || !this.vad) return;
    let sum = 0;
    for (const v of x) sum += v * v;
    const rms = Math.sqrt(sum / x.length);
    $("level-bar").style.width = `${Math.min(100, Math.round(rms * 400))}%`;
    const event = this.vad.push(rms);
    if (!this.vad.active && event !== "end") {
      this.pre.push(x); // pre-roll: the first syllable starts before the level crosses the threshold
      if (this.pre.length * BLOCK_MS > 400) this.pre.shift();
      return;
    }
    if (event === "start") {
      this.blocks = this.pre;
      this.pre = [];
      this.segStart = Math.max(0, callTime() - (this.blocks.length * BLOCK_MS) / 1000);
    }
    this.blocks.push(x);
    if (event === "end") this.#cut();
    else if (this.blocks.length % 25 === 0) setInterim(`● ${t("recording")} ${((this.blocks.length * BLOCK_MS) / 1000).toFixed(1)} s`);
  }

  #cut() {
    const blocks = this.blocks;
    const start = this.segStart ?? callTime();
    this.blocks = [];
    this.pre = [];
    if (this.vad) {
      this.vad.active = false;
      this.vad.loud = 0;
    }
    setInterim("");
    if (blocks.length * BLOCK_MS < 300) return; // a click or a breath, not an utterance
    const speaker = currentSpeaker();
    const job = postStt(encodeWav(blocks, STT_RATE)); // sent now; added to the call in spoken order
    S.pendingStt += 1;
    renderTranscript();
    this.chain = this.chain.then(async () => {
      try {
        addServerTranscript(await job, start, speaker);
      } catch (err) {
        toast(`Speech engine failed: ${err.message}`, "error");
        logEvent("stt_error", { engine: S.sttEngine, message: err.message });
      } finally {
        S.pendingStt -= 1;
        renderTranscript();
      }
    });
  }
}

async function postStt(wav) {
  const q = new URLSearchParams({ engine: S.sttEngine, bias: String(S.sttBias) });
  if (S.sttCompare && S.sttCompare !== S.sttEngine) q.set("compare", S.sttCompare);
  const res = await fetch(`/api/stt?${q}`, {
    method: "POST", headers: { "Content-Type": "audio/wav", "X-No-Patient-Data": "true" }, body: wav,
  });
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body.error || res.statusText);
  return body;
}

/** The chosen engine's text becomes the turn; a comparison engine's text is only an alternative (✎),
 *  never picked against the script line, so the per-line WER stays honest. */
function addServerTranscript(res, time, speaker) {
  const [main, ...others] = res.results;
  logEvent("stt", { server_ms: res.server_ms, results: res.results.map(({ engine, text, model, latency_ms, cache_hit, quality, error }) => ({ engine, text, model, latency_ms, cache_hit, quality, error })) });
  if (main.error) throw new Error(`${main.engine}: ${main.error}`);
  if (!main.text) return; // silence or noise
  onFinalSegment([{ transcript: main.text, confidence: null }], time, `stt:${main.engine}`, speaker);
  const ti = S.turns.length - 1;
  const alts = others.filter((o) => o.text && o.text !== main.text).map((o) => o.text);
  if (alts.length) S.turnAlts[ti] = [...new Set([...(S.turnAlts[ti] || []), main.text, ...alts])];
  const q = main.quality || {};
  if (q.no_speech_prob > 0.6 || q.avg_logprob < -1) S.lowConf.add(ti); // Whisper's own doubt (Groq verbose_json)
  renderTranscript();
}

const recognizers = { browser: new Speech(), server: new ServerSpeech() };
/** The active recognizer: the browser's own, or audio capture for a server engine (Settings). */
const speech = new Proxy({}, {
  get(_, key) {
    const r = S.sttEngine === "browser" ? recognizers.browser : recognizers.server;
    const v = r[key];
    return typeof v === "function" ? v.bind(r) : v;
  },
});

function toggleMic() {
  if (S.listening || S.starting || speech.wanted) {
    speech.stop();
    return;
  }
  if (needAttest()) return;
  if (S.simulating) stopSimulation();
  speech.start();
}

function setInterim(text) {
  S.interim = text.trim();
  renderTranscript();
}

// ------------------------------------------------------------------ text to speech

class Voice {
  constructor() {
    this.voices = [];
    this.token = 0;
    if (SYNTH) {
      const load = () => {
        this.voices = SYNTH.getVoices();
        renderVoices(this);
      };
      load();
      SYNTH.addEventListener?.("voiceschanged", load);
    }
  }

  get voice() {
    return pickVoice(this.voices, S.lang, S.ttsVoice) || null;
  }

  /** Speak text; resolves when done or cancelled. `keepMic` leaves recognition running. */
  async say(text, { keepMic = false } = {}) {
    if (!SYNTH || !text) return;
    if (!this.voice && !S.voiceSim) toast(t("no_voice"), "error"); // the round-trip has its own warning
    const token = ++this.token;
    SYNTH.cancel();
    const pauseMic = S.ttsPause && !keepMic;
    if (pauseMic) speech.pause();
    S.speaking = true;
    renderMic();
    try {
      for (const chunk of ttsChunks(text)) {
        if (token !== this.token) break;
        await new Promise((resolve) => {
          const u = new SpeechSynthesisUtterance(chunk);
          const v = this.voice;
          if (v) u.voice = v;
          u.lang = v?.lang || S.lang;
          u.rate = Number(S.ttsRate) || 1;
          u.onend = resolve;
          u.onerror = resolve;
          SYNTH.speak(u);
        });
      }
    } finally {
      if (token === this.token) {
        S.speaking = false;
        if (pauseMic) speech.resume();
        renderMic();
      }
    }
  }

  cancel() {
    this.token += 1;
    SYNTH?.cancel();
    if (S.speaking) {
      S.speaking = false;
      speech.resume();
      renderMic();
    }
  }
}
const voice = new Voice();

// ------------------------------------------------------------------ turns and script

function currentSpeaker() {
  const line = S.script?.lines[S.line];
  return line ? line.speaker : S.speaker;
}

/** A final recognition result (alternatives), a simulated segment or a typed utterance. */
function onFinalSegment(alts, time, source, speaker = currentSpeaker()) {
  const line = S.script?.lines[S.line];
  const pick = bestAlternative(alts, line && line.speaker === speaker ? line.text : null);
  const text = S.autoPunct ? punctuate(pick.transcript) : pick.transcript.trim();
  const before = S.turns;
  S.turns = addSegment(S.turns, speaker, text, time);
  if (S.turns === before) return;
  const ti = S.turns.length - 1;
  if (alts.length > 1) S.turnAlts[ti] = [...(S.turnAlts[ti] || []), ...alts.map((a) => a.transcript.trim())];
  if (pick.confidence !== null && pick.confidence > 0 && pick.confidence < LOW_CONFIDENCE) S.lowConf.add(ti);
  if (source === "mic") S.lineFromMic = true;
  S.lastFinalAt = performance.now();
  logEvent("segment", { speaker, text, t: time, source, confidence: pick.confidence, chosen: pick.index,
    alternatives: alts.length > 1 ? alts : undefined });
  if (speaker === "CG" && S.autoSend) requestScore();
  if (S.script) scriptProgress();
  renderAll();
}

function addTyped(text) {
  if (needAttest()) return;
  S.turns = closeAll(S.turns);
  const lineBefore = S.line;
  onFinalSegment([{ transcript: text, confidence: null }], callTime(), "typed");
  S.turns = closeAll(S.turns);
  if (S.script && S.line === lineBefore) nextLine(); // a typed turn is a whole utterance: move on once
}

let advanceTimer;
function heardForLine() {
  const line = S.script?.lines[S.line];
  if (!line) return "";
  return S.turns.slice(S.lineStartTurn).filter((x) => x.speaker === line.speaker).map((x) => x.text).join(" ");
}

function scriptProgress() {
  const line = S.script.lines[S.line];
  if (!line) return;
  S.coverage = coverage(line.text, heardForLine());
  clearTimeout(advanceTimer);
  if (S.coverage >= 0.85) nextLine();
  else if (S.coverage >= 0.5) advanceTimer = setTimeout(nextLine, 1500); // wait for the rest of the line
}

let lineToken = 0;
async function enterLine(i) {
  clearTimeout(advanceTimer);
  const token = ++lineToken;
  S.turns = closeAll(S.turns);
  const lines = S.script.lines;
  while (i < lines.length && lines[i].speaker === "HW" && !S.readHw) {
    S.turns = closeAll(addSegment(S.turns, "HW", lines[i].text, callTime()));
    logEvent("inserted_hw_line", { line: i });
    S.line = i;
    renderAll();
    if (S.ttsHw && !S.simulating) await voice.say(lines[i].text);
    if (token !== lineToken || !S.script) return;
    i += 1;
  }
  S.line = i;
  S.lineStartTurn = S.turns.length;
  S.coverage = 0;
  S.lineFromMic = false;
  if (i < lines.length) S.speaker = lines[i].speaker;
  else {
    toast(S.asr.length ? `Script finished. Speech recognition CER ${(meanCer() * 100).toFixed(1)}%. Export to keep it.`
      : "Script finished. Export the session or start another.", "info");
  }
  renderAll();
}

function meanCer() {
  return S.asr.length ? S.asr.reduce((a, x) => a + x.cer, 0) / S.asr.length : null;
}

function nextLine() {
  if (!S.script || S.line >= S.script.lines.length) return;
  const line = S.script.lines[S.line];
  const heard = heardForLine();
  if (S.lineFromMic && heard) { // speech recognition accuracy against the line actually read
    const rec = { line: S.line, speaker: line.speaker, ref: line.text, hyp: heard, wer: wer(line.text, heard),
      cer: cer(line.text, heard), voice_sim: S.voiceSim };
    S.asr.push(rec);
    logEvent("asr_line", rec);
  }
  logEvent("line_done", { line: S.line, coverage: S.coverage });
  enterLine(S.line + 1);
}

/** The script lines already (at least partly) spoken: the expectation to compare against. */
function spokenUpto() {
  if (!S.script) return -1;
  const started = S.turns.length > S.lineStartTurn;
  return started ? S.line : S.line - 1;
}

function startScript() {
  const script = S.scripts.find((s) => s.id === $("script-select").value);
  if (!script || needAttest()) return false;
  if (S.turns.length && !confirm("Start a new call with this script? The current call will be cleared (export it first if you need it).")) return false;
  resetCall();
  S.script = script;
  logEvent("script_start", { script: script.id });
  enterLine(0);
  showStart(false);
  return true;
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function simulate() {
  if (S.simulating) {
    stopSimulation();
    return;
  }
  if (needAttest()) return;
  if (!S.script || S.line >= S.script.lines.length) {
    if (!startScript()) return;
  }
  speech.stop();
  S.simulating = true;
  renderScript();
  logEvent("simulation_start", { script: S.script.id });
  while (S.simulating && S.script && S.line < S.script.lines.length) {
    const line = S.script.lines[S.line];
    for (const seg of simulatedSegments(line.text)) {
      if (!S.simulating) break;
      setInterim(seg);
      await sleep(450);
      if (!S.simulating) break;
      setInterim("");
      onFinalSegment([{ transcript: seg, confidence: null }], callTime(), "simulated");
    }
    await sleep(600);
    if (S.simulating && S.script && S.script.lines[S.line] === line) nextLine(); // line not auto-advanced
  }
  if (S.script && S.line >= S.script.lines.length) taskDone(1);
  stopSimulation();
}

/**
 * Voice round-trip: the computer speaks each caregiver line through the speakers and the
 * microphone recognizes it, so a whole speech -> text -> reading pass runs with no human.
 * Measures end-to-end speech recognition (CER per line) under real acoustics.
 */
async function voiceRoundTrip() {
  if (S.voiceSim) {
    stopSimulation();
    return;
  }
  if (needAttest()) return;
  if ((S.sttEngine === "browser" && !SR) || !SYNTH) {
    toast("Voice round-trip needs speech recognition and speech synthesis (Chrome or Edge).", "error");
    return;
  }
  if (!voice.voice) toast("No Bangla voice is installed; the default voice will read Bangla poorly.", "info");
  if (!S.script || S.line >= S.script.lines.length) {
    if (!startScript()) return;
  }
  S.voiceSim = true;
  S.simulating = true;
  renderScript();
  logEvent("voice_sim_start", { script: S.script.id, voice: voice.voice?.name || null });
  if (!speech.wanted) speech.start();
  await sleep(800);
  while (S.voiceSim && S.script && S.line < S.script.lines.length) {
    const line = S.script.lines[S.line];
    if (line.speaker === "CG" || S.readHw) {
      await voice.say(line.text, { keepMic: true });
      await sleep(1600); // let the recognizer deliver its final result
      for (let w = 0; S.pendingStt > 0 && w < 150; w += 1) await sleep(100); // server engines: wait for the text
      if (S.voiceSim && S.script && S.script.lines[S.line] === line) nextLine();
    } else {
      await sleep(200);
    }
  }
  stopSimulation();
  speech.stop();
}

function stopSimulation() {
  if (!S.simulating && !S.voiceSim) return;
  S.simulating = false;
  S.voiceSim = false;
  voice.cancel();
  setInterim("");
  logEvent("simulation_stop", {});
  renderScript();
}

function resetCall() {
  speech.stop();
  stopSimulation();
  voice.cancel();
  clearTimeout(advanceTimer);
  lineToken += 1;
  scheduler.reset();
  closeRecording();
  Object.assign(S, {
    turns: [], interim: "", script: null, line: -1, lineStartTurn: 0, coverage: 0, result: null, prev: null,
    error: null, t0: null, lastFinalAt: null, events: [], dirtySinceExport: false, costTotal: 0, calls: 0,
    turnAlts: {}, lowConf: new Set(), asr: [], lineFromMic: false, imported: null,
  });
  renderAll();
}

// ------------------------------------------------------------------ recordings

const AUDIO_GOES_TO = { groq: "Groq", gemini: "Google (Gemini API)" };
/** The company an engine sends audio to, or null when it runs on this computer. */
const audioGoesTo = (engine) => AUDIO_GOES_TO[engine.split("-")[0]] || null;

async function postJson(url, body) {
  const res = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const out = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(out.error || res.statusText);
  return out;
}

/** Stop the player and any transcription still running. The file stays until it is deleted. */
function closeRecording() {
  S.audio = null;
  S.audioToken += 1;
  S.playing = -1;
  const player = $("player");
  player.pause();
  player.removeAttribute("src");
  player.load(); // lets go of the file, which Windows needs before it can be deleted
  $("recording").hidden = true;
}

/** Clear the page for a call from a file or pasted text. False when the user keeps the current call. */
function clearForOpen() {
  if (S.turns.length && S.dirtySinceExport && !confirm("Open this call? The current call will be cleared (export it first if you need it).")) return false;
  resetCall();
  $("open-dialog").close();
  showStart(false);
  return true;
}

function openError(message) {
  $("open-error").hidden = !message;
  $("open-error").textContent = message ? friendlyError(message) : "";
}

async function openFile(file) {
  if (!file || needAttest()) return;
  openError("");
  if (/\.(txt|json)$/iu.test(file.name)) {
    openTranscript(await file.text(), file.name);
    return;
  }
  const st = S.status?.stt?.[S.uploadEngine];
  if (st !== "ready") openError(st || "Lost connection");
  else openRecording(file);
}

/** A transcript, or a session exported earlier (its readings are shown again without calling a reader). */
function openTranscript(text, source) {
  const lim = S.status?.limits;
  const limits = { maxTurns: lim?.max_turns, maxText: lim?.max_text };
  let session;
  let turns;
  try {
    session = parseSession(text, limits);
    turns = session ? session.turns : parseTranscript(text, $("open-first").value, limits);
  } catch (err) {
    openError(err.message);
    return;
  }
  if (!clearForOpen()) return;
  S.turns = turns;
  if (session) {
    S.events = session.events;
    S.result = session.result;
    S.imported = session.result && { reader: session.result.reader, version: session.result.calls?.[0]?.model_version, at: session.exportedAt };
    if (session.recording) showRecording(session.recording);
  }
  logEvent(session ? "session_import" : "transcript_open", { source, turns: turns.length });
  S.dirtySinceExport = !session;
  if (!session?.result && S.autoSend) requestScore();
  renderAll();
}

function showRecording(recording) {
  S.audio = recording;
  $("recording").hidden = false;
  $("recording-name").textContent = recording.name;
  $("player").src = `/api/uploads/${recording.id}/audio`;
}

/** Upload one recording, then transcribe it piece by piece; the reader runs once, on the whole call. */
async function openRecording(file) {
  if (!clearForOpen()) return;
  const token = S.audioToken;
  const engine = S.uploadEngine;
  const state = $("recording-state");
  $("recording").hidden = false;
  $("recording-name").textContent = file.name;
  state.textContent = t("converting");
  try {
    const res = await fetch("/api/upload", {
      method: "POST", headers: { "Content-Type": "application/octet-stream", "X-No-Patient-Data": "true" }, body: file,
    });
    const up = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(up.error || res.statusText);
    if (token !== S.audioToken) return;
    showRecording({ id: up.id, name: file.name, seconds: up.seconds, engine });
    logEvent("upload", { name: file.name, seconds: up.seconds, pieces: up.segments.length, engine });
    const limit = S.status?.limits.max_turns ?? 200;
    const pieces = up.segments.slice(0, limit);
    let failed = 0;
    for (const [i, [start, end]] of pieces.entries()) {
      state.textContent = `${i} / ${pieces.length} ${t("turns_done")}`;
      const out = await postJson(`/api/uploads/${up.id}/stt`, { start, end, engine, bias: S.sttBias, no_patient_data: true });
      if (token !== S.audioToken) return;
      const r = out.results[0];
      logEvent("stt", { start, end, engine: r.engine, text: r.text, model: r.model, latency_ms: r.latency_ms, error: r.error });
      if (r.error) {
        failed += 1;
        if (failed === 3) throw new Error(r.error); // an engine that keeps failing will not recover by itself
        continue;
      }
      if (!r.text) continue;
      S.turns = closeAll(addSegment(S.turns, "CG", S.autoPunct ? punctuate(r.text) : r.text, start));
      renderTranscript();
    }
    state.textContent = !S.turns.length ? t("no_speech_found")
      : `${pieces.length - failed} / ${up.segments.length} ${t("turns_done")}. ${t("speakers_note")}`;
    if (up.segments.length > limit) toast(t("too_many_turns"), "error");
    if (S.autoSend) requestScore();
    if (S.turns.length) taskDone(2);
  } catch (err) {
    if (token !== S.audioToken) return;
    state.textContent = friendlyError(err.message);
    toast(err.message, "error");
    logEvent("upload_error", { message: err.message });
  }
  renderAll();
}

async function deleteRecordings(id = null) {
  const open = S.audio;
  if (!id || open?.id === id) closeRecording();
  try {
    await postJson("/api/uploads/delete", { id });
    toast(t("deleted"), "info");
  } catch (err) {
    toast(err.message, "error");
  }
}

function followPlayback() {
  const at = turnAt(S.turns, $("player").currentTime);
  if (at === S.playing) return;
  S.playing = at;
  [...$("transcript").children].forEach((li, i) => {
    li.classList.toggle("playing", i === at);
    if (i === at) li.scrollIntoView({ block: "nearest" });
  });
}

function renderOpen() {
  const to = audioGoesTo(S.uploadEngine);
  const st = S.status?.stt?.[S.uploadEngine] || "unknown";
  const box = $("open-privacy");
  box.classList.toggle("error", Boolean(to) || st !== "ready");
  box.textContent = `${to ? `${t("audio_leaves")}: ${to}.` : t("audio_local")}${st === "ready" ? "" : ` ${friendlyError(st)}`}`;
  $("open-attest").checked = S.attested;
  $("open-file").disabled = !S.attested;
  $("open-paste").disabled = !S.attested;
  $("open-drop").classList.toggle("disabled", $("open-file").disabled);
}

// ------------------------------------------------------------------ starter tasks

function taskDone(n) {
  if (S.guideDone.includes(n)) return;
  S.guideDone = [...S.guideDone, n];
  store.set("guideDone", S.guideDone);
  renderGuide();
}

function renderGuide() {
  $("guide-tasks").hidden = !S.guideOpen;
  $("guide-hide").textContent = S.guideOpen ? t("hide") : t("show");
  $("guide-hide").setAttribute("aria-expanded", String(S.guideOpen));
  for (const n of [1, 2, 3]) $(`task-${n}`).classList.toggle("done", S.guideDone.includes(n));
}

function openDialog() {
  openError("");
  renderOpen();
  $("open-dialog").showModal();
}

/** Read the same call again with the next reader that is ready; renderScores lists the differences. */
function compareReaders() {
  if (S.scoring || !S.result) {
    toast(t(S.scoring ? "compare_wait" : "compare_first"), "info");
    return;
  }
  const next = ["bert", "laya", "laya-smart-fast", "jev-smart", "lexical", "laya-smart", "jev"]
    .find((id) => id !== S.result.reader && readerUsable(id));
  if (next) setReader(next);
  else toast(t("compare_one"), "info");
}

// ------------------------------------------------------------------ scoring

class ApiError extends Error {
  constructor(status, message, details) {
    super(message);
    this.status = status;
    this.details = details;
  }
}

async function postScore(input) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 180_000);
  S.scoring = true;
  S.req = { reader: input.reader, turns: input.turns.length, started: performance.now(), ctrl, cancelled: false };
  renderScoring();
  try {
    const res = await fetch("/api/score", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ reader: input.reader, window: input.window, turns: input.turns, no_patient_data: true }),
      signal: ctrl.signal,
    });
    let body = {};
    try {
      body = await res.json();
    } catch {
      /* non-JSON error page */
    }
    if (!res.ok) throw new ApiError(res.status, body.error || res.statusText, body.details);
    return body;
  } catch (err) {
    if (err.name === "AbortError") {
      throw new ApiError(0, S.req?.cancelled ? "Cancelled here. A local model finishes its current call before taking the next one."
        : "The reader took longer than 180 s. Try again, shorten the window (Settings) or switch reader.");
    }
    if (err instanceof TypeError) throw new ApiError(0, "Lost connection to the local server. Is it still running?");
    throw err;
  } finally {
    clearTimeout(timer);
    S.scoring = false;
    S.req = null;
    renderScoring();
  }
}

const scheduler = new Scheduler(
  postScore,
  (res, input) => {
    S.prev = S.result;
    S.imported = null;
    S.result = { turnsKey: JSON.stringify(input.turns), ...res, e2eMs: input.finalAt ? performance.now() - input.finalAt : null, turnCount: input.turns.length };
    if (S.prev && S.prev.reader !== res.reader && S.prev.turnsKey === S.result.turnsKey) taskDone(3);
    S.error = null;
    for (const c of res.calls) {
      S.calls += 1;
      if (!c.cache_hit && typeof c.cost_usd === "number") S.costTotal += c.cost_usd;
    }
    logEvent("score", { turns: input.turns.length, reader: res.reader, readings: res.readings, quantities: res.quantities,
      decision: res.decision, calls: res.calls, evidence: res.evidence, server_ms: res.server_ms, e2e_ms: S.result.e2eMs });
    renderScores();
    renderScoring(); // postScore redrew it before this result was stored
  },
  (err) => {
    S.error = err.status === 429 ? "Rate limit reached: slow down a little." : err.message;
    logEvent("score_error", { status: err.status ?? null, message: err.message });
    renderScores();
    renderScoring();
  },
);

function requestScore() {
  if (!S.attested || !S.turns.some((x) => x.speaker === "CG")) return;
  scheduler.request({
    turns: toRequestTurns(S.turns), finalAt: S.lastFinalAt, reader: S.reader,
    window: S.window ? Number(S.window) : null,
  });
}

// ------------------------------------------------------------------ rendering

function applyI18n() {
  document.documentElement.lang = S.ui === "bn" ? "bn" : "en";
  for (const el of document.querySelectorAll("[data-i18n]")) el.textContent = t(el.dataset.i18n);
  for (const el of document.querySelectorAll("[data-i18n-html]")) {
    const tmp = new DOMParser().parseFromString(`<p>${t(el.dataset.i18nHtml)}</p>`, "text/html").body.firstChild;
    el.replaceChildren(...tmp.childNodes); // only our own dictionary text reaches here
  }
  $("ui-lang").textContent = S.ui === "bn" ? "English" : "বাংলা";
  $("start-collapse").textContent = S.startOpen ? t("hide") : t("show");
  for (const [id, tip] of Object.entries(TIPS)) $(id).title = tip[S.ui] ?? tip.en;
  renderAll();
  renderReaders();
  renderGuide();
  renderOpen();
}

function chip(label, value, kind) {
  return h("span", { class: `chip ${kind}` }, h("span", { class: "dot", "aria-hidden": "true" }), h("span", { class: "chip-k", text: label }), h("span", { text: value }));
}

function renderChips() {
  const st = S.status;
  const el = $("chips");
  el.replaceChildren();
  if (!st) return;
  const r = st.readers[S.reader];
  const { name } = readerInfo(S.reader);
  if (r) el.append(chip(name, r.status, r.status === "ready" ? "ok" : r.status === "loading" ? "wait" : "bad"));
  if (S.listening) el.append(chip("Mic", "live", "live"));
}

function renderMic() {
  const btn = $("mic");
  const on = S.listening || S.starting || speech.wanted;
  btn.setAttribute("aria-pressed", String(on));
  btn.classList.toggle("on", S.listening && !speech.paused);
  btn.classList.toggle("speaking", S.speaking);
  const noMic = S.sttEngine === "browser" ? !SR : !navigator.mediaDevices?.getUserMedia;
  btn.disabled = noMic;
  $("mic-label").textContent = on ? t("mic_stop") : t("mic_start");
  const who = currentSpeaker() === "CG" ? t("as_cg") : t("as_hw");
  const engine = S.sttEngine === "browser" ? S.lang : S.sttEngine;
  $("mic-state").textContent = noMic ? t("mic_unsupported")
    : S.speaking ? (speech.paused ? t("mic_speaking") : `${t("mic_listening")} · ${who}`)
      : S.starting ? t("mic_starting") : S.listening ? `${t("mic_listening")} · ${engine} · ${who}` : t("mic_off");
  renderChips();
}

function renderSpeaker() {
  $("call-help").hidden = Boolean(S.script); // a script has its own "Read now" box
  const sp = currentSpeaker();
  $("type-text").placeholder = t(sp === "CG" ? "type_placeholder" : "type_placeholder_hw");
  const locked = Boolean(S.script && S.line < S.script.lines.length);
  for (const [id, who] of [["spk-cg", "CG"], ["spk-hw", "HW"]]) {
    const b = $(id);
    b.setAttribute("aria-pressed", String(sp === who));
    b.disabled = locked;
    b.title = locked ? "The script sets who is speaking" : TIPS[id][S.ui];
  }
}

function fmtClock(sec) {
  if (sec === null || sec === undefined) return "";
  const s = Math.floor(sec);
  return `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
}

/** One tap on the speaker's name gives the turn to the other person, and the call is read again. */
function switchSpeaker(i) {
  const from = S.turns[i].speaker;
  const speaker = from === "CG" ? "HW" : "CG";
  S.turns = editTurn(S.turns, i, { text: S.turns[i].text, speaker });
  logEvent("edit", { turn: i, from_speaker: from, speaker });
  if (S.autoSend && S.turns.some((x) => x.speaker === "CG")) requestScore();
  renderAll();
}

function renderTranscript() {
  const list = $("transcript");
  const nearBottom = list.scrollHeight - list.scrollTop - list.clientHeight < 60;
  list.replaceChildren();
  S.turns.forEach((turn, i) => {
    const low = S.lowConf.has(i);
    list.append(h("li", { class: `turn ${turn.speaker.toLowerCase()}${low ? " lowconf" : ""}${i === S.playing ? " playing" : ""}` },
      h("div", { class: "turn-meta" },
        h("button", { class: "turn-who", type: "button", title: t("switch_speaker"), onclick: () => switchSpeaker(i) }, `${turn.speaker === "CG" ? t("caregiver") : t("health_worker")} ⇄`),
        h("span", { class: "turn-t", text: fmtClock(turn.t) }),
        h("span", { class: "turn-actions" },
          SYNTH ? h("button", { class: "icon-btn", type: "button", "aria-label": `Speak turn ${i + 1}`, title: "Speak", onclick: () => voice.say(turn.text) }, "🔊") : null,
          h("button", { class: "icon-btn", type: "button", "aria-label": `Correct turn ${i + 1}`, title: "Correct this turn", onclick: () => openEdit(i) }, "✎"))),
      h("p", { class: "turn-text", lang: "bn", text: turn.text }),
      low ? h("span", { class: "turn-note", text: "Low recognition confidence: check with ✎" }) : null));
  });
  if (S.interim) {
    list.append(h("li", { class: `turn ${currentSpeaker().toLowerCase()} interim`, "aria-hidden": "true" },
      h("p", { class: "turn-text", lang: "bn", text: `${S.interim} …` })));
  }
  if (S.pendingStt) {
    list.append(h("li", { class: "turn interim", "aria-hidden": "true" },
      h("p", { class: "turn-text", text: `${t("transcribing")} (${S.pendingStt})` })));
  }
  $("transcript-empty").hidden = S.turns.length > 0 || Boolean(S.interim) || S.pendingStt > 0;
  if (nearBottom) list.scrollTop = list.scrollHeight;
  $("clock").textContent = fmtClock(S.t0 === null ? 0 : (performance.now() - S.t0) / 1000);
  const m = meanCer();
  $("asr-score").hidden = m === null;
  if (m !== null) {
    $("asr-score").textContent = `${t("asr_accuracy")}: CER ${(m * 100).toFixed(1)}% · ${S.asr.length} lines`;
    $("asr-score").title = "Character error rate of speech recognition against the script lines read so far";
  }
}

function renderScript() {
  const script = S.script;
  const shown = script || S.scripts.find((s) => s.id === $("script-select").value);
  $("script-meta").textContent = shown ? `${shown.variant === "codemixed" ? "Code-mixed Bangla–English" : "Bangla"} · ${shown.lines.filter((l) => l.speaker === "CG").length} caregiver lines${shown.tags.length ? ` · ${shown.tags.join(", ").replaceAll("_", " ")}` : ""}` : "";
  const list = $("script-lines");
  list.replaceChildren();
  const asrBy = Object.fromEntries(S.asr.map((x) => [x.line, x]));
  (shown?.lines || []).forEach((line, i) => {
    const state = !script ? "upcoming" : i < S.line ? "done" : i === S.line ? "current" : "upcoming";
    const expect = Object.entries(line.expect || {}).map(([k, v]) => h("span", { class: `tag ${typeof v === "string" ? v : "num"}`, text: `${k.replaceAll("_", " ")}: ${typeof v === "string" ? t(v).toLowerCase() : v}` }));
    const a = asrBy[i];
    list.append(h("li", { class: `sline ${line.speaker.toLowerCase()} ${state}`, "aria-current": state === "current" ? "step" : null },
      h("div", { class: "sline-top" },
        h("span", { class: "sline-who", text: line.speaker === "CG" ? `${t("caregiver")} · read aloud` : `${t("health_worker")}${S.readHw ? " · read aloud" : " · added for you"}` }),
        SYNTH ? h("button", { class: "icon-btn", type: "button", title: "Speak this line", "aria-label": `Speak line ${i + 1}`, onclick: () => voice.say(line.text) }, "🔊") : null),
      h("p", { class: "sline-text", lang: "bn", text: line.text }),
      a ? h("span", { class: "sline-asr", lang: "bn", text: `Heard: “${a.hyp}” · CER ${(a.cer * 100).toFixed(0)}% · WER ${(a.wer * 100).toFixed(0)}%` }) : null,
      expect.length ? h("div", { class: "tags" }, expect) : null));
  });
  const running = Boolean(script && S.line < script.lines.length);
  $("script-next").disabled = !running;
  $("script-start").textContent = script ? t("restart_script") : t("start_script");
  const sim = $("script-simulate");
  sim.textContent = S.simulating && !S.voiceSim ? t("stop_simulation") : t("simulate");
  sim.setAttribute("aria-pressed", String(S.simulating && !S.voiceSim));
  const vs = $("script-voice");
  vs.textContent = S.voiceSim ? t("stop_voice_sim") : t("voice_sim");
  vs.setAttribute("aria-pressed", String(S.voiceSim));
  vs.disabled = !SR || !SYNTH;

  const readNow = $("read-now");
  const line = running ? script.lines[S.line] : null;
  readNow.hidden = !line;
  if (line) {
    readNow.classList.toggle("hw", line.speaker === "HW");
    $("read-now-label").textContent = `${t("read_now")} · ${line.speaker === "CG" ? t("caregiver") : t("health_worker")}`;
    $("read-now-text").textContent = line.text;
    $("read-now-meter").style.width = `${Math.round(S.coverage * 100)}%`;
    $("read-now-cov").textContent = S.coverage ? `${Math.round(S.coverage * 100)}% ${t("words_heard")}` : t("waiting_speech");
    $("read-now-speak").hidden = !SYNTH;
  }
  const current = list.querySelector(".current");
  if (current && $("panel-script").open) current.scrollIntoView({ block: "nearest" });
}

let sendTicker;
function renderScoring() {
  $("scoring").hidden = !S.scoring;
  const st = $("send-status");
  const r = S.req;
  $("cancel-request").hidden = !r;
  clearInterval(sendTicker);
  if (r) {
    const tick = () => {
      st.textContent = `Sent ${r.turns} turns to ${r.reader} · ${((performance.now() - r.started) / 1000).toFixed(1)} s${scheduler.pending ? " · a newer call is queued" : ""}`;
    };
    tick();
    sendTicker = setInterval(tick, 200);
    return;
  }
  if (S.error) st.textContent = `Last request failed: ${friendlyError(S.error)}`;
  else if (S.imported) st.textContent = `${t("reopened")} ${S.imported.reader}${S.imported.version ? ` (${S.imported.version})` : ""} · ${S.imported.at.slice(0, 10)}`;
  else if (S.result) {
    const tm = S.result.timing_ms || {};
    const stale = S.result.turnCount !== S.turns.length;
    st.textContent = `Last reading: ${S.result.reader}, ${S.result.turnCount} turns · server ${fmtMs(S.result.server_ms)} (reader ${fmtMs(tm.reader)}, decisions ${fmtMs(tm.decisions)})${stale ? " · the call changed since: press Send" : ""}`;
  } else st.textContent = S.autoSend ? "Readings start after the first caregiver turn." : "Auto-send is off: press Send to reader.";
}

function stateLabel(s) {
  return s === "not_discussed" ? t("not_discussed") : t(s);
}

function bar(p) {
  return h("div", { class: "pbar", role: "img", "aria-label": STATES.map((s) => `${stateLabel(s)} ${Math.round(p[s] * 100)}%`).join(", ") },
    ...STATES.map((s) => h("span", { class: `seg-${s}`, style: { flexGrow: String(Math.max(p[s], 0)) } })));
}

function findingName(f) {
  const bn = f.bn || f.label_bn;
  const main = S.ui === "bn" && bn ? bn : f.en;
  const second = S.ui === "bn" ? (bn ? f.en : null) : bn;
  return h("span", { class: "fname" }, h("span", { text: main }), second ? h("span", { class: "fname-bn", lang: S.ui === "bn" ? "en" : "bn", text: second }) : null);
}

function why(fid) {
  const ev = S.result?.evidence?.[fid];
  if (!ev?.length) return null;
  const last = ev[ev.length - 1];
  const kind = last.kind === "linked_answer" ? "answer to the question" : last.kind === "hedged" ? "hedged" : last.polarity === "absent" ? "denied" : "said";
  return h("span", { class: "why" }, "Heard ", h("q", { lang: "bn", text: last.said || last.cue }), ` · ${kind}`);
}

/** Say the next question and put it in the call as the health worker's turn: a bare "না" needs its question. */
function askQuestion(text) {
  if (!S.script) {
    S.turns = closeAll(addSegment(closeAll(S.turns), "HW", text, S.t0 === null ? null : (performance.now() - S.t0) / 1000));
    logEvent("segment", { speaker: "HW", text, source: "ask_button" });
    setSpeaker("CG");
    renderAll();
  }
  if (SYNTH) voice.say(text);
}

function renderDecision(d) {
  const box = $("decision");
  box.replaceChildren();
  if (!d) return;
  if (!d.available) {
    box.append(h("div", { class: "decision locked" },
      h("div", { class: "decision-head" }, h("span", { class: "lock", "aria-hidden": "true" }), h("strong", { text: "Triage decisions are locked" })),
      h("p", { text: "ISOLATE, URGENCY, NEXT QUESTION and ESCALATE appear here once the rules in configs/rules.yaml are filled in (Settings > Clinical rules). This page never makes them up." }),
      h("p", { class: "hint small", text: `Reason: ${d.reason}` })));
    return;
  }
  const u = levelOf(d);
  const heard = d.heard !== false; // false: only a greeting so far, no ground for any level
  const timeline = (d.timeline ?? []).filter((r) => r.heard !== false);
  const prev = timeline.length > 1 ? timeline[timeline.length - 2] : null; // previous caregiver turn with a verdict
  const pct = (v) => `${Math.round(v * 100)}%`;
  const delta = (now, before) => {
    const pts = before === undefined ? 0 : Math.round((now - before) * 100);
    return pts ? h("span", { class: `delta ${pts > 0 ? "up" : "down"}`, text: ` ${pts > 0 ? "▲" : "▼"}${Math.abs(pts)}` }) : null;
  };
  const changed = prev && (levelOf(prev) !== u || prev.isolate !== d.isolate);
  const el = heard && !d.unsure_about && d.expected_loss;
  const members = (d.next_question_members || []).map((id) => S.findings.find((f) => f.id === id)).filter(Boolean);
  const nq = members[0] || S.findings.find((f) => f.id === d.next_question); // a group is asked one sign at a time
  box.append(h("div", { class: `decision flash${changed ? " changed" : ""}` },
    h("p", { class: "hint small dupdated" }, `Updated after caregiver turn ${d.timeline.length} (${new Date().toLocaleTimeString()})`,
      changed ? h("strong", { text: ` · changed from ${URGENCY_LABEL[levelOf(prev)] ?? t("UNSURE")}, isolate ${prev.isolate ? "yes" : "no"}` }) : ""),
    h("div", { class: "dgrid" },
      !heard ? h("div", { class: "dcell" }, h("div", { class: "dk", text: t("urgency") }), h("div", { class: "dv", text: "—" }))
        : h("div", { class: `dcell urg-${u}` }, h("div", { class: "dk", text: t("urgency") }), h("div", { class: "dv" }, h("span", { class: "sicon", "aria-hidden": "true" }), t(u)),
        h("div", { class: "hint small" }, Object.entries(d.p_urgency).flatMap(([k, v], i) =>
          [i ? " · " : "", `${t(k)} ${pct(v)}`, delta(v, prev?.p_urgency?.[k])])),
        h("div", { class: "hint small", text: `${t("not_discussed")}: ${Object.values(d.findings).filter((s) => s === "not_discussed").length}` }),
        u === "HOME_CARE_CALLBACK" ? h("div", { class: "hint small" }, h("strong", { text: t("home_not_final") })) : null),
      !heard ? h("div", { class: "dcell" }, h("div", { class: "dk", text: t("isolate") }), h("div", { class: "dv", text: "—" }))
        : h("div", { class: `dcell iso-${d.isolate ? "yes" : "no"}` }, h("div", { class: "dk", text: t("isolate") }), h("div", { class: "dv", text: t(d.isolate ? "yes" : "no") }),
        h("div", { class: "hint small" }, `P = ${pct(d.p_isolate)}`, delta(d.p_isolate, prev?.p_isolate))),
      h("div", { class: "dcell" }, h("div", { class: "dk", text: t("next_question") }), h("div", { class: "dv small", lang: nq ? "bn" : null, text: nq ? questionFor(nq) : t("no_question") }),
        nq ? h("div", { class: "hint small", text: nq.en + (members.length > 1 ? ` · ${t("danger_left")}: ${members.length}` : "") }) : null,
        nq ? h("button", { class: "btn small", type: "button", onclick: () => askQuestion(questionFor(nq)), text: t("speak_question") }) : null),
      h("div", { class: `dcell ${d.escalate.length ? "esc" : ""}` }, h("div", { class: "dk", text: t("escalate") }), h("div", { class: "dv", text: t(d.escalate.length ? "yes" : "no") }),
        d.escalate.length ? h("div", { class: "hint small", text: d.escalate.join("; ") }) : null)),
    d.overrides?.length ? h("p", { class: "hint small", text: `Safety rule applied: ${d.overrides.join(", ")}` }) : null,
    el ? h("p", { class: "hint small", text: `Why these labels: each is the option with the lowest expected loss under the loss matrix in Settings > Clinical rules (placeholder until the PI sets it). `
      + `Urgency: ${Object.entries(el.urgency).map(([k, v]) => `${URGENCY_LABEL[k]} ${v.toFixed(2)}`).join(" · ")}. `
      + `Isolate: yes ${el.isolate.yes.toFixed(2)} · no ${el.isolate.no.toFixed(2)}. A label changes only when another option's loss becomes lower; the percentages above move every turn.` }) : null,
    timeline.length ? h("details", { class: "voi", open: true },
      h("summary", { text: `Turn by turn (${timeline.length} caregiver turns)` }),
      h("table", { class: "voi-table" },
        h("thead", {}, h("tr", {}, ["Turn", "Urgency", "Go now", "24 h", "Home", "Isolate", "Next question"].map((x) => h("th", { text: x })))),
        h("tbody", {}, timeline.map((r, i) => h("tr", { class: i === timeline.length - 1 ? "chosen" : "" },
          h("td", { text: String(r.turn + 1) }), h("td", { text: URGENCY_LABEL[levelOf(r)] ?? t("UNSURE") }),
          ...URGENCY_ORDER.map((k) => h("td", { text: r.p_urgency ? pct(r.p_urgency[k]) : "" })),
          h("td", { text: `${r.isolate ? "yes" : "no"} ${r.p_isolate !== undefined ? pct(r.p_isolate) : ""}` }),
          h("td", { text: r.next_question ? (r.next_question.startsWith("group:") ? r.next_question.slice(6).replace("_", " ") : S.findings.find((f) => f.id === r.next_question)?.en || r.next_question) : "none" }))))))
      : null,
    d.next_question_reason ? h("details", { class: "voi" },
      h("summary", { text: `Why this next question: ${d.next_question_reason}` }),
      d.voi?.length ? h("table", { class: "voi-table" },
        h("thead", {}, h("tr", {}, h("th", { text: "Open finding" }), h("th", { text: "P(decision changes)" }), h("th", { text: "Value of information" }))),
        h("tbody", {}, d.voi.map((x) => h("tr", { class: x.finding === d.next_question ? "chosen" : "" },
          h("td", { text: x.members ? `Group: ${x.members.length} findings asked together` : S.findings.find((f) => f.id === x.finding)?.en || x.finding }),
          h("td", { text: `${Math.round(x.p_change * 100)}%` }), h("td", { text: x.voi.toFixed(3) }))))) : null) : null));
}

function renderScores() {
  const r = S.result;
  const metrics = $("metrics");
  metrics.replaceChildren();
  const err = $("score-error");
  err.hidden = !S.error;
  if (S.error) {
    err.replaceChildren(h("span", { text: `Scoring failed: ${friendlyError(S.error)}`, title: S.error }), " ",
      h("button", { class: "btn small", type: "button", onclick: requestScore, text: "Retry" }));
  }
  if (!r) {
    for (const id of ["findings-heard", "findings-nd", "quantities", "decision", "match"]) $(id).replaceChildren();
    $("findings-empty").hidden = false;
    $("findings-empty").firstElementChild.textContent = t("empty_scores");
    $("numbers-box").hidden = true;
    $("nd-summary").textContent = t("not_discussed");
    return;
  }
  const call = r.calls[0] || {};
  const metric = (k, v, title) => h("div", { class: "metric", title }, h("span", { class: "mk", text: k }), h("span", { class: "mv", text: v }));
  metrics.append(
    metric("Speech → score", fmtMs(r.e2eMs), "From the end of the utterance to these scores on screen"),
    metric("Reader time", call.cache_hit ? "cached" : fmtMs(call.latency_ms), "Reader time, measured on the server"),
    metric("Session cost", `$${S.costTotal.toFixed(5)}`, "Sum over new (uncached) reader calls"),
    metric("Model", call.model_version ? call.model_version.split(" ")[0].split("/").pop() : r.reader, call.model_version || ""));
  if (call.context_truncated) metrics.append(h("div", { class: "metric warn", text: "Call longer than the reader's context: the oldest turns were cut" }));

  renderDecision(r.decision);

  const expected = S.script ? expectedAt(S.script, spokenUpto()) : null;
  const rows = expected ? compare(S.findings, r.readings, r.quantities, expected) : [];
  const byId = Object.fromEntries(rows.map((x) => [x.id, x]));
  const match = $("match");
  match.replaceChildren();
  if (expected) {
    const ok = rows.filter((x) => x.ok).length;
    match.append(h("div", { class: `match ${ok === rows.length ? "all" : ""}` },
      h("strong", { text: `${t("matches_script")}: ${ok}/${rows.length}` }),
      h("span", { class: "hint small", text: "Engineer-written expectations, not clinical gold." })));
  }

  if (S.prev && S.prev.reader !== r.reader && S.prev.turnsKey === r.turnsKey) { // the same call, read by two readers
    const diff = diffReadings(S.prev.readings, r.readings);
    match.append(h("div", { class: `match ${diff.length ? "" : "all"}` },
      h("strong", { text: `${readerInfo(S.prev.reader).name} → ${readerInfo(r.reader).name}` }),
      diff.length ? h("ul", { class: "plain small" }, h("li", { text: `${t("compare_diff")}: ${diff.length}` }), diff.map((x) =>
        h("li", { text: `${S.findings.find((f) => f.id === x.id)?.en || x.id}: ${stateLabel(x.from)} → ${stateLabel(x.to)}` })))
        : h("span", { class: "small", text: t("compare_same") })));
  }
  const reps = r.asr_repairs || [];
  if (reps.length) {
    match.append(h("p", { class: "hint small repairs" }, "Speech-recognition spellings read as: ",
      ...reps.map((x, i) => h("span", { lang: "bn", class: x.ambiguous ? "amb" : "" },
        `${i ? " · " : ""}${x.heard} → ${x.means}${x.ambiguous ? " (ambiguous: lower confidence)" : ""}`))));
  }
  const heard = $("findings-heard");
  const nd = $("findings-nd");
  heard.replaceChildren();
  nd.replaceChildren();
  let ndCount = 0;
  for (const f of S.findings) {
    if (f.answer_type !== "choice3") continue;
    const p = r.readings[f.id];
    if (!p) continue;
    const top = argmax(p);
    const was = S.prev?.readings?.[f.id] ? argmax(S.prev.readings[f.id]) : null;
    const cmp = byId[f.id];
    const mark = cmp ? h("span", { class: `exp ${cmp.ok ? "ok" : "bad"}`, title: `Script says: ${stateLabel(cmp.expected)}`, text: cmp.ok ? "✓ matches script" : `✗ script: ${stateLabel(cmp.expected).toLowerCase()}` }) : null;
    if (top === "not_discussed") {
      ndCount += 1;
      nd.append(h("li", { class: cmp && !cmp.ok ? "bad" : "" }, findingName(f), h("span", { class: "nd-p", text: `${Math.round(p.not_discussed * 100)}%` }), mark));
      continue;
    }
    heard.append(h("li", { class: `finding ${was !== null && was !== top ? "changed" : ""}` },
      h("div", { class: "frow" }, findingName(f), h("span", { class: `fstate st-${top}`, text: `${stateLabel(top)} ${Math.round(p[top] * 100)}%` })),
      bar(p), why(f.id), mark));
  }
  $("findings-empty").hidden = heard.children.length > 0;
  if (!heard.children.length) $("findings-empty").firstElementChild.textContent = t("no_findings");
  $("nd-summary").textContent = `${t("not_discussed")} (${ndCount})`;

  const q = $("quantities");
  q.replaceChildren();
  let shownQ = 0;
  for (const f of S.findings) {
    if (f.answer_type !== "quantity") continue;
    const v = r.quantities[f.id];
    const cmp = byId[f.id];
    if (!v?.span && !cmp) continue; // only numbers that were said (or that the script states)
    shownQ += 1;
    q.append(h("div", { class: "qrow" }, h("dt", {}, findingName(f)),
      h("dd", {}, h("span", { class: "qv", text: fmtQuantity(v, f.unit) }), v?.span ? h("span", { class: "qspan", lang: "bn", text: ` “${v.span}”` }) : null,
        cmp ? h("span", { class: `exp ${cmp.ok ? "ok" : "bad"}`, text: cmp.ok ? " ✓" : ` ✗ script: ${cmp.expected}` }) : null)));
  }
  const numbersRead = Object.keys(r.quantities).length > 0; // a bert checkpoint without the number head
  if (!numbersRead) q.append(h("p", { class: "hint small", text: t("numbers_not_read") }));
  $("numbers-box").hidden = numbersRead && shownQ === 0;
}

function readerUsable(name) {
  const r = S.status?.readers[name];
  return Boolean(r && (r.status === "ready" || r.status === "loading"));
}

function recommendedReader() {
  const best = S.status?.readers.laya?.fine_tuned ? ["laya"] : []; // plain Laya is only usable when fine-tuned
  return ["bert", ...best, "laya-smart-fast", "laya-smart", "jev-smart", "lexical"].find(readerUsable) || "lexical";
}

function setReader(name) {
  if (!readerUsable(name)) return;
  S.reader = name;
  store.set("reader", name);
  renderReaders();
  renderChips();
  requestScore();
}

function renderReaders() {
  const st = S.status;
  const rec = st ? recommendedReader() : null;
  const sel = $("reader");
  sel.replaceChildren();
  const cards = $("reader-cards");
  cards.replaceChildren();
  for (const r of READERS.map((x) => readerInfo(x.id))) {
    const state = st?.readers[r.id];
    const usable = readerUsable(r.id);
    sel.append(h("option", { value: r.id, disabled: !usable, text: `${r.name}${state ? ` · ${state.status}` : ""}` }));
    cards.append(h("button", {
      class: "reader-card", type: "button", role: "radio", "aria-checked": String(S.reader === r.id), disabled: !usable,
      title: state?.detail || "", onclick: () => setReader(r.id),
    },
    h("span", { class: "rc-name" }, r.name, r.id === rec ? h("span", { class: "rc-badge rec", text: t("recommended") }) : null),
    h("span", { class: "rc-desc", text: r.desc }),
    h("span", { class: "rc-state", text: state ? `${state.status}${state.status !== "ready" ? ` · ${friendlyError(state.detail)}` : state.fine_tuned ? ` · ${state.detail}` : ""}` : "…" })));
  }
  sel.value = S.reader;
  const about = $("about-readers");
  about.replaceChildren();
  if (st) {
    about.append(h("ul", { class: "plain" }, READERS.map((x) => readerInfo(x.id)).map((r) => h("li", {}, h("strong", { text: r.name }),
      `: ${st.readers[r.id]?.status || "unknown"}. ${r.desc} ${st.readers[r.id]?.detail ? `(${st.readers[r.id].detail})` : ""}`))));
    $("about-status").textContent = st.decisions.available
      ? "Decision rules are configured: the live test shows ISOLATE, URGENCY, NEXT QUESTION and ESCALATE."
      : `Current status: the clinical rules are not filled in yet (${st.pending_config_items} configuration items await clinician review), so the live test shows the readings only. Decisions switch on automatically once the rules exist.`;
  }
}

function renderVoices(v = voice) {
  const sel = $("tts-voice");
  if (!sel) return;
  sel.replaceChildren();
  const voices = v.voices;
  const bn = voices.filter((v) => String(v.lang).toLowerCase().startsWith("bn"));
  sel.append(h("option", { value: "", text: "Automatic (best Bangla voice)" }));
  for (const v of (bn.length ? bn : voices)) sel.append(h("option", { value: v.name, text: `${v.name} · ${v.lang}${v.localService ? " · on device" : ""}` }));
  sel.value = S.ttsVoice;
  const chosen = v.voice;
  $("tts-state").textContent = !SYNTH ? "This browser cannot speak text."
    : chosen ? `Speaking with ${chosen.name} (${chosen.lang})${chosen.localService ? ", on this device" : ", a network voice"}.`
      : "No Bangla voice installed: install one in the operating system's speech settings (Windows: Settings → Time & language → Speech; Android: Google TTS → Bangla).";
}

function renderPrivacy() {
  const st = S.status?.stt || {};
  const used = [S.sttEngine, S.sttCompare].filter((e) => e && e !== "browser");
  const to = [...new Set(used.map(audioGoesTo).filter(Boolean))];
  $("stt-engine-state").textContent = S.sttEngine === "browser" ? ""
    : `${used.map((e) => `${e}: ${st[e] || "unknown"}`).join(" · ")}. ${to.length ? `Each utterance's audio is sent to ${to.join(" and ")} and cached on this computer (cache/stt-*).` : t("audio_local")}`;
  const local = S.onDevice && SR && "processLocally" in SR.prototype;
  $("stt-privacy").textContent = S.sttEngine !== "browser" ? "The browser's own recognizer is off while a server engine is chosen."
    : !SR ? "" : local
    ? "Speech is recognized on this device."
    : "Speech audio is sent to the browser vendor's speech service (Google for Chrome, Microsoft for Edge) for recognition.";
}

function renderSteps() {
  $("step-attest").classList.toggle("done", S.attested);
}

function showStart(open) {
  S.startOpen = open;
  $("start-steps").hidden = !open;
  $("start-collapse").textContent = open ? t("hide") : t("show");
  $("start-collapse").setAttribute("aria-expanded", String(open));
}

function renderAll() {
  renderMic();
  renderSpeaker();
  renderTranscript();
  renderScript();
  renderScores();
  renderScoring();
  renderSteps();
}

// ------------------------------------------------------------------ on-device recognition

async function checkOnDevice() {
  const state = $("on-device-state");
  const install = $("on-device-install");
  install.hidden = true;
  if (!SR || typeof SR.available !== "function") {
    $("on-device").disabled = true;
    state.textContent = "Not supported by this browser.";
    S.onDevice = false;
    renderPrivacy();
    return;
  }
  if (!S.onDevice) {
    state.textContent = "";
    renderPrivacy();
    return;
  }
  try {
    const result = await SR.available({ langs: [S.lang], processLocally: true });
    if (result === "available") state.textContent = "On-device recognition is ready.";
    else if (result === "downloadable") {
      state.textContent = "The language pack can be downloaded.";
      install.hidden = false;
    } else if (result === "downloading") state.textContent = "The language pack is downloading…";
    else {
      state.textContent = `On-device recognition is not available for ${S.lang}.`;
      S.onDevice = false;
      $("on-device").checked = false;
    }
  } catch (err) {
    state.textContent = `Could not check on-device support: ${err.message}`;
    S.onDevice = false;
    $("on-device").checked = false;
  }
  store.set("onDevice", S.onDevice);
  renderPrivacy();
}

// ------------------------------------------------------------------ edit, export, tabs

let editing = -1;
function openEdit(i) {
  editing = i;
  $("edit-speaker").textContent = `${S.turns[i].speaker === "CG" ? t("caregiver") : t("health_worker")} · turn ${i + 1}`;
  $("edit-text").value = S.turns[i].text;
  $("edit-who").value = S.turns[i].speaker;
  const alts = [...new Set((S.turnAlts[i] || []).filter((a) => a && !S.turns[i].text.includes(a)))].slice(0, 6);
  $("edit-alts").replaceChildren(...(alts.length ? [h("span", { class: "hint small", text: "Other hearings:" })] : []),
    ...alts.map((a) => h("button", { class: "btn small alt", type: "button", lang: "bn", text: a, onclick: () => { $("edit-text").value = a; } })));
  $("edit-dialog").showModal();
}

function onEditClose() {
  const action = $("edit-dialog").returnValue;
  if (editing < 0 || editing >= S.turns.length) return;
  if (action === "save") {
    const turns = editTurn(S.turns, editing, { text: $("edit-text").value, speaker: $("edit-who").value });
    if (!turns) return;
    const { text, speaker } = turns[editing];
    logEvent("edit", { turn: editing, from: S.turns[editing].text, to: text, from_speaker: S.turns[editing].speaker, speaker });
    S.turns = turns;
    S.lowConf.delete(editing);
  } else if (action === "delete") {
    logEvent("delete", { turn: editing, text: S.turns[editing].text });
    S.turns = S.turns.filter((_, j) => j !== editing);
    if (S.script && editing < S.lineStartTurn) S.lineStartTurn -= 1;
  } else {
    return;
  }
  editing = -1;
  if (S.turns.some((x) => x.speaker === "CG")) requestScore();
  else {
    scheduler.reset();
    S.result = null;
  }
  renderAll();
}

function exportSession() {
  const payload = {
    exported_at: new Date().toISOString(), tool: SESSION_TOOL,
    note: "Research demo session. Engineer-written script expectations; not clinical data.",
    settings: { reader: S.reader, lang: S.lang, window: S.window || "whole call", on_device: S.onDevice, read_hw: S.readHw,
      auto_punctuation: S.autoPunct, tts_voice: voice.voice?.name || null, tts_rate: S.ttsRate, user_agent: navigator.userAgent },
    script: S.script?.id || null,
    recording: S.audio, // name, length and engine; the audio itself is not in the file
    reader_versions: S.status?.readers ?? null,
    turns: toRequestTurns(S.turns),
    asr: { lines: S.asr, mean_cer: meanCer(), mean_wer: S.asr.length ? S.asr.reduce((a, x) => a + x.wer, 0) / S.asr.length : null },
    last_result: S.result, events: S.events,
  };
  const blob = new Blob([JSON.stringify(payload, null, 1)], { type: "application/json" });
  const a = h("a", { href: URL.createObjectURL(blob), download: `live-session-${payload.exported_at.replaceAll(":", "-")}.json` });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  S.dirtySinceExport = false;
}

function selectTab(name) {
  for (const tab of ["live", "about"]) {
    const on = tab === name;
    $(`tab-${tab}`).setAttribute("aria-selected", String(on));
    $(`tab-${tab}`).tabIndex = on ? 0 : -1;
    $(`view-${tab}`).hidden = !on;
  }
}

// ------------------------------------------------------------------ wiring

function bindSetting(id, key, { event = "change", read = (el) => el.value, after } = {}) {
  const el = $(id);
  if (el.type === "checkbox") el.checked = S[key];
  else el.value = S[key];
  el.addEventListener(event, () => {
    S[key] = el.type === "checkbox" ? el.checked : read(el);
    store.set(key, S[key]);
    after?.();
  });
}

function wire() {
  $("tab-live").addEventListener("click", () => selectTab("live"));
  $("tab-about").addEventListener("click", () => selectTab("about"));
  document.querySelector(".tabs").addEventListener("keydown", (e) => {
    if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      const next = $("tab-live").getAttribute("aria-selected") === "true" ? "about" : "live";
      selectTab(next);
      $(`tab-${next}`).focus();
    }
  });
  $("ui-lang").addEventListener("click", () => {
    S.ui = S.ui === "bn" ? "en" : "bn";
    store.set("ui", S.ui);
    applyI18n();
  });
  $("open-settings").addEventListener("click", () => {
    $("settings-dialog").showModal();
    loadRules();
  });
  $("rules-reload").addEventListener("click", loadRules);
  $("rules-file").addEventListener("change", loadRules);
  $("send-now").addEventListener("click", () => {
    if (needAttest()) return;
    if (!S.turns.some((x) => x.speaker === "CG")) {
      toast("Add a caregiver turn first.", "info");
      return;
    }
    logEvent("send_now", { turns: S.turns.length });
    requestScore();
  });
  bindSetting("auto-send", "autoSend", { after: renderScoring });
  $("cancel-request").addEventListener("click", () => {
    if (!S.req) return;
    S.req.cancelled = true;
    S.req.ctrl.abort();
    logEvent("send_cancelled", {});
  });
  const restartMic = () => {
    if (S.listening || S.starting) {
      recognizers.browser.stop();
      recognizers.server.stop();
      toast("Speech engine changed. Start listening again.", "info");
    }
  };
  bindSetting("stt-engine", "sttEngine", { after: () => { restartMic(); renderPrivacy(); renderMic(); } });
  bindSetting("stt-compare", "sttCompare", { after: renderPrivacy });
  bindSetting("stt-bias", "sttBias");
  bindSetting("stt-pause", "sttPause", { event: "input", read: (el) => Number(el.value), after: () => { $("stt-pause-out").textContent = `${S.sttPause} ms`; } });
  $("stt-pause-out").textContent = `${S.sttPause} ms`;
  $("rules-save").addEventListener("click", saveRules);
  $("start-collapse").addEventListener("click", () => showStart(!S.startOpen));

  for (const id of ["attest", "open-attest"]) $(id).addEventListener("change", (e) => {
    S.attested = e.target.checked;
    $("attest").checked = S.attested;
    if (!S.attested) {
      speech.stop();
      stopSimulation();
    }
    logEvent("attestation", { value: S.attested });
    renderSteps();
    renderOpen();
  });
  $("open-call").addEventListener("click", openDialog);
  $("guide-hide").addEventListener("click", () => {
    S.guideOpen = !S.guideOpen;
    store.set("guideOpen", S.guideOpen);
    renderGuide();
  });
  $("guide-1").addEventListener("click", () => !S.simulating && simulate());
  $("guide-2").addEventListener("click", openDialog);
  $("guide-3").addEventListener("click", compareReaders);
  $("open-paste").addEventListener("click", () => openTranscript($("open-text").value, "pasted"));
  $("open-close").addEventListener("click", () => $("open-dialog").close());
  bindSetting("open-engine", "uploadEngine", { after: renderOpen });
  $("open-file").addEventListener("change", (e) => {
    openFile(e.target.files[0]);
    e.target.value = ""; // the same file can be opened again
  });
  $("open-drop").addEventListener("dragover", (e) => e.preventDefault());
  $("open-drop").addEventListener("drop", (e) => {
    e.preventDefault();
    openFile(e.dataTransfer.files[0]);
  });
  $("uploads-delete").addEventListener("click", () => confirm(`${t("delete_all")}?`) && deleteRecordings());
  $("recording-delete").addEventListener("click", () => S.audio && deleteRecordings(S.audio.id));
  $("player").addEventListener("timeupdate", followPlayback);
  $("player").addEventListener("error", () => S.audio && ($("recording-state").textContent = t("recording_gone")));
  $("mic").addEventListener("click", toggleMic);
  $("spk-cg").addEventListener("click", () => setSpeaker("CG"));
  $("spk-hw").addEventListener("click", () => setSpeaker("HW"));

  $("script-select").addEventListener("change", renderScript);
  $("script-start").addEventListener("click", startScript);
  $("script-next").addEventListener("click", nextLine);
  $("script-simulate").addEventListener("click", simulate);
  $("script-voice").addEventListener("click", voiceRoundTrip);
  $("read-now-speak").addEventListener("click", () => voice.say($("read-now-text").textContent));
  bindSetting("read-hw", "readHw", { after: renderScript });

  $("reader").addEventListener("change", (e) => setReader(e.target.value));
  bindSetting("lang", "lang", {
    after: () => {
      if (speech.wanted) {
        speech.stop();
        toast("Language changed. Start listening again.", "info");
      }
      checkOnDevice();
      renderVoices();
    },
  });
  bindSetting("window", "window", { after: requestScore });
  bindSetting("on-device", "onDevice", {
    after: () => {
      if (speech.wanted) {
        speech.stop();
        toast("Recognition mode changed. Start listening again.", "info");
      }
      checkOnDevice();
    },
  });
  bindSetting("auto-punct", "autoPunct");
  bindSetting("tts-hw", "ttsHw");
  bindSetting("tts-pause", "ttsPause");
  bindSetting("tts-voice", "ttsVoice", { after: renderVoices });
  bindSetting("tts-rate", "ttsRate", { event: "input", read: (el) => Number(el.value), after: () => { $("tts-rate-out").textContent = Number(S.ttsRate).toFixed(1); } });
  $("tts-rate-out").textContent = Number(S.ttsRate).toFixed(1);
  $("on-device-install").addEventListener("click", async () => {
    $("on-device-state").textContent = "Downloading the language pack…";
    try {
      const ok = await SR.install({ langs: [S.lang], processLocally: true });
      toast(ok ? "Language pack installed." : "The language pack could not be installed.", ok ? "info" : "error");
    } catch (err) {
      toast(`Install failed: ${err.message}`, "error");
    }
    checkOnDevice();
  });

  $("type-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const input = $("type-text");
    const text = input.value.trim();
    if (!text) return;
    addTyped(text);
    input.value = "";
  });
  $("undo").addEventListener("click", () => {
    if (!S.turns.length) return;
    if (S.script) {
      toast("During a script, correct turns with ✎ or restart the script.", "info");
      return;
    }
    logEvent("undo", { text: S.turns[S.turns.length - 1].text });
    S.turns = S.turns.slice(0, -1);
    if (S.turns.some((x) => x.speaker === "CG")) requestScore();
    else {
      scheduler.reset();
      S.result = null;
    }
    renderAll();
  });
  $("new-call").addEventListener("click", () => {
    if (S.turns.length && S.dirtySinceExport && !confirm("Clear this call? It has not been exported.")) return;
    resetCall();
    showStart(true);
  });
  $("export").addEventListener("click", exportSession);
  $("edit-dialog").addEventListener("close", onEditClose);

  document.addEventListener("keydown", (e) => {
    if (e.defaultPrevented || e.ctrlKey || e.metaKey || e.altKey) return;
    const tag = e.target.tagName;
    if (["INPUT", "TEXTAREA", "SELECT"].includes(tag) || e.target.isContentEditable) return;
    if ($("edit-dialog").open || $("settings-dialog").open || $("open-dialog").open || $("view-live").hidden) return;
    if (e.key === " " && tag !== "BUTTON") {
      e.preventDefault();
      toggleMic();
    } else if (e.key === "c" || e.key === "C") setSpeaker("CG");
    else if (e.key === "h" || e.key === "H") setSpeaker("HW");
    else if (e.key === "n" || e.key === "N") nextLine();
    else if (e.key === "Escape") {
      speech.stop();
      stopSimulation();
      voice.cancel();
    }
  });
  window.addEventListener("beforeunload", (e) => {
    if (S.turns.length && S.dirtySinceExport) e.preventDefault();
  });
  setInterval(() => {
    if (S.t0 !== null) $("clock").textContent = fmtClock((performance.now() - S.t0) / 1000);
  }, 1000);
}

function setSpeaker(who) {
  if (S.script && S.line < S.script.lines.length) return; // the script decides
  if (S.speaker === who) return;
  S.speaker = who;
  S.turns = closeAll(S.turns);
  renderSpeaker();
  renderMic();
}

async function loadRules() {
  try {
    const res = await fetch(`/api/rules?file=${$("rules-file").value}`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    $("rules-text").value = (await res.json()).text;
    $("rules-state").textContent = "";
  } catch (err) {
    $("rules-state").textContent = `Could not load rules: ${err.message}`;
  }
}

async function saveRules() {
  const state = $("rules-state");
  state.textContent = "Saving…";
  try {
    const res = await fetch("/api/rules", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: $("rules-text").value, file: $("rules-file").value }),
    });
    const body = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(body.error || res.statusText);
    state.textContent = body.decisions.available ? "Saved. Decisions are on." : `Saved. Decisions still locked: ${body.decisions.reason}`;
    loadStatus();
    requestScore();
  } catch (err) {
    state.textContent = err.message;
  }
}

async function loadStatus() {
  try {
    const res = await fetch("/api/status");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    S.status = await res.json();
    S.findings = S.status.findings;
    if (!store.get("reader", null) || !readerUsable(S.reader)) S.reader = recommendedReader(); // no choice made yet, or not usable
    renderReaders();
    renderChips();
    renderPrivacy();
    renderOpen();
    if (Object.values(S.status.readers).some((x) => x.status === "loading")) setTimeout(loadStatus, 3000);
  } catch (err) {
    toast(`Cannot reach the local server: ${err.message}`, "error");
    setTimeout(loadStatus, 5000);
  }
}

async function init() {
  wire();
  applyI18n();
  renderVoices();
  await loadStatus();
  try {
    const res = await fetch("/api/scripts");
    S.scripts = (await res.json()).scripts;
    const sel = $("script-select");
    sel.replaceChildren(...S.scripts.map((s) => h("option", { value: s.id, text: s.title })));
    renderScript();
  } catch (err) {
    toast(`Could not load scripts: ${err.message}`, "error");
  }
  checkOnDevice();
  renderPrivacy();
  if (!SR) toast(t("mic_unsupported"), "error");
}

init();
