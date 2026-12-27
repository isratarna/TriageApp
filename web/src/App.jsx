// Health-worker call screen (webapp_spec.md). Presents /api/score; decides nothing.
// The call lives in memory only: nothing is saved, and "Clear call" wipes it.
import { useEffect, useMemo, useRef, useState } from "react";
import { Scheduler, editTurn, encodeWav, restartDelay, sttError, toRequestTurns } from "@static/core.js";
import { READER, publicError, applyReply, linesAt, needsScore, readiness, settleTurns, summaryText, turnsFromLines } from "@static/hw-core.js";
import { makeT } from "@static/hw-text.js";
import { FileText, Headphones, Keyboard, Mic, Users } from "lucide-react";
import CallView from "./CallView.jsx";
import Library from "./Library.jsx";
import Summary from "./Summary.jsx";
import { RoomBar, RoomCall, RoomSetup } from "./Room.jsx";

const NO_SCORE = { shownSeq: null, result: null, rose: false, prevUrgency: null };
const RATE = 16000;
const MAX_TURN_S = 240; // one turn's audio; the server takes up to 10 MB of WAV (about 5 min at 16 kHz)
const sleep = (ms) => new Promise((r) => { setTimeout(r, ms); });

async function fetchStatus() {
  try {
    const res = await fetch("/api/status");
    return res.ok ? await res.json() : null;
  } catch {
    return null;
  }
}

async function postJson(url, body) {
  const res = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const data = await res.json().catch(() => ({}));
  return { res, data };
}

async function runScore(input) {
  const body = { reader: READER, turns: input.turns, window: null, seq: input.seq };
  let { res, data } = await postJson("/api/score", body);
  if (res.status === 429) { // wait as told, then retry once
    await sleep((Number(res.headers.get("Retry-After")) || 1) * 1000);
    ({ res, data } = await postJson("/api/score", body));
  }
  if (!res.ok) throw new Error([data.error || `HTTP ${res.status}`, ...(data.details ?? [])].join(": "));
  return data;
}

export default function App() {
  const [lang, setLang] = useState("en");
  const [status, setStatus] = useState(undefined); // undefined = loading, null = unreachable
  const [scripts, setScripts] = useState([]);
  const [view, setView] = useState("start");
  const [mode, setMode] = useState(null); // "type" | "speak" | "real"
  const [calls, setCalls] = useState([]); // the real-call library, best first (/api/calls)
  const [real, setReal] = useState(null); // the real call playing: {id, summary, lines, ...}
  const [room, setRoom] = useState(null); // two-person call: {code, token, role}
  const [roomState, setRoomState] = useState("waiting");
  const [roomBusy, setRoomBusy] = useState(0);
  const [muted, setMuted] = useState(false);
  const roomCall = useRef(null);
  const [turns, setTurns] = useState([]);
  const turnsNow = useRef(turns); // the call as it is now, for replies that arrive after a later render
  turnsNow.current = turns;
  const [speaker, setSpeaker] = useState("CG");
  const [editing, setEditing] = useState(null);
  const [text, setText] = useState("");
  const [score, setScore] = useState(NO_SCORE);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null); // {key?, msg?}
  const [recording, setRecording] = useState(false);
  const [sttBusy, setSttBusy] = useState(false);
  const [previewNote, setPreviewNote] = useState(""); // why the live words stopped, from the browser's recognizer
  const [copied, setCopied] = useState("");
  const start = useRef(0);
  const seq = useRef(0);
  const mic = useRef(null);
  const focusNext = useRef(null); // a selector to focus once the next render is on screen
  const saidLines = useRef(0); // real call: how many of its lines have been said in full

  const t = useMemo(() => makeT(() => lang), [lang]);
  const findings = status?.findings ?? [];
  const label = (id) => { const f = findings.find((x) => x.id === id); return f ? (lang === "bn" && f.label_bn) || f.en : id; };
  const limits = status?.limits ?? { max_turns: 200, max_text: 2000 };
  const jev = status?.readers?.[READER] ?? { status: "unavailable", detail: "" };
  const sttActive = status?.stt_auto?.active ?? null;
  const micOn = mode === "speak" && !!sttActive;
  const focus = (selector) => { focusNext.current = selector; };

  const scheduler = useRef(null);
  if (!scheduler.current) {
    const s = new Scheduler(runScore, (r) => {
      setBusy(s.pending !== null);
      setError(null);
      setScore((prev) => applyReply(prev, r));
    }, async (err) => {
      setBusy(s.pending !== null);
      setError({ key: "err_reading", why: publicError(err.message) });
      if (/key was rejected|HTTP 40[13]/u.test(err.message)) setStatus(await fetchStatus()); // the status menu now says why
    });
    scheduler.current = s;
  }

  useEffect(() => {
    (async () => {
      setStatus(await fetchStatus());
      try {
        const res = await fetch("/api/scripts");
        if (res.ok) setScripts((await res.json()).scripts);
      } catch { /* demo calls are optional */ }
      try {
        const res = await fetch("/api/calls");
        if (res.ok) setCalls((await res.json()).calls);
      } catch { /* the real-call library is optional */ }
    })();
  }, []);

  useEffect(() => { document.documentElement.lang = lang; }, [lang]);

  useEffect(() => {
    if (!focusNext.current) return;
    document.querySelector(focusNext.current)?.focus();
    focusNext.current = null;
  });

  // ------------------------------------------------------------ call actions

  function rescore(next) {
    if (!next.some((x) => x.speaker === "CG")) { scheduler.current.reset(); setScore(NO_SCORE); setBusy(false); return; } // nothing said: no result
    if (jev.status !== "ready") return;
    setBusy(true);
    setError(null);
    seq.current += 1;
    scheduler.current.request({ turns: toRequestTurns(next), seq: seq.current });
  }

  // The turn object itself is returned: the mic's late server text finds it by identity (settleTurn).
  function addTurn(who, said, score = true) {
    const clean = String(said).replace(/\s+/gu, " ").trim();
    if (!clean) return false;
    if (turnsNow.current.length >= limits.max_turns) { setError({ key: "max_turns" }); return false; }
    const turn = { speaker: who, text: clean.slice(0, limits.max_text), t: Math.round((performance.now() - start.current) / 100) / 10 };
    const next = [...turnsNow.current, turn];
    turnsNow.current = next;
    setTurns(next);
    setSpeaker(who === "HW" ? "CG" : "HW"); // calls alternate; the toggle stays one click away
    if (score && who === "CG") rescore(next);
    return turn;
  }

  // The server's text for a turn added while the mic was on replaces its preview, then the call is read.
  function settleTurn(turn, said) {
    const next = settleTurns(turnsNow.current, turn, said, limits.max_text);
    if (!next) return;
    turnsNow.current = next;
    setTurns(next);
    if (turn.speaker === "CG") rescore(next);
  }

  function saveEdit(i, said, who) {
    const next = editTurn(turns, i, { text: said, speaker: who });
    if (!next) return;
    setTurns(next);
    setEditing(null);
    focus(`#turn-${i} .edit`);
    rescore(next);
  }

  function cancelEdit(i) { setEditing(null); focus(`#turn-${i} .edit`); }

  function removeTurn(i) {
    const next = turns.filter((_, j) => j !== i);
    setTurns(next);
    setEditing(null);
    focus("#text"); // the deleted row's buttons are gone
    rescore(next);
  }

  function openCall(m, next = []) {
    setMode(m);
    setTurns(next);
    setView("call");
    start.current = performance.now();
    focus(m === "speak" ? "#mic" : "#text");
    rescore(next);
  }

  async function openReal(id) {
    try {
      const res = await fetch(`/api/calls/${encodeURIComponent(id)}`);
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      scheduler.current.reset();
      setScore(NO_SCORE); setBusy(false); setError(null);
      saidLines.current = 0;
      setReal(data);
      openCall("real", []);
      focus("#player");
    } catch (err) {
      setError({ key: publicError(err.message) });
    }
  }

  /** Real call: the audio's time decides which lines are on screen; a finished caregiver line or a seek back rescores. */
  function onTime(time) {
    setTurns(turnsFromLines(real.lines, linesAt(real.lines, time), time)); // words appear as they are said
    const n = linesAt(real.lines, time, "end"); // the reader gets a line once it has been said, never ahead of the audio
    const from = saidLines.current;
    if (n === from) return;
    saidLines.current = n;
    if (n < from) { scheduler.current.reset(); setScore(NO_SCORE); setBusy(false); } // that result belongs to a later moment
    if (needsScore(real.lines, from, n)) rescore(turnsFromLines(real.lines, n));
  }

  /** Two-person call: the room's shared turns replace ours; a new caregiver turn rescores (both laptops score the
   * same turns, and the second identical reading comes from the server's cache). */
  async function openRoom(joined) {
    scheduler.current.reset();
    setScore(NO_SCORE); setBusy(false); setError(null); setRoomState("waiting"); setRoomBusy(0); setMuted(false);
    setRoom(joined);
    openCall("room", []);
    focus("#room-mute");
    const call = new RoomCall(joined, {
      onTurns: (next) => { setTurns(next); if (next[next.length - 1]?.speaker === "CG") rescore(next); },
      onState: setRoomState, onBusy: setRoomBusy, onError: (why) => setError({ key: why }),
    });
    roomCall.current = call;
    try {
      await call.start();
    } catch (err) {
      setError({ key: publicError(err.message) });
    }
  }

  function leaveRoom() { roomCall.current?.stop(); roomCall.current = null; }

  function loadDemo(i) {
    const s = scripts[i];
    if (s) openCall("type", s.lines.map((x) => ({ speaker: x.speaker, text: x.text, t: null })));
  }

  // With the mic on, the last words become a turn first, so they make the summary.
  function endCall() { if (mic.current) { micCut(); micStop(false); } leaveRoom(); setView("summary"); setCopied(""); focus("#copy"); }

  function clearCall() { if (window.confirm(t("clear_confirm"))) resetCall(); }

  function goHome() {
    if ((view === "call" || view === "summary") && turns.length && !window.confirm(t("leave_confirm"))) return;
    if (mic.current) micStop(false);
    resetCall();
  }

  function resetCall() {
    scheduler.current.reset();
    setTurns([]); setEditing(null); setText(""); setScore(NO_SCORE); setBusy(false); setError(null);
    setReal(null);
    leaveRoom(); setRoom(null);
    setView("start");
    focus(".mode:not(:disabled)");
  }

  // ------------------------------------------------------------ microphone (Speak mode)
  // The mic stays on for the whole call: Add (micCut) makes a turn of what was said and keeps listening.
  // micStop touches only refs and setters, so the audio callback may call an old copy of it.

  async function micStart() {
    if (!micOn || mic.current || sttBusy) return;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1 } });
      const ctx = new AudioContext({ sampleRate: RATE });
      await ctx.audioWorklet.addModule("/static/capture-worklet.js");
      const node = new AudioWorkletNode(ctx, "capture");
      const blocks = [];
      const m = { stream, ctx, blocks, base: text, level: 0 };
      node.port.onmessage = (e) => {
        blocks.push(e.data);
        if (blocks.length * 128 >= RATE * MAX_TURN_S) micStop(); // no Add for 4 min: the turn goes to the box
        let s = 0;
        for (const x of e.data) s += x * x;
        // loudness 0..1 for the mic's ring: sqrt so quiet speech still shows; rises at once, falls over ~0.1 s
        m.level = Math.max(Math.min(1, Math.sqrt(Math.sqrt(s / e.data.length)) * 2.2), m.level * 0.9);
      };
      ctx.createMediaStreamSource(stream).connect(node);
      const draw = () => { // one style write per frame, not per 8 ms audio block
        document.getElementById("mic")?.style.setProperty("--lvl", m.level.toFixed(3));
        m.frame = requestAnimationFrame(draw);
      };
      draw();
      setPreviewNote("");
      m.rec = livePreview(m);
      mic.current = m;
      setRecording(true);
    } catch (err) {
      setError({ key: "err_mic" });
    }
  }

  // Words in the box while speaking: the browser's own recognizer (Chrome, Edge) gives a rough preview;
  // the server's engine replaces it at stop. Without one (Firefox) the box fills only at stop, as before.
  function livePreview(m) {
    const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SR) { setPreviewNote(t("live_none")); return null; }
    const rec = new SR();
    Object.assign(rec, { lang: "bn-BD", continuous: true, interimResults: true });
    let heard = "", now = "", fresh = false; // heard: earlier recognizer sessions; now: this session's words
    let failures = 0, dead = false;
    rec.cut = () => { heard = now = ""; fresh = true; rec.abort(); }; // after Add: the next turn starts empty
    rec.onresult = (e) => {
      failures = 0;
      setPreviewNote("");
      now = Array.from(e.results, (r) => r[0].transcript).join(" ");
      setText([m.base, heard, now].join(" ").replace(/\s+/gu, " ").trim());
    };
    // A preview only: when the recognizer fails, the server's text still comes at Add, and the hint says why.
    rec.onerror = (e) => {
      if (e.error === "no-speech" || e.error === "aborted") return; // silence, or our own cut after Add
      const x = sttError(e.error);
      failures += 1;
      dead = x.fatal;
      setPreviewNote(`${t("live_off")} (${e.error}): ${x.msg}`);
    };
    rec.onend = () => { // Chrome ends a session after a silence; keep listening until the mic stops
      if (mic.current !== m || dead) return;
      heard = fresh ? "" : [heard, now].join(" ").trim();
      now = "";
      fresh = false;
      setTimeout(() => { // after an error, wait longer each time instead of looping
        if (mic.current === m) try { rec.start(); } catch { /* already restarting */ }
      }, failures ? restartDelay(failures) : 0);
    };
    try { rec.start(); } catch (err) { setPreviewNote(`${t("live_off")}: ${err.message}`); return null; }
    return rec;
  }

  async function micStop(send = true) {
    const m = mic.current;
    if (!m) return;
    mic.current = null;
    setRecording(false);
    setPreviewNote("");
    cancelAnimationFrame(m.frame);
    document.getElementById("mic")?.style.removeProperty("--lvl");
    m.rec?.abort();
    m.stream.getTracks().forEach((x) => x.stop());
    m.ctx.close().catch(() => {});
    if (!send || m.blocks.length * 128 < RATE * 0.3) return; // leaving the call, or a click, not an utterance
    setSttBusy(true);
    try {
      const said = await serverText(m.blocks);
      setText([m.base, said].join(" ").trim()); // replaces the preview; checked and corrected before it joins the call
      focus("#text");
    } catch (err) {
      setError({ key: publicError(err.message) });
    } finally {
      setSttBusy(false);
    }
  }

  // Add while the mic is on: the box's words become this speaker's turn now, the speaker switches and the mic
  // keeps listening. That turn's audio goes to the server; its text replaces the preview when it comes.
  function micCut() {
    const m = mic.current, who = speaker;
    const blocks = m.blocks.splice(0);
    const enough = blocks.length * 128 >= RATE * 0.3; // less is a click, not an utterance
    m.base = "";
    setText("");
    m.rec?.cut();
    setSpeaker(who === "HW" ? "CG" : "HW");
    // The turn takes its place now, so late replies keep the call's order. "…" holds it when this browser
    // has no preview recognizer; it goes away if the server hears nothing.
    const turn = text.trim() || enough ? addTurn(who, text.trim() || "…", false) : null;
    if (!turn) return;
    if (!enough) { settleTurn(turn, ""); return; }
    serverText(blocks).then((said) => settleTurn(turn, said), (err) => {
      setError({ key: publicError(err.message) });
      settleTurn(turn, ""); // keeps the preview, which the person can still edit
    });
  }

  async function serverText(blocks) {
    const res = await fetch("/api/stt?engine=auto", {
      method: "POST", headers: { "Content-Type": "audio/wav" }, body: encodeWav(blocks, RATE),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    const first = data.results?.[0] ?? {};
    if (first.error) throw new Error(first.error);
    return first.text ?? "";
  }

  const micToggle = () => (mic.current ? micStop() : micStart());

  useEffect(() => {
    const onKey = (e) => {
      if (view !== "call") return;
      if (e.key === "F2" && micOn) { e.preventDefault(); micToggle(); }
      if (e.key === "F3" && mode !== "real" && mode !== "room") { e.preventDefault(); setSpeaker((s) => (s === "HW" ? "CG" : "HW")); }
      const typing = /^(INPUT|TEXTAREA|SELECT|BUTTON|AUDIO)$/u.test(e.target.tagName);
      if (e.key === " " && mode === "real" && !typing) { // space plays and pauses (spec 7.6)
        const a = document.getElementById("player");
        if (a) { e.preventDefault(); if (a.paused) a.play(); else a.pause(); }
      }
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  });

  // ------------------------------------------------------------ page

  const summary = view === "summary" ? summaryText({ result: score.result, findings, t, label }) : "";
  async function copySummary() {
    try {
      await navigator.clipboard.writeText(summary);
      setCopied(t("copied"));
    } catch (err) {
      setCopied(err.message);
    }
  }

  return (
    <>
      <a className="skip" href="#main">{t("skip")}</a>
      <Header t={t} lang={lang} status={status} jev={jev} sttActive={sttActive} onHome={goHome}
        onLang={() => setLang(lang === "en" ? "bn" : "en")} />
      <p className="research" role="note">{t("research_line")}</p>
      <main id="main" tabIndex={-1}>
        {view === "start" && (
          <StartView t={t} status={status} sttActive={sttActive} scripts={scripts} calls={calls}
            onMode={openCall} onDemo={loadDemo} onLibrary={() => { setView("library"); focus(".library input[name=region]:checked"); }}
            onRoom={() => { setView("room"); focus("#room-create"); }} />
        )}
        {view === "room" && (
          <RoomSetup t={t} lanUrl={status?.lan_url} onJoined={openRoom} onBack={() => { setView("start"); focus(".mode-room"); }} />
        )}
        {view === "library" && (
          <Library t={t} calls={calls} onPlay={openReal} onBack={() => { setView("start"); focus(".mode-real"); }} />
        )}
        {view === "call" && (
          <CallView
            t={t} label={label} findings={findings} limits={limits} mode={mode} ready={jev.status === "ready"}
            startedAt={start.current}
            turns={turns} editing={editing} speaker={speaker} text={text} score={score} busy={busy} error={error}
            micOn={micOn} recording={recording} sttBusy={sttBusy} real={mode === "real" ? real : null} onTime={onTime}
            roomBar={mode === "room" && room ? (
              <RoomBar t={t} room={room} state={roomState} busy={roomBusy} muted={muted} onAudio={() => roomCall.current?.attach()}
                onMute={() => { const m = !muted; setMuted(m); roomCall.current?.setMuted(m); }} />
            ) : null}
            micNote={mode !== "speak" ? "" : sttActive ? previewNote || t("mic_key") : `${t("speech_off")}.`}
            onText={setText} onSpeaker={setSpeaker} onEdit={(i) => { setEditing(i); focus(`#edit-${i}`); }}
            onSave={saveEdit} onCancel={cancelEdit} onDelete={removeTurn} onRetry={() => rescore(turns)}
            onAsked={(q) => addTurn("HW", q)} onSubmit={() => { if (mic.current) micCut(); else if (addTurn(speaker, text)) setText(""); }}
            onMic={micToggle} onEnd={endCall} onBack={goHome}
          />
        )}
        {view === "summary" && (
          <Summary t={t} label={label} findings={findings} score={score} turns={turns} copied={copied}
            canBack={mode !== "room"} onCopy={copySummary} onClear={clearCall}
            onBack={() => { setView("call"); focus(mode === "real" ? "#player" : "#text"); }} />
        )}
      </main>
    </>
  );
}

function Header({ t, lang, status, jev, sttActive, onHome, onLang }) {
  const state = readiness(status);
  const items = [];
  if (status === undefined) items.push(["hint", t("checking")]);
  else if (!status) items.push(["bad", t("server_down")]);
  else {
    items.push(jev.status === "ready" ? ["ok", `✓ ${t("model_ready")}`] : ["bad", `✕ ${t("model_not_ready")}`]);
    items.push(sttActive ? ["ok", `✓ ${t("speech_ready")}`] : ["warn", `! ${t("speech_off")}`]);
    if (!status.decisions?.available) items.push(["bad", `✕ ${t("decisions_off")}`]);
  }
  return (
    <header className="top">
      <button type="button" className="brand" onClick={onHome} aria-label={`${t("brand")}: ${t("go_home")}`}>
        <strong>{t("brand")}</strong> <span>{t("brand_sub")}</span>
      </button>
      <div className="top-right">
        <details className="status-menu">
          <summary>
            <span className={`dot ${state}`} aria-hidden="true" />{t(`rd_${state}`)}
            {state === "not_ready" && <small className="why">· {t("rd_why_decisions")}</small>}
          </summary>
          <ul>{items.map(([cls, msg]) => <li key={msg} className={cls}>{msg}</li>)}</ul>
        </details>
        <button type="button" className="outline" lang={lang === "en" ? "bn" : "en"} onClick={onLang}>{t("lang_other")}</button>
      </div>
    </header>
  );
}

function StartView({ t, status, sttActive, scripts, calls, onMode, onDemo, onLibrary, onRoom }) {
  const [demo, setDemo] = useState(0);
  const state = readiness(status);
  const noMic = status && !sttActive ? <small className="mode-off">{t("speech_off")}</small> : null;
  return (
    <section className="start">
      <h1>{t("mode_title")}</h1>
      {state === "down" && <p className="notice" role="alert">{t("server_down")}</p>}
      <h2 className="eyebrow">{t("sec_live")}</h2>
      <div className="modes">
        <button type="button" className="mode mode-type" disabled={!status} onClick={() => onMode("type")}>
          <span className="mode-icon" aria-hidden="true"><Keyboard /></span>
          <span className="arrow" aria-hidden="true">→</span>
          <span className="mode-name">{t("mode_type")}</span>
          <span>{t("mode_type_d")}</span>
        </button>
        <button type="button" className="mode mode-speak" disabled={!status || !sttActive} onClick={() => onMode("speak")}>
          <span className="mode-icon" aria-hidden="true"><Mic /></span>
          <span className="arrow" aria-hidden="true">→</span>
          <span className="mode-name">{t("mode_speak")}</span>
          <span>{t("mode_speak_d")}</span>
          {noMic}
        </button>
        <button type="button" className="mode mode-room" disabled={!status || !sttActive} onClick={onRoom}>
          <span className="mode-icon" aria-hidden="true"><Users /></span>
          <span className="arrow" aria-hidden="true">→</span>
          <span className="mode-name">{t("mode_room")}</span>
          <span>{t("mode_room_d")}</span>
          {noMic}
        </button>
      </div>
      <h2 className="eyebrow">{t("sec_practice")}</h2>
      <div className="modes practice">
        <button type="button" className="mode mode-real" disabled={!status || !calls.length} onClick={onLibrary}>
          <span className="mode-icon" aria-hidden="true"><Headphones /></span>
          <span className="arrow" aria-hidden="true">→</span>
          <span className="mode-name">{t("mode_real")}</span>
          <span>{t("mode_real_d")}</span>
          <small className={calls.length ? "" : "mode-off"}>{calls.length ? t("mode_real_n").replace("{n}", calls.length) : t("mode_real_off")}</small>
        </button>
        <div className="mode mode-demo">
          <span className="mode-icon" aria-hidden="true"><FileText /></span>
          <span className="mode-name">{t("demo_pick")}</span>
          <span>{t("demo_d")}</span>
          <label htmlFor="demo" className="sr-only">{t("demo_pick")}</label>
          <select id="demo" value={demo} onChange={(e) => setDemo(Number(e.target.value))}>
            {scripts.map((s, i) => <option key={s.title} value={i}>{s.title}</option>)}
          </select>
          <button type="button" className="primary" disabled={!scripts.length || !status} onClick={() => onDemo(demo)}>{t("demo_call")}</button>
        </div>
      </div>
    </section>
  );
}
