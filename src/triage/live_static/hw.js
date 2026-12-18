// Health-worker call screen (webapp_spec.md). Presents /api/score; decides nothing.
// The call lives in memory only: nothing is saved, and "Clear call" wipes it.
import { Scheduler, editTurn, encodeWav, friendlyError, questionFor, toRequestTurns } from "./core.js";
import { makeT } from "./hw-text.js";
import {
  READER, acceptReply, because, describeOverride, groupFindings, lookOf, nameOf, nextAsk, numberText, ruleRef,
  statesOf, summaryText, urgencyRose,
} from "./hw-core.js";

const S = {
  lang: "en", status: undefined, scripts: [] /* status: undefined = loading, null = unreachable */, view: "start", consent: false, start: 0,
  turns: [], speaker: "CG", editing: null,
  seq: 0, shownSeq: null, result: null, prevUrgency: null, rose: false, busy: false, error: null, retry: null,
  mic: null, sttBusy: false,
};
const t = makeT(() => S.lang);
const $ = (id) => document.getElementById(id);
const byId = (id) => S.status?.findings.find((f) => f.id === id);
const label = (id) => { const f = byId(id); return f ? (S.lang === "bn" && f.label_bn) || f.en : id; };
const limits = () => S.status?.limits ?? { max_turns: 200, max_text: 2000 };
const jev = () => S.status?.readers?.[READER] ?? { status: "unavailable", detail: "" };
const micReady = () => S.status?.stt?.["local-conformer"] === "ready";

/** Element helper: h("p", {class: "x", text: "y"}, child...). Text only, never HTML. */
function h(tag, attrs = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === "text") el.textContent = v;
    else if (k === "on") Object.entries(v).forEach(([ev, fn]) => el.addEventListener(ev, fn));
    else el.setAttribute(k, v === true ? "" : v);
  }
  el.append(...kids.flat().filter((x) => x != null && x !== false));
  return el;
}

// ------------------------------------------------------------------ views

function applyText() {
  document.documentElement.lang = S.lang;
  document.querySelectorAll("[data-t]").forEach((el) => { el.textContent = t(el.dataset.t); });
  document.querySelectorAll("[data-t-ph]").forEach((el) => { el.placeholder = t(el.dataset.tPh); });
  $("lang").textContent = t("lang_other");
  $("lang").lang = S.lang === "en" ? "bn" : "en";
}

function render() {
  applyText();
  for (const v of ["start", "call", "summary"]) $(`view-${v}`).hidden = S.view !== v;
  if (S.view === "start") renderStart();
  if (S.view === "call") { renderTurns(); renderSay(); renderResult(); }
  if (S.view === "summary") $("summary-text").textContent = summaryText({ result: S.result, findings: S.status?.findings ?? [], t, label });
}

function renderStart() {
  const items = [];
  if (S.status === undefined) items.push(h("li", { class: "hint", text: t("checking") }));
  else if (!S.status) items.push(h("li", { class: "bad", text: t("server_down") }));
  else {
    const r = jev();
    items.push(r.status === "ready"
      ? h("li", { class: "ok", text: `✓ ${t("model_ready")} (${r.detail})` })
      : h("li", { class: "bad", text: `✕ ${t("model_not_ready")}: ${r.detail}` }));
    items.push(micReady() ? h("li", { class: "ok", text: `✓ ${t("speech_ready")}` })
      : h("li", { class: "warn", text: `! ${t("speech_off")} (${S.status.stt?.["local-conformer"] ?? "–"})` }));
    if (!S.status.decisions?.available) items.push(h("li", { class: "bad", text: `✕ ${t("decisions_off")}: ${S.status.decisions?.reason}` }));
  }
  $("status").replaceChildren(...items);
  $("consent").checked = S.consent;
  $("start").disabled = !S.consent || !S.status;
  $("demo").replaceChildren(...S.scripts.map((s, i) => h("option", { value: i, text: s.title })));
  $("demo-load").disabled = !S.consent || !S.scripts.length;
}

function renderTurns() {
  if (!S.turns.length) { $("turns").replaceChildren(h("li", { class: "hint", text: t("empty_call") })); return; }
  $("turns").replaceChildren(...S.turns.map((x, i) => (S.editing === i ? editRow(x, i) : h("li", { class: `turn ${x.speaker}` },
    h("span", { class: "who", text: t(`sp_${x.speaker}`) }),
    h("span", { class: "said", lang: "bn", text: x.text }),
    h("span", { class: "acts" },
      h("button", { type: "button", class: "ghost small", text: t("edit"), "aria-label": `${t("edit")} ${i + 1}`, on: { click: () => { S.editing = i; renderTurns(); $(`edit-${i}`)?.focus(); } } }),
      h("button", { type: "button", class: "ghost small", text: t("delete"), "aria-label": `${t("delete")} ${i + 1}`, on: { click: () => removeTurn(i) } }))))));
}

/** Re-rendering replaces the focused button, so focus goes back to turn i's button (1 = Edit, 2 = Delete). */
function focusAct(i, which) { document.querySelector(`#turns li:nth-child(${i + 1}) .acts button:nth-child(${which})`)?.focus(); }

function editRow(x, i) {
  const sel = h("select", { "aria-label": t("who") }, ["HW", "CG"].map((s) => h("option", { value: s, selected: s === x.speaker, text: t(`sp_${s}`) })));
  const input = h("input", { id: `edit-${i}`, type: "text", lang: "bn", maxlength: limits().max_text, "aria-label": t("edit") });
  input.value = x.text;
  const save = () => {
    const next = editTurn(S.turns, i, { text: input.value, speaker: sel.value });
    if (!next) return;
    S.turns = next; S.editing = null; renderTurns(); focusAct(i, 1); rescore();
  };
  const cancel = () => { S.editing = null; renderTurns(); focusAct(i, 1); };
  input.addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); save(); } if (e.key === "Escape") cancel(); });
  return h("li", { class: "turn editing" }, sel, input,
    h("button", { type: "button", class: "small primary", text: t("save"), on: { click: save } }),
    h("button", { type: "button", class: "small ghost", text: t("cancel"), on: { click: cancel } }));
}

function renderSay() {
  document.querySelectorAll('input[name="speaker"]').forEach((r) => { r.checked = r.value === S.speaker; });
  $("text").maxLength = limits().max_text;
  const mic = $("mic");
  mic.hidden = !micReady();
  mic.textContent = S.sttBusy ? t("transcribing") : S.mic ? `■ ${t("mic_stop")}` : `● ${t("mic_start")}`;
  mic.disabled = S.sttBusy;
  mic.setAttribute("aria-pressed", String(!!S.mic));
  mic.classList.toggle("recording", !!S.mic);
  $("mic-note").textContent = micReady() ? t("mic_key") : `${t("speech_off")}.`;
}

function renderResult() {
  const r = jev();
  $("busy").textContent = S.busy ? t("reading") : "";
  const err = r.status !== "ready" ? `${t("model_not_ready")}: ${r.detail}` : S.error;
  $("error").hidden = !err;
  $("error").replaceChildren(...(err ? [h("span", { text: err })] : []),
    ...(S.error ? [h("button", { type: "button", class: "small", text: t("retry"), on: { click: rescore } })] : []));

  const d = S.result?.decision;
  if (!d) {
    setLive([h("p", { class: "hint", text: t("first_cg") })], "none");
    $("why").replaceChildren(); $("ask").replaceChildren(); $("timeline").replaceChildren();
  } else if (!d.available) {
    setLive([h("p", { class: "big none", text: t("no_decision") }), h("p", { text: d.reason })], `na:${d.reason}`);
    $("why").replaceChildren(); $("ask").replaceChildren(); $("timeline").replaceChildren();
  } else renderDecision(d);
  renderFindings();
}

/** The announced region changes only when isolate or urgency change, so screen readers say it once. */
function setLive(nodes, key) {
  key = `${S.lang}:${key}`;
  if ($("live").dataset.key === key) return;
  $("live").dataset.key = key;
  $("live").replaceChildren(...nodes);
}

function renderDecision(d) {
  setLive([
    h("div", { class: "decision" }, h("span", { class: "q", text: t("isolate_q") }),
      h("span", { class: `big ${d.isolate ? "iso-yes" : "iso-no"}`, text: d.isolate ? `⚠ ${t("yes")}` : t("no") })),
    h("div", { class: "decision" }, h("span", { class: "q", text: t("urgency") }),
      h("span", { class: `big lvl ${d.urgency}`, text: t(d.urgency) }),
      S.rose ? h("span", { class: "rose", text: `▲ ${t("rose")}` }) : null),
  ], `${d.isolate}:${d.urgency}:${S.rose}`);

  const why = (which) => {
    const b = because(d, which);
    if (b.kind === "rules") return b.rules.map(ruleDetails);
    if (b.kind === "overrides") return b.items.map((o) => h("p", { class: "override", text: describeOverride(o, t, label) }));
    if (b.kind === "uncertain") return h("p", { text: `${t("why_uncertain")}: ${b.items.map((x) => nameOf(x, t, label)).join(", ")}` });
    return h("p", { class: b.kind === "home" ? "home" : "hint", text: t(b.kind === "home" ? "home_not_safe" : "why_none") });
  };
  const others = (d.overrides ?? []).map((o) => describeOverride(o, t, label));
  $("why").replaceChildren(
    h("h3", { text: `${t("isolate_q")} · ${t("because")}` }), h("div", {}, why("isolate")),
    h("h3", { text: `${t("urgency")} · ${t("because")}` }), h("div", {}, why("urgency")),
    ...(others.length ? [h("div", { class: "checks" }, h("h3", { text: t("safety_checks") }), h("ul", {}, others.map((o) => h("li", { text: o }))))] : []));

  const ask = nextAsk(d, S.status.findings.map((f) => f.id));
  if (ask.fid) {
    const q = questionFor(byId(ask.fid));
    $("ask").replaceChildren(h("h3", { text: t("ask_next") }),
      h("p", { class: "question", lang: "bn", text: q }),
      h("p", { class: "hint", text: `${label(ask.fid)} · ${d.next_question_reason ?? ""}` }),
      h("button", { type: "button", class: "primary", text: t("asked_it"), on: { click: () => addTurn("HW", q) } }));
  } else $("ask").replaceChildren(h("h3", { text: t("ask_next") }), h("p", { class: "hint", text: ask.reason }));

  $("timeline").replaceChildren(h("h3", { text: t("timeline") }), h("ol", { class: "timeline" }, (d.timeline ?? []).map((x) =>
    h("li", { class: `lvl ${x.urgency}`, title: t(x.urgency) }, `${t("turn")} ${x.turn + 1}: ${t(x.urgency)}${x.isolate ? ` · ${t("isolate_short")}` : ""}`))));
}

function ruleDetails(rule) {
  const s = rule.source ?? {};
  return h("details", { class: "rule" }, h("summary", { text: ruleRef(rule) }),
    s.quote ? h("blockquote", { lang: "en", text: s.quote }) : null,
    h("p", { class: "hint", text: [s.publisher, s.document, s.edition, s.printed_page != null && `${t("printed_page")} ${s.printed_page}`,
      s.pdf_page != null && `${t("pdf_page")} ${s.pdf_page}`].filter(Boolean).join(" · ") }));
}

function renderFindings() {
  const states = statesOf(S.result);
  const readings = S.result?.readings ?? {};
  const evidence = S.result?.evidence ?? {};
  $("findings").replaceChildren(...groupFindings(S.status?.findings ?? []).map(([g, items]) => h("section", { class: "group" },
    h("h3", { text: t(`g_${g}`) }),
    h("ul", { class: "chips" }, items.map((f) => {
      const look = lookOf(states[f.id]);
      const p = readings[f.id];
      const said = (evidence[f.id] ?? []).map((e) => `${t("said")}: “${e.said}”, ${t("turn")} ${e.turn + 1}`);
      return h("li", { class: `chip ${look.cls}`, title: p ? `${t("st_present")} ${p.present} · ${t("st_absent")} ${p.absent} · ${t("st_not_discussed")} ${p.not_discussed}` : null },
        h("span", { class: "icon", "aria-hidden": "true", text: look.icon }),
        h("span", { class: "name", text: label(f.id) }),
        h("span", { class: "st", text: t(look.key) }),
        said.length ? h("small", { class: "said", lang: "bn", text: said.join(" · ") }) : null);
    })))));
  const nums = (S.status?.findings ?? []).filter((f) => f.answer_type !== "choice3").flatMap((f) => {
    const q = S.result?.quantities?.[f.id];
    const v = numberText(q, t);
    return [h("dt", { text: label(f.id) }), h("dd", { class: v && q.span ? "" : "hint" }, v ?? t("not_read"),
      q?.span ? h("small", { lang: "bn", text: ` (“${q.span}”)` }) : null)];
  });
  $("numbers").replaceChildren(...nums);
}

// ------------------------------------------------------------------ call actions

function addTurn(speaker, text) {
  const clean = String(text).replace(/\s+/gu, " ").trim();
  if (!clean) return false;
  if (S.turns.length >= limits().max_turns) { S.error = t("max_turns"); renderResult(); return false; }
  S.turns = [...S.turns, { speaker, text: clean.slice(0, limits().max_text), t: Math.round((performance.now() - S.start) / 100) / 10 }];
  S.speaker = speaker === "HW" ? "CG" : "HW"; // calls alternate; the toggle stays one click away
  renderTurns(); renderSay();
  if (speaker === "CG") rescore();
  return true;
}

function removeTurn(i) {
  S.turns = S.turns.filter((_, j) => j !== i);
  S.editing = null;
  renderTurns();
  $("text").focus(); // the deleted row's buttons are gone
  if (S.turns.some((x) => x.speaker === "CG")) rescore();
  else { scheduler.reset(); S.result = null; S.busy = false; renderResult(); }
}

function clearCall() {
  scheduler.reset();
  Object.assign(S, { turns: [], editing: null, result: null, shownSeq: null, prevUrgency: null, rose: false, busy: false, error: null });
  S.view = "start";
  render();
}

// ------------------------------------------------------------------ scoring

const sleep = (ms) => new Promise((r) => { setTimeout(r, ms); });

async function postJson(url, body) {
  const res = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const data = await res.json().catch(() => ({}));
  return { res, data };
}

async function runScore(input) {
  const body = { reader: READER, turns: input.turns, window: null, no_patient_data: true, seq: input.seq };
  let { res, data } = await postJson("/api/score", body);
  if (res.status === 429) { // wait as told, then retry once
    await sleep((Number(res.headers.get("Retry-After")) || 1) * 1000);
    ({ res, data } = await postJson("/api/score", body));
  }
  if (!res.ok) throw new Error([data.error || `HTTP ${res.status}`, ...(data.details ?? [])].join(": "));
  return data;
}

const scheduler = new Scheduler(runScore, (r) => {
  S.busy = scheduler.pending !== null;
  S.error = null;
  if (acceptReply(S.shownSeq, r.seq)) {
    S.shownSeq = r.seq;
    const u = r.decision?.available ? r.decision.urgency : null;
    S.rose = urgencyRose(S.prevUrgency, u);
    if (u) S.prevUrgency = u;
    S.result = r;
  }
  renderResult();
}, async (err) => {
  S.busy = scheduler.pending !== null;
  S.error = `${t("err_reading")} ${friendlyError(err.message)}`;
  if (/key was rejected|HTTP 40[13]/u.test(err.message)) await loadStatus(); // the reader card now says why
  renderResult();
});

function rescore() {
  if (!S.consent || jev().status !== "ready" || !S.turns.some((x) => x.speaker === "CG")) { renderResult(); return; }
  S.busy = true;
  S.error = null;
  S.seq += 1;
  scheduler.request({ turns: toRequestTurns(S.turns), seq: S.seq });
  renderResult();
}

// ------------------------------------------------------------------ microphone (offline recogniser only)

const RATE = 16000;
const MAX_MS = 25000; // one utterance; the server takes up to 10 MB of WAV

async function micStart() {
  if (!S.consent || !micReady() || S.mic || S.sttBusy) return;
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1 } });
    const ctx = new AudioContext({ sampleRate: RATE });
    await ctx.audioWorklet.addModule("/static/capture-worklet.js");
    const node = new AudioWorkletNode(ctx, "capture");
    const blocks = [];
    node.port.onmessage = (e) => blocks.push(e.data);
    ctx.createMediaStreamSource(stream).connect(node);
    S.mic = { stream, ctx, blocks, timer: setTimeout(micStop, MAX_MS) };
  } catch (err) {
    S.error = friendlyError(`Could not open the microphone: ${err.message}`);
    renderResult();
  }
  renderSay();
}

async function micStop() {
  const m = S.mic;
  if (!m) return;
  S.mic = null;
  clearTimeout(m.timer);
  m.stream.getTracks().forEach((x) => x.stop());
  m.ctx.close().catch(() => {});
  if (m.blocks.length * 128 < RATE * 0.3) { renderSay(); return; } // a click, not an utterance
  S.sttBusy = true;
  renderSay();
  try {
    const res = await fetch("/api/stt?engine=local-conformer", {
      method: "POST", headers: { "Content-Type": "audio/wav", "X-No-Patient-Data": "true" }, body: encodeWav(m.blocks, RATE),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    const first = data.results?.[0] ?? {};
    if (first.error) throw new Error(first.error);
    const box = $("text"); // the text is checked and corrected before it joins the call
    box.value = [box.value, first.text ?? ""].join(" ").trim();
    box.focus();
  } catch (err) {
    S.error = friendlyError(err.message);
    renderResult();
  } finally {
    S.sttBusy = false;
    renderSay();
  }
}

const micToggle = () => (S.mic ? micStop() : micStart());

// ------------------------------------------------------------------ start-up

async function loadStatus() {
  try {
    const res = await fetch("/api/status");
    S.status = res.ok ? await res.json() : null;
  } catch {
    S.status = null;
  }
}

function wire() {
  $("lang").addEventListener("click", () => { S.lang = S.lang === "en" ? "bn" : "en"; render(); });
  $("consent").addEventListener("change", (e) => { S.consent = e.target.checked; renderStart(); });
  $("start").addEventListener("click", () => {
    if (!S.consent) return;
    S.view = "call"; S.start = performance.now();
    render(); $("text").focus();
  });
  $("demo-load").addEventListener("click", () => {
    const s = S.scripts[Number($("demo").value)];
    if (!S.consent || !s) return;
    S.turns = s.lines.map((x) => ({ speaker: x.speaker, text: x.text, t: null }));
    S.view = "call"; S.start = performance.now();
    render(); rescore();
  });
  $("say").addEventListener("submit", (e) => {
    e.preventDefault(); // the page's CSP has form-action 'none'
    if (addTurn(S.speaker, $("text").value)) $("text").value = "";
  });
  document.querySelectorAll('input[name="speaker"]').forEach((r) => r.addEventListener("change", () => { S.speaker = r.value; }));
  $("mic").addEventListener("click", micToggle);
  document.addEventListener("keydown", (e) => {
    if (e.key === "F2" && S.view === "call" && micReady()) { e.preventDefault(); micToggle(); }
  });
  $("end").addEventListener("click", () => { if (S.mic) micStop(); S.view = "summary"; render(); $("copy").focus(); });
  $("back").addEventListener("click", () => { S.view = "call"; render(); $("text").focus(); }); // the summary, with focus, is hidden
  $("copy").addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText($("summary-text").textContent);
      $("copied").textContent = t("copied");
    } catch (err) {
      $("copied").textContent = err.message;
    }
  });
  $("clear").addEventListener("click", () => { if (window.confirm(t("clear_confirm"))) { clearCall(); $("consent").focus(); } });
}

async function main() {
  wire();
  render();
  await loadStatus();
  try {
    const res = await fetch("/api/scripts");
    if (res.ok) S.scripts = (await res.json()).scripts;
  } catch { /* demo calls are optional */ }
  render();
}

main();
