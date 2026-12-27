// Pure logic for the health-worker page (web/, built to live_static/hw/) (no DOM, no network). Tested with: node --test tests/js
// The page never decides: everything here only presents what /api/score returned.
import { argmax } from "./core.js";

export const READER = "jev"; // the one reader health workers see (build plan B3); others stay on /lab
export const LEVELS = ["HOME_CARE_CALLBACK", "FACILITY_24H", "GO_NOW"]; // low to high

// Server errors can name providers, keys or .env; these room/call messages are the only ones safe to show as is.
const SAFE_ERROR = /no such room|not a member of this room|role in this room is taken|too many open rooms|this call is too long|no such demo call/u;

/** A server or browser error -> a text key (or a safe message) that never names how the system is built. */
export function publicError(message) {
  const m = String(message);
  if (/Failed to fetch|NetworkError|Lost connection|Cannot reach the local server/iu.test(m)) return "server_down";
  if (SAFE_ERROR.test(m)) return SAFE_ERROR.exec(m)[0];
  if (/quota|spending cap/iu.test(m)) return "err_today_limit";
  if (/rate limit|too many|HTTP 429/iu.test(m)) return "err_busy";
  if (/microphone|NotAllowedError|Permission denied/iu.test(m)) return "err_mic";
  if (/cannot reach|timed out|slower than/iu.test(m)) return "err_offline";
  return "err_not_ready";
}
// webapp_spec 4.3. Not sourced yet: the danger-sign list is a placeholder in configs/findings.yaml.
export const DANGER = ["convulsions", "lethargic_or_unconscious", "unable_to_drink_or_breastfeed",
  "vomits_everything", "chest_indrawing", "bleeding", "cold_hands_feet"];
export const MEASLES = ["fever", "rash", "cough", "runny_nose", "red_eyes", "measles_contact"];

/** Each state has its own shape and text, never colour alone; "not discussed" never looks like "absent". */
const LOOK = {
  present: { cls: "present", icon: "✓", key: "st_present" },
  absent: { cls: "absent", icon: "✕", key: "st_absent" },
  not_discussed: { cls: "unknown", icon: "?", key: "st_not_discussed" },
};
export const lookOf = (state) => LOOK[state] ?? LOOK.not_discussed;

/** The 23 three-state findings in display groups: danger signs, measles signs, the rest. */
export function groupFindings(findings) {
  const choice = findings.filter((f) => f.answer_type === "choice3");
  const pick = (ids) => ids.map((id) => choice.find((f) => f.id === id)).filter(Boolean);
  const rest = choice.filter((f) => !DANGER.includes(f.id) && !MEASLES.includes(f.id));
  return [["danger", pick(DANGER)], ["measles", pick(MEASLES)], ["other", rest]];
}

/** Committed states from the decision; when decisions are unavailable, the most likely reading. */
export function statesOf(result) {
  if (result?.decision?.available) return result.decision.findings;
  return Object.fromEntries(Object.entries(result?.readings ?? {}).map(([id, p]) => [id, argmax(p)]));
}

/** Replies can arrive out of order: keep only one at least as new as the one on screen. */
export const acceptReply = (shownSeq, replySeq) => shownSeq == null || replySeq >= shownSeq;

export const urgencyRose = (prev, cur) => prev != null && LEVELS.indexOf(cur) > LEVELS.indexOf(prev);

/** The decision to show, or undefined while no symptom has been talked about: a greeting is no ground for any level. */
export const verdict = (d) => (d?.heard === false ? undefined : d);

/** The level to show for a decision or a timeline entry: "UNSURE" while only doubt about one sign says GO_NOW. */
export const levelOf = (d) => (d.unsure_about ? "UNSURE" : d.urgency);

/** What the screen shows after a score reply: an older reply than the one shown changes nothing. */
export function applyReply(prev, reply) {
  if (!acceptReply(prev.shownSeq, reply.seq)) return prev;
  const d = verdict(reply.decision);
  const u = d?.available && !d.unsure_about ? d.urgency : null; // "not sure yet" is neither a rise nor a fall
  return { shownSeq: reply.seq, result: reply, rose: urgencyRose(prev.prevUrgency, u), prevUrgency: u ?? prev.prevUrgency };
}

const ORDER = { present: 0, absent: 1, not_discussed: 2 };
/** Present first, then absent, then not discussed; ties keep their order. */
export const sortByState = (items, states) => [...items].sort((a, b) => (ORDER[states[a.id]] ?? 2) - (ORDER[states[b.id]] ?? 2));

/** One word for the header from /api/status: checking | down | not_ready | no_mic | ready. */
export function readiness(status) {
  if (status === undefined) return "checking";
  if (!status) return "down";
  if (status.readers?.[READER]?.status !== "ready" || !status.decisions?.available) return "not_ready";
  return status.stt_auto?.active ? "ready" : "no_mic";
}

/**
 * Why a decision is what it is, from the server's fired rules (build plan B1):
 * {kind: "rules", rules} | {kind: "overrides", items} | {kind: "uncertain" | "unsure", items} | {kind: "home"} | {kind: "none"}.
 */
export function because(d, which) {
  const fired = d.fired ?? [];
  if (which === "isolate") {
    if (!d.isolate) return { kind: "none" }; // the engine decides from probabilities: never "No, because ISO-…"
    const rules = fired.filter((r) => r.then == null);
    if (rules.length) return { kind: "rules", rules };
    const items = (d.overrides ?? []).filter((o) => !o.startsWith("go_now:"));
    return items.length ? { kind: "overrides", items } : { kind: "uncertain", items: topVoi(d) };
  }
  if (d.unsure_about) return { kind: "unsure", items: [d.unsure_about] };
  const rules = fired.filter((r) => r.then === d.urgency);
  if (rules.length) return { kind: "rules", rules };
  if (d.urgency === "HOME_CARE_CALLBACK") return { kind: "home" };
  const items = (d.overrides ?? []).filter((o) => o.startsWith("go_now:"));
  return items.length ? { kind: "overrides", items } : { kind: "uncertain", items: d.doubts ?? [] };
}

// isolate also counts what nobody mentioned, so the open questions are its reason
const topVoi = (d) => (d.voi ?? []).slice(0, 3).map((x) => x.finding);

/** "URG-PH-1 · National Guideline for the Management of Measles 2026, p. 24" */
export function ruleRef(rule) {
  const s = rule.source;
  if (!s?.document) return `${rule.id} · no source`;
  return `${rule.id} · ${s.document} ${s.edition ?? ""}, p. ${s.printed_page ?? "?"}`.replace(" ,", ",");
}

/** A safety-check override in words. t: text lookup; label: finding id -> name. */
export function describeOverride(o, t, label) {
  if (o.startsWith("go_now:")) return t("ov_go_now").replace("{x}", label(o.slice(7)));
  if (o === "rash_absence_uninformative") return t("ov_rash_absent");
  return o;
}

/** A finding id or a question group ("group:danger_signs") in words. */
export const nameOf = (id, t, label) => (String(id).startsWith("group:") ? t(id) : label(id));

/** What to ask next: {fid} for a finding to ask about, else {reason}. */
export function nextAsk(d, findingIds) {
  if (d.next_question_members?.length) return { fid: d.next_question_members[0] };
  if (d.next_question && findingIds.includes(d.next_question)) return { fid: d.next_question };
  return { reason: d.next_question_reason ?? "" };
}

/** A number for display: null = not read (key missing), else "not stated" or the value and unit. */
export function numberText(q, t) {
  if (!q) return null;
  if (q.span == null || q.value == null) return t("not_stated");
  const v = Math.round(q.value * 10) / 10;
  return `${v} ${t(`unit_${q.unit}`)}`;
}

/** The end-of-call summary as plain text, for "Copy as text". */
export function summaryText({ result, findings, t, label }) {
  const d = verdict(result?.decision) ?? {};
  const states = statesOf(result);
  const choice = findings.filter((f) => f.answer_type === "choice3");
  const names = (st) => choice.filter((f) => states[f.id] === st).map((f) => label(f.id)).join(", ") || "–";
  const why = (which) => {
    const b = because(d, which);
    if (b.kind === "rules") return b.rules.map(ruleRef).join("; ");
    if (b.kind === "overrides") return b.items.map((o) => describeOverride(o, t, label)).join("; ");
    if (b.kind === "uncertain" || b.kind === "unsure") return `${t(`why_${b.kind}`)}: ${b.items.map((x) => nameOf(x, t, label)).join(", ")}`;
    return t(b.kind === "home" ? "home_not_safe" : "why_none");
  };
  const lines = [t("summary_title"), t("research_line"), ""];
  if (d.available) {
    lines.push(`${t("isolate")}: ${t(d.isolate ? "yes" : "no")} (${why("isolate")})`);
    lines.push(`${t("urgency")}: ${t(levelOf(d))} (${why("urgency")})`);
  } else {
    lines.push(`${t("no_decision")}: ${d.reason ?? "–"}`);
  }
  lines.push(`${t("st_present")}: ${names("present")}`, `${t("st_absent")}: ${names("absent")}`);
  for (const f of findings.filter((x) => x.answer_type !== "choice3")) {
    const q = numberText(result?.quantities?.[f.id], t);
    if (q) lines.push(`${label(f.id)}: ${q}${result.quantities[f.id].span ? ` (“${result.quantities[f.id].span}”)` : ""}`);
  }
  const open = DANGER.filter((id) => (states[id] ?? "not_discussed") === "not_discussed").map(label);
  lines.push(`${t("danger_open")}: ${open.join(", ") || "–"}`);
  return lines.join("\n");
}

// ------------------------------------------------------------ real calls (webapp_spec.md 7.6, mode 1)

/** How many of a call's lines have started (edge "start") or been said in full (edge "end") by `time` seconds.
 *  Lines are in start order; a line with no end (older rows) counts from its start. */
export function linesAt(lines, time, edge = "start") {
  let n = 0;
  while (n < lines.length && (lines[n][edge] ?? lines[n].start) <= time) n += 1;
  return n;
}

/** The call's first n lines as turns: neighbouring lines of the same speaker become one turn. Given the audio's
 *  time, a line still being spoken shows only the words said so far, spread evenly over its start..end. */
export function turnsFromLines(lines, n, time = Infinity) {
  const out = [];
  for (const x of lines.slice(0, n)) {
    let text = x.text;
    if (time < x.end) { // no end (older rows): the whole line at once
      const w = text.trim().split(/\s+/u);
      text = w.slice(0, Math.max(1, Math.ceil((w.length * (time - x.start)) / (x.end - x.start)))).join(" ");
    }
    const last = out[out.length - 1];
    if (last && last.speaker === x.speaker) last.text = `${last.text} ${text}`;
    else out.push({ speaker: x.speaker, text, t: x.start });
  }
  return out;
}

/** The server's text for a turn added while the mic listened: it replaces the preview; a "…" placeholder with no
 *  text goes away. null when the turn is no longer in the call (edited, deleted, cleared): the person's version wins. */
export function settleTurns(turns, turn, said, max) {
  const i = turns.indexOf(turn);
  if (i < 0) return null;
  const clean = String(said).replace(/\s+/gu, " ").trim().slice(0, max);
  return !clean && turn.text === "…" ? turns.toSpliced(i, 1) : turns.with(i, { ...turn, text: clean || turn.text });
}

/** Whether moving from `from` to `to` finished lines needs a new reading: going back, or a caregiver line arrived. */
export const needsScore = (lines, from, to) => to < from || lines.slice(from, to).some((x) => x.speaker === "CG");

export const REGIONS = ["BD", "Kolkata"];
export const GROUPS = ["Dengue", "Measles", "Seasonal_Fever", "Other_Fever"]; // the dataset repo's own grouping

/** {region: {group: count}} for the library's filters, from /api/calls. */
export function groupCounts(calls) {
  const out = Object.fromEntries(REGIONS.map((r) => [r, Object.fromEntries(GROUPS.map((g) => [g, 0]))]));
  for (const c of calls) if (out[c.region]?.[c.category] != null) out[c.region][c.category] += 1;
  return out;
}

export const clock = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;

// ------------------------------------------------------------ two-person call (webapp_spec.md 7.6, mode 4)

/**
 * Cuts a live microphone into utterances at pauses. push(block) takes one 128-sample Float32 block (16 kHz) and
 * returns the blocks of a finished utterance, or null. The speech level is a multiple of a slowly learned noise
 * floor, so a quiet room and a noisy one both work.
 */
export class Cutter {
  constructor({ rate = 16000, block = 128, silenceMs = 800, minMs = 400, maxMs = 20000, preMs = 200, factor = 3, floor = 0.006 } = {}) {
    const n = (ms) => Math.round((ms / 1000) * rate / block);
    Object.assign(this, { silence: n(silenceMs), min: n(minMs), max: n(maxMs), pre: n(preMs), factor, floor });
    this.noise = floor;
    this.reset();
  }

  reset() { this.buf = []; this.voiced = 0; this.quiet = 0; this.talking = false; }

  push(block) {
    let sum = 0;
    for (const x of block) sum += x * x;
    const rms = Math.sqrt(sum / block.length);
    const loud = rms > Math.max(this.floor, this.noise * this.factor);
    if (!this.talking) {
      this.noise = 0.98 * this.noise + 0.02 * rms; // learn the room only while nobody speaks
      this.buf.push(block);
      if (this.buf.length > this.pre) this.buf.shift(); // keep a short lead-in before the first word
      if (loud) { this.talking = true; this.voiced = 1; this.quiet = 0; }
      return null;
    }
    this.buf.push(block);
    if (loud) { this.voiced += 1; this.quiet = 0; } else this.quiet += 1;
    if (this.quiet < this.silence && this.buf.length < this.max) return null;
    const out = this.voiced >= this.min ? this.buf : null;
    this.reset();
    return out;
  }
}
