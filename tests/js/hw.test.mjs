// Health-worker page logic (web/). Run: node --test tests/js
import assert from "node:assert/strict";
import test from "node:test";

import {
  acceptReply, applyReply, publicError, because, describeOverride, groupFindings, lookOf, nextAsk, numberText, readiness, ruleRef, sortByState, statesOf, summaryText, urgencyRose, verdict, levelOf,
} from "../../src/triage/live_static/hw-core.js";

const t = (k) => k; // text key as its own text
const label = (id) => id;
const SRC = (page) => ({ publisher: "DGHS Bangladesh", document: "Measles guideline", edition: "2026", printed_page: page, quote: "q" });
const ISO1 = { id: "ISO-PH-1", then: null, source: SRC(12) };
const URG13 = { id: "URG-PH-13", then: "GO_NOW", source: SRC(20) };
const URG15 = { id: "URG-PH-15", then: "FACILITY_24H", source: SRC(8) };

test("each state looks different, with a text label; unknown states never look absent", () => {
  const looks = ["present", "absent", "not_discussed"].map(lookOf);
  assert.equal(new Set(looks.map((x) => x.cls)).size, 3);
  assert.equal(new Set(looks.map((x) => x.icon)).size, 3);
  assert.ok(looks.every((x) => x.key));
  assert.equal(lookOf(undefined).cls, "unknown");
});

test("danger signs first, then measles signs, then the rest; numbers left out", () => {
  const f = (id, answer_type = "choice3") => ({ id, answer_type });
  const groups = groupFindings([f("fever"), f("diarrhoea"), f("age", "quantity"), f("bleeding"), f("convulsions")]);
  assert.deepEqual(groups.map(([g, items]) => [g, items.map((x) => x.id)]),
    [["danger", ["convulsions", "bleeding"]], ["measles", ["fever"]], ["other", ["diarrhoea"]]]);
});

test("a reply older than the one on screen is ignored", () => {
  assert.ok(acceptReply(null, 1));
  assert.ok(acceptReply(3, 4));
  assert.ok(!acceptReply(5, 4));
});

test("chips use committed states; without decisions, the most likely reading", () => {
  assert.deepEqual(statesOf({ decision: { available: true, findings: { fever: "absent" } }, readings: {} }), { fever: "absent" });
  const r = { decision: { available: false }, readings: { fever: { present: 0.2, absent: 0.1, not_discussed: 0.7 } } };
  assert.deepEqual(statesOf(r), { fever: "not_discussed" });
});

test("because: fired rules, filtered by the shown urgency", () => {
  const d = { isolate: true, urgency: "GO_NOW", fired: [ISO1, URG13, URG15], overrides: [] };
  assert.deepEqual(because(d, "isolate"), { kind: "rules", rules: [ISO1] });
  assert.deepEqual(because(d, "urgency"), { kind: "rules", rules: [URG13] });
  assert.deepEqual(because({ ...d, isolate: false }, "isolate"), { kind: "none" }); // never "No, because ISO-PH-1"
});

test("because: overrides, then uncertainty, when no rule explains the level", () => {
  const voi = [{ finding: "group:danger_signs" }, { finding: "rash" }, { finding: "cough" }, { finding: "age" }];
  const d = { isolate: false, urgency: "GO_NOW", fired: [], overrides: ["go_now:convulsions"], voi, doubts: ["convulsions"] };
  assert.deepEqual(because(d, "urgency"), { kind: "overrides", items: ["go_now:convulsions"] });
  assert.deepEqual(because(d, "isolate"), { kind: "none" });
  assert.deepEqual(because({ ...d, overrides: [] }, "urgency"), { kind: "uncertain", items: ["convulsions"] }); // the doubted sign, not the next question
  assert.deepEqual(because({ ...d, isolate: true, overrides: [] }, "isolate"), { kind: "uncertain", items: ["group:danger_signs", "rash", "cough"] });
});

test("home care is never explained as safe", () => {
  assert.deepEqual(because({ urgency: "HOME_CARE_CALLBACK", fired: [], overrides: [] }, "urgency"), { kind: "home" });
});

test("rule references and overrides in words", () => {
  assert.equal(ruleRef(URG13), "URG-PH-13 · Measles guideline 2026, p. 20");
  assert.equal(ruleRef({ id: "U1", source: null }), "U1 · no source");
  assert.equal(describeOverride("go_now:convulsions", (k) => (k === "ov_go_now" ? "Danger sign: {x}" : k), label), "Danger sign: convulsions");
});

test("urgency rise", () => {
  assert.ok(urgencyRose("HOME_CARE_CALLBACK", "GO_NOW"));
  assert.ok(!urgencyRose("GO_NOW", "FACILITY_24H"));
  assert.ok(!urgencyRose(undefined, "GO_NOW"));
});

test("next question: first open member of a group, else a finding, else the reason", () => {
  const ids = ["convulsions", "rash"];
  assert.deepEqual(nextAsk({ next_question: "group:danger_signs", next_question_members: ["convulsions"] }, ids), { fid: "convulsions" });
  assert.deepEqual(nextAsk({ next_question: "rash", next_question_members: [] }, ids), { fid: "rash" });
  assert.deepEqual(nextAsk({ next_question: null, next_question_reason: "enough" }, ids), { reason: "enough" });
});

test("numbers: not read, not stated, or value and unit", () => {
  assert.equal(numberText(undefined, t), null);
  assert.equal(numberText({ span: null, value: null, unit: "days" }, t), "not_stated");
  assert.equal(numberText({ span: "তিন দিন", value: 3, unit: "days" }, t), "3 unit_days");
});

test("summary text: decisions with rules, findings, numbers, open danger signs", () => {
  const findings = [{ id: "fever", answer_type: "choice3" }, { id: "convulsions", answer_type: "choice3" },
    { id: "bleeding", answer_type: "choice3" }, { id: "fever_days", answer_type: "quantity" }, { id: "age", answer_type: "quantity" }];
  const result = {
    decision: { available: true, isolate: true, urgency: "GO_NOW", fired: [ISO1, URG13], overrides: [],
      findings: { fever: "present", convulsions: "absent", bleeding: "not_discussed" } },
    quantities: { fever_days: { span: "তিন দিন", value: 3, unit: "days" }, age: { span: null, value: null, unit: "months" } },
  };
  const text = summaryText({ result, findings, t, label });
  assert.match(text, /isolate: yes \(ISO-PH-1 · Measles guideline 2026, p\. 12\)/);
  assert.match(text, /urgency: GO_NOW \(URG-PH-13/);
  assert.match(text, /st_present: fever\n/);
  assert.match(text, /st_absent: convulsions\n/);
  assert.match(text, /fever_days: 3 unit_days \(“তিন দিন”\)/);
  assert.match(text, /age: not_stated/);
  assert.match(text, /danger_open: .*bleeding/);
  assert.doesNotMatch(text, /danger_open: .*convulsions/);
});

test("a reply older than the one shown is ignored; a higher level marks the rise", () => {
  const reply = (seq, urgency) => ({ seq, decision: { available: true, urgency } });
  let s = { shownSeq: null, result: null, rose: false, prevUrgency: null };
  s = applyReply(s, reply(1, "HOME_CARE_CALLBACK"));
  assert.equal(s.rose, false);
  s = applyReply(s, reply(3, "GO_NOW"));
  assert.equal(s.rose, true);
  assert.equal(applyReply(s, reply(2, "FACILITY_24H")), s);
  s = applyReply(s, { seq: 4, decision: { available: false } });
  assert.equal(s.prevUrgency, "GO_NOW");
  assert.equal(s.rose, false);
});

test("no verdict before a symptom is talked about, and the first one is not a rise", () => {
  const greeting = { seq: 1, decision: { available: true, heard: false, urgency: "GO_NOW", isolate: false, findings: {} } };
  let s = { shownSeq: null, result: null, rose: false, prevUrgency: null };
  s = applyReply(s, { ...greeting, decision: { ...greeting.decision, urgency: "HOME_CARE_CALLBACK" } });
  assert.equal(verdict(s.result.decision), undefined);
  assert.equal(s.prevUrgency, null);
  s = applyReply(s, { seq: 2, decision: { available: true, heard: true, urgency: "GO_NOW" } });
  assert.equal(s.rose, false);
  assert.equal(verdict(s.result.decision).urgency, "GO_NOW");
  const text = summaryText({ result: greeting, findings: [], t, label });
  assert.doesNotMatch(text, /GO_NOW/);
  assert.match(text, /no_decision/);
});

test("doubt alone shows as not sure yet, with the sign to ask about, and is no rise", () => {
  const d = { available: true, heard: true, urgency: "GO_NOW", unsure_about: "bleeding", isolate: false, fired: [], overrides: [], findings: {} };
  assert.equal(levelOf(d), "UNSURE");
  assert.equal(levelOf({ ...d, unsure_about: null }), "GO_NOW");
  assert.deepEqual(because(d, "urgency"), { kind: "unsure", items: ["bleeding"] });
  let s = applyReply({ shownSeq: 1, result: null, rose: false, prevUrgency: "HOME_CARE_CALLBACK" }, { seq: 2, decision: d });
  assert.equal(s.rose, false);
  s = applyReply(s, { seq: 3, decision: { ...d, unsure_about: null } });
  assert.equal(s.rose, true); // asked and still in doubt, or stated: now it is a rise
  const text = summaryText({ result: { decision: d }, findings: [], t, label });
  assert.match(text, /urgency: UNSURE \(why_unsure: bleeding\)/);
  assert.doesNotMatch(text, /GO_NOW/);
});

test("findings sort present, absent, not discussed, keeping order within each", () => {
  const items = ["a", "b", "c", "d"].map((id) => ({ id }));
  const sorted = sortByState(items, { a: "absent", b: "present", d: "present" });
  assert.deepEqual(sorted.map((x) => x.id), ["b", "d", "a", "c"]);
});

test("readiness word for the header", () => {
  const ok = { readers: { jev: { status: "ready" } }, decisions: { available: true }, stt_auto: { active: "gemini" } };
  assert.equal(readiness(undefined), "checking");
  assert.equal(readiness(null), "down");
  assert.equal(readiness(ok), "ready");
  assert.equal(readiness({ ...ok, stt_auto: { active: null } }), "no_mic");
  assert.equal(readiness({ ...ok, decisions: { available: false } }), "not_ready");
  assert.equal(readiness({ ...ok, readers: { jev: { status: "loading" } } }), "not_ready");
});

test("real calls: lines appear by time, neighbours of one speaker merge, and only caregiver lines or seeking back rescore", async () => {
  const { linesAt, turnsFromLines, needsScore, groupCounts, clock } = await import("../../src/triage/live_static/hw-core.js");
  const lines = [
    { start: 1, speaker: "CG", text: "হ্যালো" }, { start: 2, speaker: "HW", text: "জ্বী" },
    { start: 3, speaker: "HW", text: "বলুন" }, { start: 5, speaker: "CG", text: "তিন দিন জ্বর" },
  ];
  assert.deepEqual([0, 1, 2.5, 3, 99].map((x) => linesAt(lines, x)), [0, 1, 2, 3, 4]);
  assert.deepEqual(turnsFromLines(lines, 4), [
    { speaker: "CG", text: "হ্যালো", t: 1 }, { speaker: "HW", text: "জ্বী বলুন", t: 2 }, { speaker: "CG", text: "তিন দিন জ্বর", t: 5 }]);
  assert.equal(turnsFromLines(lines, 3)[1].text, "জ্বী বলুন");
  assert.equal(lines[1].text, "জ্বী"); // the call's own lines are not changed
  const timed = [{ start: 0, end: 4, speaker: "CG", text: "এক দুই তিন চার" }];
  assert.deepEqual([0, 1.5, 3.9, 4].map((x) => turnsFromLines(timed, 1, x)[0].text),
    ["এক", "এক দুই", "এক দুই তিন চার", "এক দুই তিন চার"]); // words appear as the line is spoken
  assert.deepEqual([0, 3.9, 4, Infinity].map((x) => linesAt([...timed, { start: 3, end: 9 }], x, "end")), [0, 0, 1, 2]); // said in full
  assert.equal(linesAt(lines, 2.5, "end"), 2); // no end: from its start
  assert.equal(needsScore(lines, 1, 3), false); // only host lines arrived
  assert.equal(needsScore(lines, 3, 4), true);
  assert.equal(needsScore(lines, 4, 2), true); // seeking back
  const counts = groupCounts([{ region: "BD", category: "Dengue" }, { region: "BD", category: "Dengue" }, { region: "Kolkata", category: "Measles" }, { region: "X", category: "Dengue" }]);
  assert.equal(counts.BD.Dengue, 2);
  assert.equal(counts.Kolkata.Measles, 1);
  assert.equal(counts.BD.Other_Fever, 0);
  assert.equal(clock(83.4), "1:23");
});

test("two-person call: the cutter ends an utterance at a pause, and ignores clicks and silence", async () => {
  const { Cutter } = await import("../../src/triage/live_static/hw-core.js");
  const block = (amp) => Float32Array.from({ length: 128 }, (_, i) => amp * Math.sin(i));
  const ms = (n) => Math.round((n / 1000) * 16000 / 128); // blocks in n ms
  const run = (cut, parts) => {
    const out = [];
    for (const [amp, dur] of parts) for (let i = 0; i < ms(dur); i += 1) { const u = cut.push(block(amp)); if (u) out.push(u.length); }
    return out;
  };
  const cut = new Cutter();
  assert.deepEqual(run(cut, [[0.001, 1000]]), []); // silence only
  const got = run(cut, [[0.3, 1000], [0.001, 900]]); // one second of speech, then a pause
  assert.equal(got.length, 1);
  assert.ok(got[0] >= ms(1000) && got[0] <= ms(1000 + 900 + 200) + 1, String(got[0]));
  assert.deepEqual(run(cut, [[0.3, 100], [0.001, 900]]), []); // a click is not an utterance
  assert.equal(run(new Cutter({ maxMs: 2000 }), [[0.3, 4500]]).length, 2); // long speech is cut at maxMs
});

test("publicError never shows provider, key or .env names", () => {
  assert.equal(publicError("no speech-to-text key: set GEMINI_API_KEY or GROQ_API_KEY in .env"), "err_not_ready");
  assert.equal(publicError("the API key was rejected (HTTP 401/403): set a valid OPENROUTER_API_KEY"), "err_not_ready");
  assert.equal(publicError("daily quota exhausted at generativelanguage.googleapis.com (Gemini Transcribe)"), "err_today_limit");
  assert.equal(publicError("rate limit reached, slow down"), "err_busy");
  assert.equal(publicError("Failed to fetch"), "server_down");
  assert.equal(publicError("no such room (it may have ended)"), "no such room");
});

test("settleTurns: server text replaces the mic preview; a placeholder for silence goes; an edited turn is left", async () => {
  const { settleTurns } = await import("../../src/triage/live_static/hw-core.js");
  const a = { speaker: "CG", text: "জর আছে", t: 1 }, dots = { speaker: "HW", text: "…", t: 2 };
  const turns = [a, dots];
  assert.deepEqual(settleTurns(turns, a, " জ্বর  আছে ", 2000)[0], { speaker: "CG", text: "জ্বর আছে", t: 1 });
  assert.equal(settleTurns(turns, a, "", 2000)[0].text, "জর আছে"); // server heard nothing: the preview stays
  assert.deepEqual(settleTurns(turns, dots, "", 2000), [a]);
  assert.equal(settleTurns(turns, { ...a }, "x", 2000), null); // edited meanwhile: a new object
  assert.equal(settleTurns(turns, a, "abcdef", 3)[0].text, "abc");
});
