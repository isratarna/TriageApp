// Live page logic. Run: node --test tests/js
import assert from "node:assert/strict";
import test from "node:test";

import {
  Scheduler, addSegment, closeAll, compare, coverage, expectedAt, restartDelay, sttError,
  diffReadings, editTurn, friendlyError, parseSession, parseTranscript, simulatedSegments, toRequestTurns, turnAt, words,
} from "../../src/triage/live_static/core.js";

test("words normalize Bangla digits and punctuation", () => {
  assert.deepEqual(words("জ্বর ৩ দিন, আছে।"), ["জ্বর", "3", "দিন", "আছে"]);
});

test("coverage counts each expected word once", () => {
  assert.equal(coverage("দুই বছর", "দুই বছর"), 1);
  assert.equal(coverage("চার দিন ধরে জ্বর", "চার দিন"), 0.5);
  assert.equal(coverage("জ্বর জ্বর", "জ্বর"), 0.5);
  assert.equal(coverage("", "anything"), 1);
});

test("segments join the open turn of the same speaker, else start a new one", () => {
  let turns = addSegment([], "CG", " জ্বর  আছে ", 1.5);
  turns = addSegment(turns, "CG", "তিন দিন", 3);
  assert.deepEqual(turns, [{ speaker: "CG", text: "জ্বর আছে তিন দিন", t: 1.5, closed: false }]);
  turns = addSegment(turns, "HW", "কাশি?", 5);
  assert.equal(turns.length, 2);
  assert.equal(turns[0].closed, true);
  turns = addSegment(closeAll(turns), "HW", "আর কিছু?", 6);
  assert.equal(turns.length, 3); // closed turn is never extended
  assert.equal(addSegment(turns, "CG", "   ", 7), turns);
  assert.deepEqual(toRequestTurns(turns)[0], { speaker: "CG", text: "জ্বর আছে তিন দিন", t: 1.5 });
});

test("playback follows the last turn that has started", () => {
  const turns = [{ t: 0.4 }, { t: 3 }, { t: null }, { t: 7.5 }];
  assert.deepEqual([0, 0.4, 2.9, 3, 8].map((s) => turnAt(turns, s)), [-1, 0, 0, 1, 3]);
});

const brief = (turns) => turns.map((x) => `${x.speaker}:${x.text}`);

test("transcripts: labelled lines, >> speaker changes, plain lines", () => {
  assert.deepEqual(brief(parseTranscript("HW: কী সমস্যা?\nঅভিভাবক: জ্বর আছে\n  তিন দিন ধরে\n\n")), ["HW:কী সমস্যা?", "CG:জ্বর আছে", "CG:তিন দিন ধরে"]);
  assert.deepEqual(brief(parseTranscript(">> বলুন >> জ্বর\nআছে >> কাশি?")), ["HW:বলুন", "CG:জ্বর আছে", "HW:কাশি?"]);
  assert.deepEqual(brief(parseTranscript("জ্বর >> কাশি?", "CG")), ["CG:জ্বর", "HW:কাশি?"]);
  assert.deepEqual(brief(parseTranscript("[00:12] জ্বর আছে")), ["CG:[00:12] জ্বর আছে"]); // a bracket is not JSON
  assert.equal(parseTranscript("সময়: রাত দশটা")[0].text, "সময়: রাত দশটা"); // a colon is not always a speaker
});

test("transcripts: JSON lists, objects and >> text", () => {
  const list = [{ speaker: "HW", text: "?" }, { speaker: "caregiver", text: " জ্বর ", t: 2.5 }];
  const want = [{ speaker: "HW", text: "?", t: null, closed: true }, { speaker: "CG", text: "জ্বর", t: 2.5, closed: true }];
  assert.deepEqual(parseTranscript(JSON.stringify(list)), want);
  assert.deepEqual(parseTranscript(JSON.stringify({ turns: list })), want);
  assert.deepEqual(brief(parseTranscript(JSON.stringify({ transcript: ">> ? >> জ্বর" }))), ["HW:?", "CG:জ্বর"]);
});

test("transcripts: problems are named", () => {
  assert.throws(() => parseTranscript("  "), /empty/);
  assert.throws(() => parseTranscript("{oops"), /damaged/);
  assert.throws(() => parseTranscript('{"a": 1}'), /turns/);
  assert.throws(() => parseTranscript('[{"speaker": "X", "text": "a"}]'), /Turn 1: unknown speaker "X"/);
  assert.throws(() => parseTranscript("a\nb\nc", "HW", { maxTurns: 2 }), /3 turns/);
  assert.throws(() => parseTranscript("a\nbbbb", "HW", { maxText: 3 }), /Turn 2/);
});

test("sessions: a round trip keeps turns and readings; damaged parts are refused or dropped", () => {
  const p = { present: 0.8, absent: 0.1, not_discussed: 0.1 };
  const file = { tool: "triage live test", exported_at: "2026-12-15", turns: [{ speaker: "CG", text: "জ্বর", t: 1 }],
    last_result: { reader: "lexical", readings: { fever: p }, calls: [{ model_version: "v1" }] }, events: [{ type: "score" }],
    recording: { id: "a".repeat(32), name: "x.mp3" } };
  const s = parseSession(JSON.stringify(file));
  assert.deepEqual([s.turns[0].t, s.result.readings.fever, s.result.calls[0].model_version, s.events.length, s.recording.name], [1, p, "v1", 1, "x.mp3"]);
  assert.equal(s.result.decision.available, false);
  assert.equal(parseSession("জ্বর"), null);
  assert.equal(parseSession('{"turns": []}'), null);
  assert.equal(parseSession(JSON.stringify({ ...file, recording: { id: "../x" } })).recording, null);
  assert.equal(parseSession(JSON.stringify({ ...file, last_result: null })).result, null);
  const bad = { ...file, last_result: { readings: { fever: { present: "<b>" } } } };
  assert.throws(() => parseSession(JSON.stringify(bad)), /damaged/);
});

test("two readings of a call: only findings with a different state", () => {
  const p = (s) => ({ present: 0.1, absent: 0.1, not_discussed: 0.1, [s]: 0.8 });
  assert.deepEqual(diffReadings({ a: p("present"), b: p("absent") }, { a: p("present"), b: p("not_discussed"), c: p("absent") }),
    [{ id: "b", from: "absent", to: "not_discussed" }]);
});

test("errors say what to do", () => {
  assert.match(friendlyError("GROQ_API_KEY is not set (put it in .env)"), /Add GROQ_API_KEY=/);
  assert.match(friendlyError("the API key was rejected (HTTP 401/403): set a valid OPENROUTER_API_KEY"), /refused.*OPENROUTER_API_KEY/);
  assert.match(friendlyError("daily quota exhausted at x"), /tomorrow/);
  assert.match(friendlyError("Failed to fetch"), /start it again/);
  assert.equal(friendlyError("ffmpeg is not installed"), "ffmpeg is not installed");
});

const SCRIPT = {
  lines: [
    { speaker: "HW", text: "?" },
    { speaker: "CG", text: "a", expect: { cough: "absent", fever_days: 3 } },
    { speaker: "HW", text: "?" },
    { speaker: "CG", text: "b", expect: { cough: "present" } },
  ],
};

test("expected readings accumulate, latest statement wins", () => {
  assert.deepEqual(expectedAt(SCRIPT, 1), { cough: "absent", fever_days: 3 });
  assert.deepEqual(expectedAt(SCRIPT, 3), { cough: "present", fever_days: 3 });
});

test("compare: unstated choice findings are expected not_discussed; quantities only once stated", () => {
  const findings = [
    { id: "cough", answer_type: "choice3" },
    { id: "rash", answer_type: "choice3" },
    { id: "fever_days", answer_type: "quantity" },
    { id: "age", answer_type: "quantity" },
  ];
  const readings = {
    cough: { present: 0.9, absent: 0.05, not_discussed: 0.05 },
    rash: { present: 0.6, absent: 0.1, not_discussed: 0.3 },
  };
  const rows = compare(findings, readings, { fever_days: { value: 3 } }, expectedAt(SCRIPT, 3));
  assert.deepEqual(rows.map((r) => [r.id, r.ok]), [["cough", true], ["rash", false], ["fever_days", true]]);
  // a reader that does not read numbers sends no key: not counted as a miss
  assert.deepEqual(compare(findings, readings, {}, expectedAt(SCRIPT, 3)).map((r) => r.id), ["cough", "rash"]);
});

test("scheduler: single flight, coalesces to the newest input, drops stale results", async () => {
  const calls = [];
  const results = [];
  const gates = [];
  const run = (input) => {
    calls.push(input);
    return new Promise((resolve) => gates.push(() => resolve(`r${input}`)));
  };
  const s = new Scheduler(run, (r) => results.push(r), () => {});
  s.request(1);
  s.request(2);
  s.request(3); // 2 is superseded while 1 is in flight
  assert.deepEqual(calls, [1]);
  gates[0]();
  await new Promise((r) => setTimeout(r, 0));
  assert.deepEqual(calls, [1, 3]);
  s.reset(); // the in-flight result for 3 becomes stale
  gates[1]();
  await new Promise((r) => setTimeout(r, 0));
  assert.deepEqual(results, ["r1"]);
});

test("scheduler reports errors and keeps working", async () => {
  const errors = [];
  const results = [];
  let fail = true;
  const s = new Scheduler(async (x) => {
    if (fail) {
      fail = false;
      throw new Error("boom");
    }
    return x;
  }, (r) => results.push(r), (e) => errors.push(e.message));
  s.request("a");
  await new Promise((r) => setTimeout(r, 0));
  s.request("b");
  await new Promise((r) => setTimeout(r, 0));
  assert.deepEqual([errors, results], [["boom"], ["b"]]);
});

test("speech errors: permission problems are fatal, transient ones retry with capped backoff", () => {
  assert.equal(sttError("not-allowed").fatal, true);
  assert.equal(sttError("network").fatal, false);
  assert.equal(sttError("something-new").fatal, false);
  assert.deepEqual([0, 1, 2, 10].map(restartDelay), [250, 500, 1000, 8000]);
});

test("simulated segments split at clause punctuation", () => {
  assert.deepEqual(simulatedSegments("হ্যাঁ, চোখ লাল। কাশিও আছে।"), ["হ্যাঁ,", "চোখ লাল।", "কাশিও আছে।"]);
  assert.deepEqual(simulatedSegments("দুই বছর"), ["দুই বছর"]);
});

test("encodeWav writes a valid 16-bit mono header and clips samples", async () => {
  const { encodeWav } = await import("../../src/triage/live_static/core.js");
  const wav = encodeWav([new Float32Array([0, 0.5]), new Float32Array([2, -2])], 16000);
  const v = new DataView(wav.buffer);
  assert.equal(String.fromCharCode(...wav.slice(0, 4)), "RIFF");
  assert.equal(String.fromCharCode(...wav.slice(8, 12)), "WAVE");
  assert.equal(v.getUint32(24, true), 16000);
  assert.equal(v.getUint32(40, true), 8);
  assert.equal(wav.length, 52);
  assert.equal(v.getInt16(44 + 4, true), 0x7fff);
  assert.equal(v.getInt16(44 + 6, true), -0x7fff);
});

test("Vad starts after sustained speech and ends after the silence gap", async () => {
  const { Vad } = await import("../../src/triage/live_static/core.js");
  const vad = new Vad({ blockMs: 10, startMs: 30, silenceMs: 50 });
  const events = [];
  for (let i = 0; i < 20; i += 1) events.push(vad.push(0.001)); // quiet room sets the floor
  for (let i = 0; i < 10; i += 1) events.push(vad.push(0.2));   // speech
  for (let i = 0; i < 10; i += 1) events.push(vad.push(0.001)); // pause
  assert.deepEqual(events.filter(Boolean), ["start", "end"]);
  assert.equal(events.indexOf("start"), 22);  // third loud block (30 ms)
  assert.equal(events.indexOf("end"), 34);    // fifth quiet block (50 ms)
  const short = new Vad({ blockMs: 10, startMs: 30 });
  for (let i = 0; i < 20; i += 1) short.push(0.001);
  assert.deepEqual([0.2, 0.2, 0.001].map((x) => short.push(x)).filter(Boolean), []); // a click is not speech
});

test("correcting a turn: text, speaker or both; the rest stays; empty text is refused", () => {
  const turns = [{ speaker: "HW", text: "কাশি আছে?", t: 1 }, { speaker: "CG", text: "জোর আছে", t: 2, closed: true }];
  assert.deepEqual(editTurn(turns, 1, { text: "  জ্বর \n আছে ", speaker: "CG" })[1], { speaker: "CG", text: "জ্বর আছে", t: 2, closed: true });
  assert.deepEqual(editTurn(turns, 0, { text: turns[0].text, speaker: "CG" }).map((x) => x.speaker), ["CG", "CG"]);
  const both = editTurn(turns, 1, { text: "না", speaker: "HW" });
  assert.deepEqual([both[1].speaker, both[1].text, both[0] === turns[0]], ["HW", "না", true]);
  assert.equal(editTurn(turns, 1, { text: "  ", speaker: "CG" }), null);
  assert.equal(turns[1].text, "জোর আছে");
});
