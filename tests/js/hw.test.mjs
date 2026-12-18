// Health-worker page logic (hw.html). Run: node --test tests/js
import assert from "node:assert/strict";
import test from "node:test";

import {
  acceptReply, because, describeOverride, groupFindings, lookOf, nextAsk, numberText, ruleRef, statesOf, summaryText, urgencyRose,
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
  const d = { isolate: false, urgency: "GO_NOW", fired: [], overrides: ["go_now:convulsions"], voi };
  assert.deepEqual(because(d, "urgency"), { kind: "overrides", items: ["go_now:convulsions"] });
  assert.deepEqual(because(d, "isolate"), { kind: "none" });
  assert.deepEqual(because({ ...d, overrides: [] }, "urgency"), { kind: "uncertain", items: ["group:danger_signs", "rash", "cough"] });
  assert.deepEqual(because({ ...d, isolate: true, overrides: [] }, "isolate").kind, "uncertain");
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
