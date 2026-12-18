// Speech helpers of the live page. Run: node --test tests/js/*.test.mjs
import assert from "node:assert/strict";
import test from "node:test";

import {
  bestAlternative, cer, editDistance, pickVoice, punctuate, questionFor, ttsChunks, wer,
} from "../../src/triage/live_static/core.js";
import { TEXT, TIPS, makeT } from "../../src/triage/live_static/i18n.js";

test("punctuate ends Bangla with a danda, Latin with a period, and leaves punctuated text", () => {
  assert.equal(punctuate(" কাশি নেই "), "কাশি নেই।");
  assert.equal(punctuate("no cough"), "no cough.");
  assert.equal(punctuate("জ্বর আছে?"), "জ্বর আছে?");
  assert.equal(punctuate("   "), "");
});

test("edit distance, WER and CER", () => {
  assert.equal(editDistance("kitten", "sitting"), 3);
  assert.equal(editDistance([], ["a"]), 1);
  assert.equal(wer("চার দিন ধরে জ্বর", "চার দিন ধরে জ্বর।"), 0);
  assert.equal(wer("চার দিন ধরে জ্বর", "চার দিন জ্বর"), 0.25);
  assert.equal(cer("জ্বর", "জর"), 0.5); // ্ and ব are separate code points
  assert.equal(cer("", "x"), 0);
});

test("best alternative prefers the script line, else the recognizer's first", () => {
  const alts = [{ transcript: "চার দিন ধরে জর", confidence: 0.9 }, { transcript: "চার দিন ধরে জ্বর", confidence: 0.5 }];
  assert.equal(bestAlternative(alts, "চার দিন ধরে জ্বর").index, 1);
  assert.equal(bestAlternative(alts, null).index, 0);
  assert.equal(bestAlternative([], "x").index, -1);
});

test("voice choice: named, exact language, same language, none", () => {
  const voices = [{ name: "en", lang: "en-US" }, { name: "in", lang: "bn-IN" }, { name: "bd", lang: "bn_BD" }];
  assert.equal(pickVoice(voices, "bn-BD").name, "bd");
  assert.equal(pickVoice(voices.slice(0, 2), "bn-BD").name, "in");
  assert.equal(pickVoice(voices, "bn-BD", "in").name, "in");
  assert.equal(pickVoice(voices.slice(0, 1), "bn-BD"), null);
});

test("speech chunks and questions", () => {
  assert.deepEqual(ttsChunks("এক। দুই।"), ["এক।", "দুই।"]);
  assert.ok(ttsChunks("ক".repeat(400)).every((c) => c.length <= 180));
  assert.equal(questionFor({ question_bn: "বয়স কত?" }), "বয়স কত?");
  assert.equal(questionFor({ label_bn: "কাশি" }), "বাচ্চার কি কাশি আছে?");
});

test("every interface text has a Bangla translation", () => {
  assert.deepEqual(Object.keys(TEXT.bn).sort(), Object.keys(TEXT.en).sort());
  const t = makeT(() => "bn");
  assert.equal(t("caregiver"), "অভিভাবক");
  assert.equal(t("no-such-key"), "no-such-key");
});

test("every control on the page has a tooltip in both languages, and every tooltip has a control", async () => {
  const html = await (await import("node:fs/promises")).readFile(new URL("../../src/triage/live_static/index.html", import.meta.url), "utf8");
  const controls = [...html.matchAll(/<(?:button|select|input|textarea)\b[^>]*>/gu)].map(([tag]) => /\bid="([^"]+)"/u.exec(tag)?.[1] ?? tag);
  assert.deepEqual(controls.filter((id) => !(TIPS[id]?.en && TIPS[id]?.bn)), []);
  assert.deepEqual(Object.keys(TIPS).filter((id) => !controls.includes(id)), []);
});
