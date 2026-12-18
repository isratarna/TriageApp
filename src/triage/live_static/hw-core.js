// Pure logic for the health-worker page hw.html (no DOM, no network). Tested with: node --test tests/js
// The page never decides: everything here only presents what /api/score returned.
import { argmax } from "./core.js";

export const READER = "jev"; // the one reader health workers see (build plan B3); others stay on /lab
export const LEVELS = ["HOME_CARE_CALLBACK", "FACILITY_24H", "GO_NOW"]; // low to high
// webapp_spec 4.3. Not sourced yet: the danger-sign list is a placeholder in configs/findings.yaml.
export const DANGER = ["convulsions", "lethargic_or_unconscious", "unable_to_drink_or_breastfeed",
  "vomits_everything", "chest_indrawing", "bleeding", "cold_hands_feet"];
export const MEASLES = ["fever", "rash", "cough", "runny_nose", "red_eyes", "measles_contact"];

/** Each state has its own shape and text, never colour alone; "not discussed" never looks like "absent". */
const LOOK = {
  present: { cls: "present", icon: "●", key: "st_present" },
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

/**
 * Why a decision is what it is, from the server's fired rules (build plan B1):
 * {kind: "rules", rules} | {kind: "overrides", items} | {kind: "uncertain", items} | {kind: "home"} | {kind: "none"}.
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
  const rules = fired.filter((r) => r.then === d.urgency);
  if (rules.length) return { kind: "rules", rules };
  if (d.urgency === "HOME_CARE_CALLBACK") return { kind: "home" };
  const items = (d.overrides ?? []).filter((o) => o.startsWith("go_now:"));
  return items.length ? { kind: "overrides", items } : { kind: "uncertain", items: topVoi(d) };
}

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
  const d = result?.decision ?? {};
  const states = statesOf(result);
  const choice = findings.filter((f) => f.answer_type === "choice3");
  const names = (st) => choice.filter((f) => states[f.id] === st).map((f) => label(f.id)).join(", ") || "–";
  const why = (which) => {
    const b = because(d, which);
    if (b.kind === "rules") return b.rules.map(ruleRef).join("; ");
    if (b.kind === "overrides") return b.items.map((o) => describeOverride(o, t, label)).join("; ");
    if (b.kind === "uncertain") return `${t("why_uncertain")}: ${b.items.map((x) => nameOf(x, t, label)).join(", ")}`;
    return t(b.kind === "home" ? "home_not_safe" : "why_none");
  };
  const lines = [t("summary_title"), t("research_line"), ""];
  if (d.available) {
    lines.push(`${t("isolate")}: ${t(d.isolate ? "yes" : "no")} (${why("isolate")})`);
    lines.push(`${t("urgency")}: ${t(d.urgency)} (${why("urgency")})`);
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
