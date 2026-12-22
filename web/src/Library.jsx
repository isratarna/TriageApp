// Real-call library (webapp_spec.md 7.6, mode 1): the dataset's calls by region and disease group, best first.
import { useState } from "react";
import { GROUPS, REGIONS, clock, groupCounts } from "@static/hw-core.js";

export default function Library({ t, calls, onPlay, onBack }) {
  const counts = groupCounts(calls);
  const [region, setRegion] = useState(REGIONS.find((r) => GROUPS.some((g) => counts[r][g])) ?? "BD");
  const firstGroup = (r) => GROUPS.find((g) => counts[r][g]) ?? GROUPS[0];
  const [group, setGroup] = useState(firstGroup(region));
  const shown = calls.filter((c) => c.region === region && c.category === group); // the server sends them best first
  const [all, setAll] = useState(false);
  const pick = (fn) => (...a) => { fn(...a); setAll(false); };
  return (
    <section className="library">
      <div className="toolbar">
        <button type="button" className="back" onClick={onBack}>← {t("go_back")}</button>
        <h1>{t("lib_title")}</h1>
      </div>
      <p className="hint">{t("lib_note")}</p>
      <fieldset className="seg">
        <legend className="eyebrow">{t("lib_region")}</legend>
        {REGIONS.map((r) => (
          <label key={r}>
            <input type="radio" name="region" value={r} checked={region === r}
              onChange={pick(() => { setRegion(r); setGroup(firstGroup(r)); })} />
            <span>{t(`region_${r}`)}</span>
          </label>
        ))}
      </fieldset>
      <fieldset className="seg groups">
        <legend className="eyebrow">{t("lib_group")}</legend>
        {GROUPS.map((g) => (
          <label key={g}>
            <input type="radio" name="group" value={g} checked={group === g} disabled={!counts[region][g]} onChange={pick(() => setGroup(g))} />
            <span>{`${t(`cat_${g}`)} (${counts[region][g]})`}</span>
          </label>
        ))}
      </fieldset>
      <ol className="calls">
        {!shown.length && <li className="empty">{t("lib_empty")}</li>}
        {(all ? shown : shown.slice(0, 10)).map((c, i) => (
          <li key={c.id}>
            <button type="button" className="call-row" onClick={() => onPlay(c.id)} aria-label={`${t("lib_play")} ${i + 1}: ${c.summary}`}>
              <span className="rank" aria-hidden="true">{i + 1}</span>
              <span className="call-main">
                <strong>{c.summary}</strong>
                <span className="small">{c.reason}</span>
              </span>
              <span className="call-meta small">
                <span className="score">{`${c.score}/10 ${t("lib_score")}`}</span>
                <span>{clock(c.duration_sec)}</span>
                <span>{t(c.child ? "lib_child" : "lib_adult")}</span>
              </span>
            </button>
          </li>
        ))}
      </ol>
      {!all && shown.length > 10 && (
        <button type="button" className="more" onClick={() => setAll(true)}>{t("show_all").replace("{n}", shown.length)}</button>
      )}
    </section>
  );
}
