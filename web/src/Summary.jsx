// End of call: the decision, what was found, what was not asked, and the transcript; "Copy as text" copies summaryText.
import { AlertTriangle, ArrowLeft, Check, Copy, RotateCcw, Stethoscope, User, X } from "lucide-react";
import { DANGER, numberText, statesOf, verdict } from "@static/hw-core.js";
import { IsoTile, UrgencyTile } from "./CallView.jsx";

export default function Summary({ t, label, findings, score, turns, copied, canBack, onCopy, onBack, onClear }) {
  const d = verdict(score.result?.decision);
  const states = statesOf(score.result);
  const choice = findings.filter((f) => f.answer_type === "choice3");
  const by = (st) => choice.filter((f) => states[f.id] === st);
  const open = DANGER.filter((id) => (states[id] ?? "not_discussed") === "not_discussed");
  const numbers = findings.filter((f) => f.answer_type !== "choice3")
    .map((f) => [f, numberText(score.result?.quantities?.[f.id], t)]).filter(([, v]) => v);
  return (
    <section className="page call sum">
      <header className="page-head">
        <div>
          <h1>{t("summary_title")}</h1>
          <p className="sub">{`${new Date().toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" })} · ${t("turns_n").replace("{n}", turns.length)}`}</p>
        </div>
        <div className="actions">
          {canBack && <button type="button" className="btn" onClick={onBack}><ArrowLeft aria-hidden="true" />{t("back")}</button>}
          <button type="button" className="btn danger" onClick={onClear}><RotateCcw aria-hidden="true" />{t("clear")}</button>
          <button type="button" id="copy" className="btn primary" onClick={onCopy}><Copy aria-hidden="true" />{t("copy")}</button>
        </div>
      </header>
      <p className="hint" aria-live="polite">{copied}</p>

      <div className="decision two">
        <UrgencyTile t={t} label={label} d={d} rose={false} />
        <IsoTile t={t} d={d} />
      </div>

      <div className="sum-grid">
        <div className="panel">
          <div className="panel-head"><h2>{t("findings_title")}</h2></div>
          <div className="pad">
            <h3>{t("st_present")}</h3>
            <ul className="tags">{by("present").map((f) => <li key={f.id} className="present"><Check aria-hidden="true" />{label(f.id)}</li>)}</ul>
            {!by("present").length && <p className="hint">–</p>}
            <h3>{t("st_absent")}</h3>
            <ul className="tags">{by("absent").map((f) => <li key={f.id}><X aria-hidden="true" />{label(f.id)}</li>)}</ul>
            {!by("absent").length && <p className="hint">–</p>}
            {numbers.length > 0 && (
              <>
                <h3>{t("numbers_title")}</h3>
                <dl className="numbers">{numbers.map(([f, v]) => [<dt key={`${f.id}-t`}>{label(f.id)}</dt>, <dd key={`${f.id}-d`}>{v}</dd>])}</dl>
              </>
            )}
          </div>
        </div>
        <div className="panel">
          <div className="panel-head"><h2>{t("danger_open")}</h2></div>
          {open.length
            ? <ul className="danger-list">{open.map((id) => <li key={id}><AlertTriangle aria-hidden="true" />{label(id)}</li>)}</ul>
            : <p className="hint pad">{t("all_danger_asked")}</p>}
        </div>
      </div>

      <div className="panel">
        <div className="panel-head"><h2>{t("transcript")}</h2></div>
        <ol className="sum-turns">
          {turns.map((x, i) => (
            <li key={i} className={x.speaker}>
              <span className="avatar" aria-hidden="true">{x.speaker === "HW" ? <Stethoscope /> : <User />}</span>
              <span className="who">{t(`sp_${x.speaker}`)}</span>
              <span lang="bn">{x.text}</span>
            </li>
          ))}
        </ol>
      </div>
    </section>
  );
}
