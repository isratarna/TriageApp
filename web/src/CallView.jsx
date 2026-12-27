// The call screen: call header, the decision bar (urgency, isolation, what to ask next), the transcript on the
// left and the findings / reasons on the right. It presents /api/score; it decides nothing.
import { useEffect, useRef, useState } from "react";
import {
  AlertTriangle, ArrowLeft, Building2, Check, CircleDashed, CircleHelp, CornerDownLeft, Headphones, House, KeyRound, Keyboard,
  Loader2, Mic, Minus, Pause, PhoneOff, Play, ShieldAlert, ShieldCheck, Siren, Stethoscope, User, Users, X,
} from "lucide-react";
import { questionFor } from "@static/core.js";
import {
  DANGER, because, clock, describeOverride, groupFindings, levelOf, lookOf, nameOf, nextAsk, numberText, ruleRef, sortByState,
  statesOf, verdict,
} from "@static/hw-core.js";

const MODE_ICON = { type: Keyboard, speak: Mic, room: Users, real: Headphones };
const LEVEL_ICON = { GO_NOW: Siren, UNSURE: CircleHelp, FACILITY_24H: Building2, HOME_CARE_CALLBACK: House };
const STATE_ICON = { present: Check, absent: X, unknown: CircleDashed };

export default function CallView(p) {
  const { t, label, score, busy, error, mode } = p;
  const d = score.result?.decision;
  const shown = verdict(d); // what to ask next is still offered while there is no verdict to show
  const err = error && [error.key, error.why].filter(Boolean).map(t).join(" ");
  const ModeIcon = MODE_ICON[mode] ?? Keyboard;
  const title = p.real ? p.real.summary : t(mode === "room" ? "mode_room" : "the_call");
  const heard = statesOf(score.result); // for the phone layout, where the Findings panel is far below
  const dangerAsked = DANGER.filter((id) => (heard[id] ?? "not_discussed") !== "not_discussed").length;
  return (
    <section className="page call">
      <header className="call-head">
        <button type="button" className="icon-btn back" onClick={p.onBack} aria-label={t("go_back")} title={t("go_back")}>
          <ArrowLeft aria-hidden="true" />
        </button>
        <div className="call-title">
          <h1>{title}</h1>
          <p className="meta">
            <span className="chip"><ModeIcon aria-hidden="true" />{t(`mode_${mode}`)}</span>
            {mode !== "real" && <Elapsed since={p.startedAt} />}
            <span>{t("turns_n").replace("{n}", p.turns.length)}</span>
            {p.ready && <span className="meta-danger">{t("danger_asked")} <strong className="tabular">{dangerAsked}/{DANGER.length}</strong></span>}
          </p>
        </div>
        <span className="reading" aria-live="polite">
          {busy && <><Loader2 className="spin" aria-hidden="true" />{t("reading")}</>}
        </span>
        <button type="button" className="btn danger end-call" onClick={p.onEnd} aria-label={t("end_call")} title={t("end_call")}>
          <PhoneOff aria-hidden="true" /><span className="label">{t("end_call")}</span>
        </button>
      </header>

      {!p.ready && <p className="inline-note"><KeyRound aria-hidden="true" />{t("decisions_off_key")}</p>}
      {err && (
        <div className="error" role="alert">
          <AlertTriangle aria-hidden="true" />
          <span>{err}</span>
          {error && <button type="button" className="btn small" onClick={p.onRetry}>{t("retry")}</button>}
        </div>
      )}

      <div className="decision">
        <div className="decision-live" aria-live="polite" aria-atomic="true">
          <UrgencyTile t={t} label={label} d={shown} rose={score.rose} />
          <IsoTile t={t} d={shown} />
        </div>
        <AskTile {...p} d={d} canAsk={!p.real && mode !== "room"} />
      </div>

      <div className="call-grid">
        <Conversation {...p} />
        <SidePanel {...p} d={shown} result={score.result} />
      </div>
    </section>
  );
}

function Elapsed({ since }) {
  const [now, setNow] = useState(performance.now());
  useEffect(() => { const id = setInterval(() => setNow(performance.now()), 1000); return () => clearInterval(id); }, []);
  return <span className="tabular">{clock(Math.max(0, (now - since) / 1000))}</span>;
}

/** The loudest thing on screen. Remounts when the level changes, so a rise pulses once. */
export function UrgencyTile({ t, label, d, rose }) {
  if (!d?.available) {
    return (
      <div className="tile urgency pending">
        <span className="tile-label">{t("urgency")}</span>
        <strong className="tile-value">{d ? t("no_decision") : "—"}</strong>
        <span className="tile-note">{d ? d.reason : t("pending_urg")}</span>
      </div>
    );
  }
  const level = levelOf(d);
  const Icon = LEVEL_ICON[level] ?? Siren;
  return (
    <div key={level} className={`tile urgency lvl-${level}${rose ? " pulse" : ""}`}>
      <span className="tile-label"><Icon aria-hidden="true" />{t("urgency")}</span>
      <strong className="tile-value">{t(level)}</strong>
      {d.unsure_about && <span className="tile-note">{t("unsure_ask").replace("{x}", label(d.unsure_about))}</span>}
      {rose && <span className="rose">▲ {t("rose")}</span>}
    </div>
  );
}

export function IsoTile({ t, d }) {
  if (!d?.available) {
    return (
      <div className="tile iso pending">
        <span className="tile-label">{t("isolate_q")}</span>
        <strong className="tile-value">—</strong>
      </div>
    );
  }
  const Icon = d.isolate ? ShieldAlert : ShieldCheck;
  return (
    <div className={`tile iso ${d.isolate ? "yes" : "no"}`}>
      <span className="tile-label"><Icon aria-hidden="true" />{t("isolate_q")}</span>
      <strong className="tile-value">{d.isolate ? t("yes") : t("no")}</strong>
      {d.isolate && <span className="tile-note">{t("isolate")}</span>}
    </div>
  );
}

function AskTile({ t, d, findings, label, onAsked, canAsk }) {
  const ask = d?.available ? nextAsk(d, findings.map((f) => f.id)) : null;
  const q = ask?.fid ? questionFor(findings.find((f) => f.id === ask.fid)) : null;
  return (
    <div className={`tile ask${q ? "" : " pending"}`}>
      <span className="tile-label">{t("ask_next")}</span>
      {q ? (
        <>
          <p className="question" lang="bn">{q}</p>
          <div className="ask-foot">
            <span className="tile-note">{label(ask.fid)}{d.next_question_reason ? ` · ${d.next_question_reason}` : ""}</span>
            {canAsk && <button type="button" className="btn primary small" onClick={() => onAsked(q)}><Check aria-hidden="true" />{t("asked_it")}</button>}
          </div>
        </>
      ) : <p className="tile-note">{ask ? ask.reason : t("pending_ask")}</p>}
    </div>
  );
}

// ------------------------------------------------------------------ transcript

function Conversation({ t, turns, editing, speaker, text, limits, micOn, recording, sttBusy, micNote, real, onTime, roomBar,
  onText, onSpeaker, onEdit, onSave, onCancel, onDelete, onSubmit, onMic }) {
  const list = useRef(null);
  useEffect(() => { list.current.scrollTop = list.current.scrollHeight; }, [turns.length, turns[turns.length - 1]?.text]);
  const readOnly = !!(real || roomBar);
  return (
    <div className="panel convo">
      <div className="panel-head"><h2>{t("transcript")}</h2></div>
      {real && <Player t={t} call={real} onTime={onTime} />}
      <ol className="turns" ref={list}>
        {!turns.length && (
          <li className="empty">
            {real ? <Play aria-hidden="true" /> : roomBar ? <Users aria-hidden="true" /> : <Keyboard aria-hidden="true" />}
            {t(real ? "empty_real" : roomBar ? "empty_room" : "empty_call")}
          </li>
        )}
        {turns.map((x, i) => (editing === i
          ? <EditRow key={i} t={t} x={x} i={i} max={limits.max_text} onSave={onSave} onCancel={onCancel} />
          : (
            <li key={i} id={`turn-${i}`} className={`turn ${x.speaker}${real && i === turns.length - 1 ? " current" : ""}`}>
              <span className="avatar" aria-hidden="true">{x.speaker === "HW" ? <Stethoscope /> : <User />}</span>
              <div className="turn-body">
                <span className="who">
                  {t(`sp_${x.speaker}`)}
                  {real && x.t != null && <time className="tabular">{clock(x.t)}</time>}
                </span>
                <p className="bubble" lang="bn">{x.text}</p>
                {!readOnly && (
                  <span className="acts">
                    <button type="button" className="link edit" aria-label={`${t("edit")} ${i + 1}`} onClick={() => onEdit(i)}>{t("edit")}</button>
                    <button type="button" className="link" aria-label={`${t("delete")} ${i + 1}`} onClick={() => onDelete(i)}>{t("delete")}</button>
                  </span>
                )}
              </div>
            </li>
          )))}
      </ol>

      {roomBar ?? (real ? null : (
        <form className="composer" onSubmit={(e) => { e.preventDefault(); onSubmit(); }}> {/* the page's CSP has form-action 'none' */}
          <fieldset className="seg">
            <legend className="sr-only">{t("who")}</legend>
            {["CG", "HW"].map((s) => (
              <label key={s}>
                <input type="radio" name="speaker" value={s} checked={speaker === s} onChange={() => onSpeaker(s)} />
                <span>{s === "HW" ? <Stethoscope aria-hidden="true" /> : <User aria-hidden="true" />}{t(`sp_${s}`)}</span>
              </label>
            ))}
          </fieldset>
          <div className="compose-row">
            <label htmlFor="text" className="sr-only">{t("type_turn")}</label>
            <input id="text" type="text" autoComplete="off" lang="bn" maxLength={limits.max_text} placeholder={t("type_ph")}
              value={text} readOnly={recording} onChange={(e) => onText(e.target.value)} />
            {micOn && ( /* round mic; its ring grows with the voice (--lvl, set from the mic level in App.jsx) */
              <button type="button" id="mic" className={recording ? "recording" : ""} aria-pressed={recording} disabled={sttBusy} onClick={onMic}
                aria-label={sttBusy ? t("transcribing") : recording ? t("mic_stop") : t("mic_start")}
                title={sttBusy ? t("transcribing") : recording ? t("mic_stop") : t("mic_start")}>
                {sttBusy ? <Loader2 className="spin" aria-hidden="true" /> : <Mic aria-hidden="true" />}
              </button>
            )}
            <button type="submit" className="btn primary"><CornerDownLeft aria-hidden="true" />{t("add")}</button>
          </div>
          <p className="hint">{[micNote, t("speaker_key")].filter(Boolean).join(" · ")}</p>
        </form>
      ))}
    </div>
  );
}

/** Real call: a big play button and a scrubber over the hidden <audio id="player">, whose time decides the lines shown. */
function Player({ t, call, onTime }) {
  const audio = useRef(null);
  const [playing, setPlaying] = useState(false);
  const [now, setNow] = useState(0);
  const [dur, setDur] = useState(call.duration_sec ?? 0);
  const time = ({ currentTarget: a }) => { setNow(a.currentTime); onTime(a.ended ? Infinity : a.currentTime); }; // a last line's end can lie past the clip
  const toggle = () => { const a = audio.current; if (a.paused) a.play(); else a.pause(); };
  return (
    <div className="player">
      <button type="button" className="play" onClick={toggle} aria-label={playing ? t("pause") : t("play")}>
        {playing ? <Pause aria-hidden="true" /> : <Play aria-hidden="true" />}
      </button>
      <div className="track">
        <input type="range" min="0" max={dur || 0} step="0.1" value={Math.min(now, dur || 0)} aria-label={t("seek")}
          onChange={(e) => { audio.current.currentTime = Number(e.target.value); }} />
        <div className="times tabular"><span>{clock(now)}</span><span>{clock(dur)}</span></div>
      </div>
      <audio id="player" ref={audio} preload="auto" src={`/api/calls/${encodeURIComponent(call.id)}/audio`}
        onTimeUpdate={time} onSeeked={time} onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)}
        onLoadedMetadata={(e) => setDur(e.currentTarget.duration)} />
      <p className="hint">{t("real_note")}{call.transcript_source === "gemini_transcript" ? ` ${t("timing_approx")}.` : ""}</p>
    </div>
  );
}

function EditRow({ t, x, i, max, onSave, onCancel }) {
  const [said, setSaid] = useState(x.text);
  const [who, setWho] = useState(x.speaker);
  return (
    <li className="turn editing">
      <select aria-label={t("who")} value={who} onChange={(e) => setWho(e.target.value)}>
        {["HW", "CG"].map((s) => <option key={s} value={s}>{t(`sp_${s}`)}</option>)}
      </select>
      <input id={`edit-${i}`} type="text" lang="bn" maxLength={max} aria-label={t("edit")} value={said}
        onChange={(e) => setSaid(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter") { e.preventDefault(); onSave(i, said, who); }
          if (e.key === "Escape") onCancel(i);
        }} />
      <button type="button" className="btn primary small" onClick={() => onSave(i, said, who)}>{t("save")}</button>
      <button type="button" className="link" onClick={() => onCancel(i)}>{t("cancel")}</button>
    </li>
  );
}

// ------------------------------------------------------------------ findings and reasons

function SidePanel(p) {
  const { t, d } = p;
  const [tab, setTab] = useState("findings");
  const tabs = [["findings", t("findings_title")], ["why", t("why_title")]];
  return (
    <aside className="panel side-panel">
      <div className="tabs" role="tablist">
        {tabs.map(([id, name]) => (
          <button key={id} type="button" role="tab" aria-selected={tab === id} className={tab === id ? "on" : ""} onClick={() => setTab(id)}>{name}</button>
        ))}
      </div>
      {tab === "findings" ? <Findings {...p} /> : d?.available ? <Why {...p} /> : <p className="hint pad">{t("first_cg")}</p>}
    </aside>
  );
}

function Findings({ t, findings, label, result }) {
  const states = statesOf(result);
  const talked = (f) => (states[f.id] ?? "not_discussed") !== "not_discussed";
  const danger = findings.filter((f) => DANGER.includes(f.id));
  const asked = danger.filter(talked).length;
  const meter = (
    <div className="meter">
      <div className="meter-top"><span>{t("danger_asked")}</span><strong className="tabular">{asked} / {danger.length}</strong></div>
      <div className="bar"><span style={{ width: `${danger.length ? (100 * asked) / danger.length : 0}%` }} /></div>
    </div>
  );
  if (!result) { // nothing read yet: what the call should cover, not 23 "not discussed" rows
    return (
      <div className="findings">
        {meter}
        <p className="hint">{t("to_cover")}</p>
        {groupFindings(findings).slice(0, 2).map(([g, items]) => (
          <section key={g} className="group">
            <h3>{t(`g_${g}`)}</h3>
            <ul className="tags">{items.map((f) => <li key={f.id}>{label(f.id)}</li>)}</ul>
          </section>
        ))}
      </div>
    );
  }
  const readings = result.readings ?? {};
  const evidence = result.evidence ?? {};
  const numbers = findings.filter((f) => f.answer_type !== "choice3");
  return (
    <div className="findings">
      {meter}
      {groupFindings(findings).map(([g, items]) => {
        const shown = sortByState(items, states).filter((f) => g !== "other" || talked(f));
        const folded = g === "other" ? items.filter((f) => !talked(f)) : [];
        return (
          <section key={g} className={`group group-${g}`}>
            <h3>{t(`g_${g}`)}</h3>
            <ul className="checks">
              {shown.map((f) => {
                const look = lookOf(states[f.id]);
                const Icon = STATE_ICON[look.cls] ?? Minus;
                const r = readings[f.id];
                const said = (evidence[f.id] ?? []).map((e) => `“${e.said}” · ${t("turn")} ${e.turn + 1}`);
                return (
                  <li key={f.id} className={`check ${look.cls}`}
                    title={r ? `${t("st_present")} ${r.present} · ${t("st_absent")} ${r.absent} · ${t("st_not_discussed")} ${r.not_discussed}` : undefined}>
                    <span className="icon" aria-hidden="true"><Icon /></span>
                    <span className="name">{label(f.id)}</span>
                    <span className="st">{t(look.key)}</span>
                    {said.length > 0 && <small className="said" lang="bn">{said.join(" · ")}</small>}
                  </li>
                );
              })}
            </ul>
            {folded.length > 0 && (
              <details className="folded">
                <summary>{`${folded.length} · ${t("st_not_discussed")}`}</summary>
                <p className="hint">{folded.map((f) => label(f.id)).join(", ")}</p>
              </details>
            )}
          </section>
        );
      })}
      <details className="nums">
        <summary>{t("numbers_title")}</summary>
        <dl className="numbers">
          {numbers.map((f) => {
            const q = result.quantities?.[f.id];
            const v = numberText(q, t);
            return [
              <dt key={`${f.id}-t`}>{label(f.id)}</dt>,
              <dd key={`${f.id}-d`} className={v && q.span ? "" : "hint"}>
                {v ?? t("not_read")}{q?.span && <small lang="bn">{` (“${q.span}”)`}</small>}
              </dd>,
            ];
          })}
        </dl>
      </details>
    </div>
  );
}

function Why({ t, d, label }) {
  const why = (which) => {
    const b = because(d, which);
    if (b.kind === "rules") return b.rules.map((r) => <Rule key={r.id} t={t} rule={r} />);
    if (b.kind === "overrides") return b.items.map((o) => <p key={o} className="override">{describeOverride(o, t, label)}</p>);
    if (b.kind === "uncertain" || b.kind === "unsure") return <p>{`${t(`why_${b.kind}`)}: ${b.items.map((x) => nameOf(x, t, label)).join(", ")}`}</p>;
    return <p className={b.kind === "home" ? "home-note" : "hint"}>{t(b.kind === "home" ? "home_not_safe" : "why_none")}</p>;
  };
  const others = (d.overrides ?? []).map((o) => describeOverride(o, t, label));
  return (
    <div className="why">
      <h3>{t("urgency")}</h3>
      {why("urgency")}
      <h3>{t("isolate_q")}</h3>
      {why("isolate")}
      {others.length > 0 && (
        <>
          <h3>{t("safety_checks")}</h3>
          <ul className="plain">{others.map((o) => <li key={o}>{o}</li>)}</ul>
        </>
      )}
      <h3>{t("timeline")}</h3>
      <ol className="timeline">
        {(d.timeline ?? []).filter(verdict).map((x) => (
          <li key={x.turn} className={`lvl-${levelOf(x)}`} title={t(levelOf(x))}>
            <span className="dot" aria-hidden="true" />
            {`${t("turn")} ${x.turn + 1} · ${t(levelOf(x))}${x.isolate ? ` · ${t("isolate_short")}` : ""}`}
          </li>
        ))}
      </ol>
      <p className="hint">{t("not_approved")}</p>
    </div>
  );
}

function Rule({ t, rule }) {
  const s = rule.source ?? {};
  const where = [s.publisher, s.document, s.edition, s.printed_page != null && `${t("printed_page")} ${s.printed_page}`,
    s.pdf_page != null && `${t("pdf_page")} ${s.pdf_page}`].filter(Boolean).join(" · ");
  return (
    <details className="rule">
      <summary>{ruleRef(rule)}</summary>
      {s.quote && <blockquote lang="en">{s.quote}</blockquote>}
      <p className="hint">{where}</p>
    </details>
  );
}
