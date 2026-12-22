// Two-person call (webapp_spec.md 7.6, mode 4): two laptops talk through WebRTC; each transcribes only its own
// microphone and posts the text with its own role, so every turn's speaker is known without guessing.
import { useEffect, useState } from "react";
import { encodeWav } from "@static/core.js";
import { Cutter, publicError } from "@static/hw-core.js";

const RATE = 16000;
const POLL_MS = 500;
const sleep = (ms) => new Promise((r) => { setTimeout(r, ms); });

async function post(url, body) {
  const res = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

/** One side of a call. Callbacks: onTurns(turns), onState(state), onBusy(count), onError(text key). */
export class RoomCall {
  constructor(room, cb) {
    Object.assign(this, room, { cb, turns: [], after: 0, stopped: false, muted: false, pendingIce: [], busy: 0 });
  }

  async start() {
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
    // same Wi-Fi: the laptops' own addresses are enough, and the page calls no other host (no STUN server)
    this.pc = new RTCPeerConnection({ iceServers: [] });
    this.stream.getTracks().forEach((tr) => this.pc.addTrack(tr, this.stream));
    this.pc.ontrack = (e) => { this.remote = e.streams[0]; this.attach(); };
    this.pc.onicecandidate = (e) => { if (e.candidate) this.send("signal", { data: { type: "ice", candidate: e.candidate.toJSON() } }); };
    this.pc.onconnectionstatechange = () => {
      const s = this.pc.connectionState;
      if (s === "connected") this.cb.onState("connected");
      if (s === "failed") this.cb.onState("failed");
    };
    this.ctx = new AudioContext({ sampleRate: RATE });
    await this.ctx.audioWorklet.addModule("/static/capture-worklet.js");
    const node = new AudioWorkletNode(this.ctx, "capture");
    const cutter = new Cutter();
    node.port.onmessage = (e) => {
      if (this.muted) return;
      const u = cutter.push(e.data);
      if (u) this.transcribe(u);
    };
    this.ctx.createMediaStreamSource(this.stream).connect(node);
    this.cb.onState("waiting");
    this.poll();
  }

  /** Plays the other person's voice; RoomBar calls it again when its <audio> appears on screen. */
  attach() {
    const el = document.getElementById("remote");
    if (!el || !this.remote || el.srcObject === this.remote) return;
    el.srcObject = this.remote;
    el.play().catch(() => {});
  }

  send(kind, extra = {}) {
    return post(`/api/room/${this.code}/send`, { token: this.token, kind, ...extra }).catch((err) => this.cb.onError(publicError(err.message)));
  }

  async poll() {
    while (!this.stopped) {
      try {
        const res = await fetch(`/api/room/${this.code}/events?token=${this.token}&after=${this.after}`);
        const data = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
        for (const ev of data.events) await this.handle(ev);
        this.after = data.n;
        if (data.roles.length === 2 && !this.joined) { this.joined = true; this.cb.onState("connecting"); }
      } catch (err) {
        if (!this.stopped) this.cb.onError(publicError(err.message));
        await sleep(2000);
      }
      await sleep(POLL_MS);
    }
  }

  async handle(ev) {
    if (ev.kind === "turn") {
      this.turns = [...this.turns, { speaker: ev.from, text: ev.text, t: ev.t }]; // t from the server: the same on both laptops
      this.cb.onTurns(this.turns);
      return;
    }
    if (ev.from === this.role) return; // my own join, signals and leave
    if (ev.kind === "leave") { this.cb.onState("left"); return; }
    if (ev.kind === "join" && this.role === this.creator) { // the room's creator makes the offer
      this.cb.onState("connecting");
      await this.pc.setLocalDescription(await this.pc.createOffer());
      this.send("signal", { data: this.pc.localDescription.toJSON() });
      return;
    }
    if (ev.kind !== "signal") return;
    const d = ev.data;
    if (d.type === "offer") {
      await this.pc.setRemoteDescription(d);
      await this.pc.setLocalDescription(await this.pc.createAnswer());
      this.send("signal", { data: this.pc.localDescription.toJSON() });
      await this.flushIce();
    } else if (d.type === "answer") {
      await this.pc.setRemoteDescription(d);
      await this.flushIce();
    } else if (d.type === "ice") {
      if (this.pc.remoteDescription) await this.pc.addIceCandidate(d.candidate).catch(() => {});
      else this.pendingIce.push(d.candidate); // candidates can arrive before the offer or answer
    }
  }

  async flushIce() {
    for (const c of this.pendingIce.splice(0)) await this.pc.addIceCandidate(c).catch(() => {});
  }

  async transcribe(blocks) {
    this.busy += 1;
    this.cb.onBusy(this.busy);
    try {
      const res = await fetch("/api/stt?engine=auto", { method: "POST", headers: { "Content-Type": "audio/wav" }, body: encodeWav(blocks, RATE) });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      const first = data.results?.[0] ?? {};
      if (first.error) throw new Error(first.error);
      if (first.text?.trim()) await this.send("turn", { text: first.text });
    } catch (err) {
      this.cb.onError(publicError(err.message));
    } finally {
      this.busy -= 1;
      this.cb.onBusy(this.busy);
    }
  }

  setMuted(m) { this.muted = m; }

  stop() {
    if (this.stopped) return;
    this.stopped = true;
    this.send("leave");
    this.stream?.getTracks().forEach((tr) => tr.stop());
    this.pc?.close();
    this.ctx?.close().catch(() => {});
  }
}

/** Create a room or join one, as health worker or caregiver. */
export function RoomSetup({ t, lanUrl, onJoined, onBack }) {
  const [role, setRole] = useState("HW");
  const [code, setCode] = useState("");
  const [err, setErr] = useState("");
  const go = async (url, body) => {
    setErr("");
    try { onJoined(await post(url, body)); } catch (e) { setErr(publicError(e.message)); }
  };
  return (
    <section className="room-setup">
      <div className="toolbar">
        <button type="button" className="back" onClick={onBack}>← {t("go_back")}</button>
        <h1>{t("mode_room")}</h1>
      </div>
      {!window.isSecureContext && <p className="notice" role="alert">{t("room_need_https")}</p>}
      <p className="hint">{lanUrl ? t("room_lan").replace("{url}", lanUrl) : t("room_no_lan")}</p>
      <p className="eyebrow" aria-hidden="true"><span className="step">1</span>{t("room_role")}</p>
      <fieldset className="seg">
        <legend className="sr-only">{t("room_role")}</legend>
        {["HW", "CG"].map((r) => (
          <label key={r}>
            <input type="radio" name="role" value={r} checked={role === r} onChange={() => setRole(r)} />
            <span>{t(`sp_${r}`)}</span>
          </label>
        ))}
      </fieldset>
      <div className="room-actions">
        <div className="card">
          <h2 className="eyebrow"><span className="step">2</span>{t("room_create_t")}</h2>
          <button type="button" className="primary" id="room-create" onClick={() => go("/api/room", { role })}>{t("room_create")}</button>
        </div>
        <form className="card" onSubmit={(e) => { e.preventDefault(); go(`/api/room/${code}/join`, { role }); }}>
          <h2 className="eyebrow"><span className="step">2</span>{t("room_join_t")}</h2>
          <div className="compose">
            <label htmlFor="room-code" className="sr-only">{t("room_code")}</label>
            <input id="room-code" type="text" inputMode="numeric" pattern="[0-9]{4}" maxLength={4} placeholder={t("room_code_ph")}
              value={code} onChange={(e) => setCode(e.target.value.replace(/\D/gu, ""))} />
            <button type="submit" className="primary" disabled={code.length !== 4}>{t("room_join")}</button>
          </div>
        </form>
      </div>
      {err && <p className="error" role="alert">{t(err)}</p>}
    </section>
  );
}

/** In the call: the room code, who you are, the connection, and mute. Replaces the typing box. */
export function RoomBar({ t, room, state, busy, muted, onMute, onAudio }) {
  useEffect(() => { onAudio(); });
  return (
    <div className="roombar">
      <p className="room-code-big">
        <span className="eyebrow">{t("room_code")}</span>
        <strong>{room.code}</strong>
      </p>
      <p className="small">{`${t("room_you_are")}: ${t(`sp_${room.role}`)}`}</p>
      <p className={`room-state ${state}`} aria-live="polite">{t(`room_${state}`)}</p>
      <div className="row">
        <button type="button" id="room-mute" aria-pressed={muted} className={muted ? "" : "recording"} onClick={onMute}>
          {muted ? `● ${t("room_unmute")}` : `■ ${t("room_mute")}`}
        </button>
        <span className="hint">{muted ? t("room_muted") : busy ? t("transcribing") : t("room_listening")}</span>
      </div>
      <audio id="remote" autoPlay />
      <p className="hint">{t("room_headphones")}</p>
    </div>
  );
}
