// Audio capture for server speech-to-text: forwards each 128-sample block of the microphone
// (AudioContext at 16 kHz) to the page, which segments utterances and encodes WAV (app.js).
class Capture extends AudioWorkletProcessor {
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (ch) this.port.postMessage(ch.slice(0));
    return true;
  }
}
registerProcessor("capture", Capture);
