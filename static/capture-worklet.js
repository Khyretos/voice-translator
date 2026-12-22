// Runs on the browser's own audio thread, so a busy page can't drop sound.
// Turns the microphone into 16 kHz, 16-bit chunks of 40 ms.
//
// Streaming linear interpolation, with the position carried over between
// blocks, after a short moving average against aliasing. Each chunk comes with
// the loudest 10 ms in it, which is exactly what the server's detector measures.
class Capture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / 16000;
    this.t = 0;
    this.prev = 0;
    this.taps = Math.max(1, Math.min(8, Math.round(this.ratio)));
    this.hist = new Float32Array(this.taps);
    this.hi = 0;
    this.out = new Int16Array(640);
    this.n = 0;
    this.acc = 0;
    this.accN = 0;
    this.peak = 0;
  }

  smooth(input) {
    if (this.taps === 1) return input;
    const x = new Float32Array(input.length);
    for (let i = 0; i < input.length; i++) {
      this.hist[this.hi] = input[i];
      this.hi = (this.hi + 1) % this.taps;
      let sum = 0;
      for (let k = 0; k < this.taps; k++) sum += this.hist[k];
      x[i] = sum / this.taps;
    }
    return x;
  }

  process(inputs) {
    const channels = inputs[0];
    if (!channels || !channels.length || channels[0].length < 2) return true;
    const x = this.smooth(channels[0]);
    let t = this.t;
    while (t < x.length - 1) {
      const i = Math.floor(t);
      const a = i < 0 ? this.prev : x[i];
      const v = Math.max(-1, Math.min(1, a + (x[i + 1] - a) * (t - i)));
      this.out[this.n++] = v < 0 ? v * 32768 : v * 32767;
      this.acc += v * v;
      if (++this.accN === 160) {
        this.peak = Math.max(this.peak, Math.sqrt(this.acc / 160));
        this.acc = 0;
        this.accN = 0;
      }
      if (this.n === this.out.length) {
        const pcm = this.out.slice();
        this.port.postMessage({ pcm: pcm.buffer, peak: this.peak }, [pcm.buffer]);
        this.n = 0;
        this.peak = 0;
      }
      t += this.ratio;
    }
    this.t = t - x.length;
    this.prev = x[x.length - 1];
    return true;
  }
}
registerProcessor('vt-capture', Capture);
