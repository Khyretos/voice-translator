// Sound from this browser: a microphone, or a shared tab or screen, sent to
// the session over a WebSocket.
//
//  - The socket reconnects by itself. Sound made while it's down is dropped:
//    a live tool shouldn't replay the past.
//  - If the microphone is unplugged or sharing stops, `onLost` is called.
//  - `level` is the loudest moment since it was last read, for the meters.

export class BrowserAudio {
  constructor({ onState, onLost, onStopped }) {
    this.onState = onState;       // 'asking' | 'connecting' | 'on' | 'reconnecting' | 'paused' | 'off'
    this.onLost = onLost;         // (why)
    this.onStopped = onStopped;   // (why) — the server stopped, or another tab took over
    this.capture = null;
    this.ws = null;
    this.wanted = false;
    this.testing = false;
    this.turn = 0;                // goes up at every start and stop, see begin()
    this.peak = 0;
    this.backoff = 500;
    navigator.mediaDevices?.addEventListener?.('devicechange', () => {
      const tracks = this.capture?.stream.getAudioTracks();
      if (tracks && tracks.every(t => t.readyState === 'ended')) this.lost('microphone unplugged');
    });
    document.addEventListener('visibilitychange', () => { if (!document.hidden) this.wake(); });
  }

  get active() { return this.wanted || this.testing; }

  readLevel() { const p = this.peak; this.peak = 0; return p; }

  async media(kind) {
    if (!navigator.mediaDevices) throw new Error('This browser only shares sound over https.');
    if (kind !== 'browser_display') return navigator.mediaDevices.getUserMedia({ audio: true });
    if (!navigator.mediaDevices.getDisplayMedia) throw new Error('This browser can’t share a tab or screen. Try it on a computer.');
    // Browsers insist on video here. It is thrown away at once.
    const stream = await navigator.mediaDevices.getDisplayMedia({ video: true, audio: true });
    stream.getVideoTracks().forEach(t => { stream.removeTrack(t); t.stop(); });
    if (!stream.getAudioTracks().length) throw new Error('No sound was shared. Pick again and switch on “Share audio”.');
    return stream;
  }

  async open(kind) {
    this.onState('asking');
    const stream = await this.media(kind);
    const ctx = new AudioContext({ latencyHint: 'interactive' });
    try {
      await ctx.audioWorklet.addModule('/static/capture-worklet.js');
    } catch (e) {
      stream.getTracks().forEach(t => t.stop());
      ctx.close();
      throw e;
    }
    const source = ctx.createMediaStreamSource(stream);
    const node = new AudioWorkletNode(ctx, 'vt-capture');
    // A silent way out keeps the browser pulling sound through.
    const mute = ctx.createGain();
    mute.gain.value = 0;
    source.connect(node).connect(mute).connect(ctx.destination);
    node.port.onmessage = e => {
      this.peak = Math.max(this.peak, e.data.peak);
      const ws = this.ws;
      // About a second waiting already: the line is too slow, skip this bit.
      if (this.wanted && ws?.readyState === 1 && ws.bufferedAmount < 32000) ws.send(e.data.pcm);
    };
    stream.getAudioTracks().forEach(t => {
      t.onended = () => this.lost(kind === 'browser_display' ? 'sharing stopped' : 'microphone unplugged');
    });
    return { stream, ctx };
  }

  close() {
    const c = this.capture;
    this.capture = null;
    if (!c) return;
    c.ctx.onstatechange = null;
    c.stream.getTracks().forEach(t => { t.onended = null; t.stop(); });
    c.ctx.close().catch(() => {});
    this.peak = 0;
  }

  // The browser may hold sound back until the page is touched, e.g. after a reload.
  wake() {
    const c = this.capture;
    if (!c) return;
    if (c.ctx.state === 'running') { this.report(); return; }
    c.ctx.resume().catch(() => {});
    setTimeout(() => {
      if (this.capture !== c || c.ctx.state === 'running') return;
      this.onState('paused');
      const again = () => c.ctx.resume().catch(() => {});
      document.addEventListener('pointerdown', again, { once: true, capture: true });
      document.addEventListener('keydown', again, { once: true, capture: true });
    }, 400);
  }

  report() {
    if (this.testing || this.ws?.readyState === 1) this.onState('on');
    else if (this.wanted) this.onState(this.connected ? 'reconnecting' : 'connecting');
  }

  hold(capture) {
    this.capture = capture;
    capture.ctx.onstatechange = () => this.wake();
    this.wake();
  }

  // Asking for the microphone can take as long as somebody likes. By then it may
  // be stopped, or started again: such a late answer is let go at once, so there
  // is never more than one recording. False when that happened.
  async begin(kind) {
    const turn = ++this.turn;
    let capture;
    try {
      capture = await this.open(kind);
    } catch (e) {
      if (turn !== this.turn) return false;
      this.wanted = this.testing = false;
      this.onState('off');
      throw e;
    }
    if (turn !== this.turn) {
      capture.stream.getTracks().forEach(t => { t.onended = null; t.stop(); });
      capture.ctx.close().catch(() => {});
      return false;
    }
    this.hold(capture);
    return true;
  }

  async stream(kind, path) {
    if (this.wanted) return true;
    this.stopTest();
    this.wanted = true;
    this.path = path;
    this.connected = false;
    if (!await this.begin(kind)) return false;
    this.connect();
    return true;
  }

  connect() {
    if (!this.wanted || this.ws) return;
    const ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}${this.path}`);
    this.ws = ws;
    ws.onopen = () => { this.connected = true; this.backoff = 500; this.report(); };
    ws.onmessage = e => {
      let msg;
      try { msg = JSON.parse(e.data); } catch { return; }
      if (msg.type === 'stopped') { this.stop(); this.onStopped(msg.reason); }
      if (msg.type === 'replaced') { this.stop(); this.onStopped('The microphone moved to another tab.', true); }
    };
    ws.onclose = () => {
      if (this.ws === ws) this.ws = null;
      if (!this.wanted) return;
      this.onState('reconnecting');
      this.timer = setTimeout(() => this.connect(), this.backoff);
      this.backoff = Math.min(this.backoff * 2, 5000);
    };
  }

  stop() {
    const was = this.active;
    this.turn++;
    this.wanted = false;
    this.testing = false;
    clearTimeout(this.timer);
    const ws = this.ws;
    this.ws = null;
    if (ws) { ws.onclose = null; ws.onmessage = null; ws.close(); }
    this.close();
    if (was) this.onState('off');
  }

  lost(why) {
    if (!this.active) return;
    const streaming = this.wanted;
    this.stop();
    if (streaming) this.onLost(why);
  }

  // Only the meter. Nothing leaves this device.
  async test(kind) {
    if (this.active) return;
    this.testing = true;
    if (await this.begin(kind)) this.onState('on');
  }

  stopTest() { if (this.testing) this.stop(); }
}
